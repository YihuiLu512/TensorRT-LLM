// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Startup tactic autotuning helpers shared by the gemm and moe areas: the [`TuneReport`] of a call and the
//! [`TUNE_REFRESH`] flag (public: [`gemm::mxfp8_autotune`](crate::gemm::mxfp8_autotune),
//! [`moe::forward_autotune`](crate::moe::forward_autotune)); crate-internal: device identity and kernel-manifest hash
//! for cache keys, the on-disk cache file, the tuning grid, a tuning stream, synthetic operand fills and CUDA-graph
//! segment timing. Each area keeps its own tuned-lookup rule and cache line format. Init-time only: these allocate,
//! synchronize and are not graph capturable.

use std::ffi::{c_char, c_int, CStr};
use std::io::{BufRead, Write};
use std::time::Instant;

use crate::common::{cuda, current_device, sm_count, Result};
use crate::cubins::{ensure_context, k};
use crate::ffi::*;
use crate::launch::{dim1, launch, LaunchConfig};
use crate::{DevPtr, Stream};

/// Summary of an autotuning call ([`gemm::mxfp8_autotune`](crate::gemm::mxfp8_autotune),
/// [`moe::forward_autotune`](crate::moe::forward_autotune)).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TuneReport {
    /// (shape, grid m) points installed.
    pub points: i32,
    /// Points timed by this call (the rest came from the cache).
    pub measured: i32,
    /// Points whose tactic differs from the shipped table's.
    pub changed: i32,
    /// Wall time of the call.
    pub seconds: f64,
    /// Sum over points of the shipped tactic's time ...
    pub sum_us_shipped: f64,
    /// ... and of the installed tactic's (same measurement).
    pub sum_us_tuned: f64,
}

/// Autotuning flag: ignore cached points (re-measure and rewrite them).
pub const TUNE_REFRESH: i32 = 1;

/// Bump when the measurement method or the cache format changes (invalidates every cache file).
const CACHE_VERSION: i32 = 3;

const FILL_GRID: u32 = 4096;
const FILL_BLOCK: u32 = 256;

/// The CUDA toolkit version the crate is built with (CUDA_VERSION of cuda.h, set by build.rs; the crate links no
/// runtime of its own), used as the runtime version in cache keys.
fn runtime_version() -> i32 {
    env!("Q36K_CUDA_VERSION").parse().unwrap_or(0)
}

/// fnv1a(s) with the default offset basis.
pub(crate) fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for c in s.bytes() {
        h ^= c as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

/// The kernel-manifest hash of a cache key: fnv1a of every kernel name followed by `;`, then every shipped-table row
/// (as the area formats it), then the tuning method's revision string.
pub(crate) fn manifest_hash<K: AsRef<str>>(
    kernels: impl IntoIterator<Item = K>,
    table: impl IntoIterator<Item = String>,
    revision: &str,
) -> u64 {
    let mut all = String::new();
    for name in kernels {
        all += name.as_ref();
        all.push(';');
    }
    for row in table {
        all += &row;
    }
    all += revision;
    fnv1a(&all)
}

/// The tuning grid of a shape: the `points` below `max`, then `max` itself.
pub(crate) fn grid(points: &[i64], max: i64) -> Vec<i64> {
    let mut g: Vec<i64> = points.iter().copied().filter(|&x| x < max).collect();
    g.push(max);
    g
}

/// The report of a tuning call over `points` grid points, `measured` of them timed (the others came from the cache).
/// `picks`: per point with a pick, (pick differs from the shipped one, us of the shipped pick, us of the pick); the
/// sums count the points whose shipped pick was timed (us > 0).
pub(crate) fn report(
    t0: Instant,
    points: usize,
    measured: usize,
    picks: impl IntoIterator<Item = (bool, f64, f64)>,
) -> TuneReport {
    let (mut changed, mut sum_us_shipped, mut sum_us_tuned) = (0i32, 0f64, 0f64);
    for (differs, us_shipped, us_pick) in picks {
        if differs {
            changed += 1;
        }
        if us_shipped > 0.0 {
            sum_us_shipped += us_shipped;
            sum_us_tuned += us_pick;
        }
    }
    TuneReport {
        points: points as i32,
        measured: measured as i32,
        changed,
        sum_us_shipped,
        sum_us_tuned,
        seconds: t0.elapsed().as_secs_f64(),
    }
}

/// A non-blocking stream for the tuning launches (cuStreamCreate), destroyed on drop.
pub(crate) struct TuneStream(CUstream);

impl TuneStream {
    pub(crate) fn new(op: &'static str) -> Result<Self> {
        let mut raw: CUstream = std::ptr::null_mut();
        cuda(op, unsafe { cuStreamCreate(&mut raw, CU_STREAM_NON_BLOCKING) })?;
        Ok(TuneStream(raw))
    }

    pub(crate) fn stream(&self) -> Stream {
        Stream::from_raw(self.0)
    }

    /// cuStreamSynchronize, as `op`'s error.
    pub(crate) fn sync(&self, op: &'static str) -> Result<()> {
        cuda(op, unsafe { cuStreamSynchronize(self.0) })
    }
}

impl Drop for TuneStream {
    fn drop(&mut self) {
        unsafe { cuStreamDestroy(self.0) };
    }
}

fn dev_attr(attr: c_int, dev: CUdevice) -> c_int {
    let mut v = 0;
    unsafe { cuDeviceGetAttribute(&mut v, attr, dev) };
    v
}

/// "<kind> v<CACHE_VERSION> gpu=<name> sms=<n> memclk_khz=<n> l2=<bytes> cc=<x.y> driver=<n> runtime=<n>
/// kernels=<manifest hash>" for the current device.
pub(crate) fn device_key(kind: &str, manifest_hash: u64) -> String {
    let dev = current_device().unwrap_or(0);
    let mut name = [0 as c_char; 256];
    unsafe { cuDeviceGetName(name.as_mut_ptr(), name.len() as c_int, dev) };
    let name = unsafe { CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .replace(' ', "_");
    let sms = sm_count().unwrap_or(0);
    let memclk = dev_attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
    let l2 = dev_attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
    let major = dev_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    let minor = dev_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    let mut driver = 0;
    unsafe { cuDriverGetVersion(&mut driver) };
    let mut s = format!(
        "{kind} v{CACHE_VERSION} gpu={name} sms={sms} memclk_khz={memclk} l2={l2} cc={major}.{minor} driver={driver} \
         runtime={} kernels={manifest_hash:016x}",
        runtime_version()
    );
    // snprintf into char[512].
    s.truncate(511);
    s
}

/// One cache file per (kind, device key): <dir>/q36k-<kind>-<fnv1a(key) hex>.txt, a "key ..." line followed by data
/// lines. load() keeps the data lines only if the stored key matches.
pub(crate) struct CacheFile {
    pub path: String,
    pub key: String,
    pub lines: Vec<String>,
}

/// mkdir -p.
fn make_dirs(dir: &str) -> bool {
    let b = dir.as_bytes();
    for i in 1..=b.len() {
        if i == b.len() || b[i] == b'/' {
            let part = &dir[..i];
            let c = std::ffi::CString::new(part).unwrap_or_default();
            if unsafe { libc_mkdir(c.as_ptr(), 0o775) } != 0
                && std::io::Error::last_os_error().raw_os_error() != Some(EEXIST)
            {
                return false;
            }
        }
    }
    true
}

const EEXIST: i32 = 17;
extern "C" {
    #[link_name = "mkdir"]
    fn libc_mkdir(path: *const c_char, mode: u32) -> c_int;
}

impl CacheFile {
    pub(crate) fn new(dir: Option<&str>, kind: &str, key: String) -> Self {
        let mut path = String::new();
        if let Some(d) = dir.filter(|d| !d.is_empty()) {
            let mut name = format!("/q36k-{kind}-{:016x}.txt", fnv1a(&key));
            name.truncate(95); // char name[96]
            path = format!("{d}{name}");
        }
        CacheFile {
            path,
            key,
            lines: Vec::new(),
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        !self.path.is_empty()
    }

    pub(crate) fn load(&mut self) {
        self.lines.clear();
        if !self.enabled() {
            return;
        }
        let Ok(f) = std::fs::File::open(&self.path) else {
            return;
        };
        let mut lines = std::io::BufReader::new(f).split(b'\n');
        match lines.next() {
            Some(Ok(l)) if l == format!("key {}", self.key).as_bytes() => {}
            _ => return,
        }
        for l in lines {
            let Ok(l) = l else { break };
            if !l.is_empty() && l[0] != b'#' {
                self.lines.push(String::from_utf8_lossy(&l).into_owned());
            }
        }
    }

    /// Writes to a temporary file and renames it over the cache (concurrent writers: last one wins).
    pub(crate) fn save(&self) -> bool {
        if !self.enabled() {
            return true;
        }
        let dir = match self.path.rfind('/') {
            Some(i) => &self.path[..i],
            None => self.path.as_str(),
        };
        if !dir.is_empty() && !make_dirs(dir) {
            return false;
        }
        let tmp = format!("{}.tmp.{}", self.path, std::process::id());
        {
            let Ok(f) = std::fs::File::create(&tmp) else {
                return false;
            };
            let mut w = std::io::BufWriter::new(f);
            let mut ok = writeln!(w, "key {}", self.key).is_ok();
            for l in &self.lines {
                ok = ok && writeln!(w, "{l}").is_ok();
            }
            if !ok || w.flush().is_err() {
                return false;
            }
        }
        std::fs::rename(&tmp, &self.path).is_ok()
    }

    /// Replace the data lines by `lines` and [`save`](Self::save); a failed write is reported on stderr (the tuning
    /// result stands, only the cache is missing).
    pub(crate) fn store(&mut self, lines: Vec<String>) {
        self.lines = lines;
        if !self.save() {
            eprintln!("q36k: cannot write tuning cache {}", self.path);
        }
    }
}

/// Owning device allocation (cudaMalloc / cudaFree).
pub(crate) struct DevBuf {
    pub p: DevPtr,
}

impl Default for DevBuf {
    fn default() -> Self {
        DevBuf { p: DevPtr::NULL }
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.p.is_null() {
            unsafe { cuMemFree(self.p.addr()) };
        }
    }
}

impl DevBuf {
    pub(crate) fn alloc(&mut self, bytes: i64) -> CUresult {
        if !self.p.is_null() {
            unsafe { cuMemFree(self.p.addr()) };
        }
        self.p = DevPtr::NULL;
        if let Err(r) = ensure_context() {
            return r;
        }
        let mut d: CUdeviceptr = 0;
        let r = unsafe { cuMemAlloc(&mut d, bytes.max(256) as usize) };
        if r == CUDA_SUCCESS {
            self.p = DevPtr::new(d);
        }
        r
    }
}

/// Pseudo-random finite e4m3 bytes (|x| < 2).
pub(crate) fn fill_e4m3(p: DevPtr, bytes: i64, seed: u32, s: Stream) -> CUresult {
    let words: i64 = bytes / 4;
    let cfg = LaunchConfig::plain(dim1(FILL_GRID), dim1(FILL_BLOCK), 0, s);
    launch!(k::gemm_tune::Q36K_TUNE_FILL_E4M3_KERNEL, &cfg; p, words, seed)
}

/// bf16 uniform in [-1, 1).
pub(crate) fn fill_bf16(p: DevPtr, elems: i64, seed: u32, s: Stream) -> CUresult {
    let cfg = LaunchConfig::plain(dim1(FILL_GRID), dim1(FILL_BLOCK), 0, s);
    launch!(k::gemm_tune::Q36K_TUNE_FILL_BF16_KERNEL, &cfg; p, elems, seed)
}

/// A constant byte (cudaMemsetAsync).
pub(crate) fn fill_byte(p: DevPtr, bytes: i64, v: u8, s: Stream) -> CUresult {
    unsafe { cuMemsetD8Async(p.addr(), v, bytes as usize, s.as_raw()) }
}

struct Graph {
    g: CUgraph,
    e: CUgraphExec,
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            if !self.e.is_null() {
                cuGraphExecDestroy(self.e);
            }
            if !self.g.is_null() {
                cuGraphDestroy(self.g);
            }
        }
    }
}
fn graph() -> Graph {
    Graph {
        g: std::ptr::null_mut(),
        e: std::ptr::null_mut(),
    }
}

struct Events(Vec<CUevent>);
impl Drop for Events {
    fn drop(&mut self) {
        for &e in &self.0 {
            if !e.is_null() {
                unsafe { cuEventDestroy(e) };
            }
        }
    }
}

/// Captures one CUDA graph holding `segments` segments, segment i = issue(i), separated by timing event records;
/// replays it once to warm up and then `reps` times. us[i] = median over the replays of segment i's elapsed time
/// (microseconds); samples (optional): samples[i][r] = segment i's time in replay r. Errors: issue()'s, or a failed
/// driver call as `op`'s CUDA error.
pub(crate) fn time_segments(
    op: &'static str,
    stream: Stream,
    segments: i32,
    issue: &mut dyn FnMut(i32) -> Result<()>,
    reps: i32,
    us: &mut Vec<f64>,
    mut samples: Option<&mut Vec<Vec<f64>>>,
) -> Result<()> {
    let nseg = segments.max(0) as usize;
    us.clear();
    us.resize(nseg, 0.0);
    if let Some(s) = samples.as_deref_mut() {
        s.clear();
        s.resize(nseg, Vec::new());
    }
    if segments <= 0 {
        return Ok(());
    }
    let stream = stream.as_raw();
    let mut ev = Events(vec![std::ptr::null_mut(); nseg + 1]);
    for e in ev.0.iter_mut() {
        cuda(op, unsafe { cuEventCreate(e, CU_EVENT_DEFAULT) })?;
    }
    let mut gr = graph();
    cuda(op, unsafe {
        cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
    })?;
    let mut st = cuda(op, unsafe {
        cuEventRecordWithFlags(ev.0[0], stream, CU_EVENT_RECORD_EXTERNAL)
    });
    let mut i = 0;
    while i < segments && st.is_ok() {
        st = issue(i).and_then(|()| {
            cuda(op, unsafe {
                cuEventRecordWithFlags(ev.0[i as usize + 1], stream, CU_EVENT_RECORD_EXTERNAL)
            })
        });
        i += 1;
    }
    let end = unsafe { cuStreamEndCapture(stream, &mut gr.g) };
    st?;
    cuda(op, end)?;
    cuda(op, unsafe { cuGraphInstantiateWithFlags(&mut gr.e, gr.g, 0) })?;
    cuda(op, unsafe { cuGraphLaunch(gr.e, stream) })?;
    cuda(op, unsafe { cuStreamSynchronize(stream) })?;
    let mut t: Vec<Vec<f32>> = vec![Vec::new(); nseg];
    for _ in 0..reps {
        cuda(op, unsafe { cuGraphLaunch(gr.e, stream) })?;
        cuda(op, unsafe { cuStreamSynchronize(stream) })?;
        for i in 0..nseg {
            let mut ms = 0f32;
            cuda(op, unsafe { cuEventElapsedTime(&mut ms, ev.0[i], ev.0[i + 1]) })?;
            t[i].push(ms);
            if let Some(s) = samples.as_deref_mut() {
                s[i].push(1e3 * ms as f64);
            }
        }
    }
    for i in 0..nseg {
        let v = &mut t[i];
        v.sort_by(|a, b| a.total_cmp(b));
        us[i] = if v.is_empty() { 0.0 } else { 1e3 * v[v.len() / 2] as f64 };
    }
    Ok(())
}

/// Whether a candidate with per-replay times `a` beats one with times `b` measured in the same replays:
/// median(a) * (1 + margin) < median(b) and a < b in at least 80% of the replays.
pub(crate) fn clearly_faster(a: &[f64], b: &[f64], margin: f64) -> bool {
    let n = a.len().min(b.len());
    if n == 0 {
        return false;
    }
    let median = |v: &[f64]| {
        let mut v = v.to_vec();
        v.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };
    let wins = (0..n).filter(|&r| a[r] < b[r]).count();
    median(a) * (1.0 + margin) < median(b) && 5 * wins >= 4 * n
}

/// CTAs of the largest kernel `issue()` enqueues on `stream` (gridDim x * y * z, read from a captured, never
/// launched graph). Errors: issue()'s, or a failed driver call as `op`'s CUDA error.
pub(crate) fn launch_ctas(op: &'static str, stream: Stream, issue: &mut dyn FnMut() -> Result<()>) -> Result<i64> {
    let stream = stream.as_raw();
    let mut gr = graph();
    cuda(op, unsafe {
        cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
    })?;
    let st = issue();
    let end = unsafe { cuStreamEndCapture(stream, &mut gr.g) };
    st?;
    cuda(op, end)?;
    let mut n = 0usize;
    cuda(op, unsafe { cuGraphGetNodes(gr.g, std::ptr::null_mut(), &mut n) })?;
    let mut nodes: Vec<CUgraphNode> = vec![std::ptr::null_mut(); n];
    if n > 0 {
        cuda(op, unsafe { cuGraphGetNodes(gr.g, nodes.as_mut_ptr(), &mut n) })?;
    }
    let mut ctas = 0i64;
    for &node in &nodes {
        let mut ty: c_int = 0;
        cuda(op, unsafe { cuGraphNodeGetType(node, &mut ty) })?;
        if ty != CU_GRAPH_NODE_TYPE_KERNEL {
            continue;
        }
        let mut p: CUDA_KERNEL_NODE_PARAMS_v2 = unsafe { std::mem::zeroed() };
        cuda(op, unsafe { cuGraphKernelNodeGetParams(node, &mut p) })?;
        ctas = ctas.max(p.gridDimX as i64 * p.gridDimY as i64 * p.gridDimZ as i64);
    }
    Ok(ctas)
}

/// Runs `issue(0)` in a graph until `ms` milliseconds of GPU time have passed (clock ramp-up).
pub(crate) fn warm_up(
    op: &'static str,
    stream: Stream,
    issue: &mut dyn FnMut(i32) -> Result<()>,
    ms: f64,
) -> Result<()> {
    let mut done = 0.0;
    let mut it = 0;
    while it < 1000 && done < ms * 1e3 {
        let mut us = Vec::new();
        time_segments(op, stream, 1, issue, 3, &mut us, None)?;
        done += 4.0 * us[0]; // warm-up replay + 3 timed ones
        it += 1;
    }
    Ok(())
}

/// Verbose per-point log on stderr when Q36K_TUNE_LOG is set (non-empty, not "0").
pub(crate) fn log_enabled() -> bool {
    std::env::var_os("Q36K_TUNE_LOG").is_some_and(|v| !v.is_empty() && v != "0")
}
