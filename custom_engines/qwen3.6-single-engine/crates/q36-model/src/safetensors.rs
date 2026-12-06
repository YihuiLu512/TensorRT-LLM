// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Safetensors checkpoint index (headers only) and a parallel host->device uploader.
//!
//! The HF checkpoint may sit on a network filesystem. Reads go through `pread` from several threads into per-thread pinned
//! double buffers, each followed by an async H2D copy on the thread's own stream, so file reads, PCIe/C2C copies
//! and other threads overlap.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{bail, ensure, Context, Result};
use q36_cuda::{DevPtr, Event, PinnedBuffer, Stream};

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file: usize,
    /// Absolute byte offset of the data in the file.
    pub offset: u64,
    pub bytes: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct Checkpoint {
    pub dir: PathBuf,
    files: Vec<File>,
    tensors: HashMap<String, TensorInfo>,
}

impl Checkpoint {
    /// Open every `*.safetensors` shard in `dir` and parse its header.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("read_dir {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        ensure!(!paths.is_empty(), "no *.safetensors in {}", dir.display());
        let mut files = Vec::new();
        let mut tensors = HashMap::new();
        for (fi, p) in paths.iter().enumerate() {
            let f = File::open(p).with_context(|| format!("open {}", p.display()))?;
            let mut len = [0u8; 8];
            f.read_exact_at(&mut len, 0)?;
            let hlen = u64::from_le_bytes(len) as usize;
            let mut hdr = vec![0u8; hlen];
            f.read_exact_at(&mut hdr, 8)?;
            let v: serde_json::Value = serde_json::from_slice(&hdr).with_context(|| format!("header {}", p.display()))?;
            let base = 8 + hlen as u64;
            for (name, t) in v.as_object().context("header not an object")? {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = t["dtype"].as_str().context("dtype")?.to_string();
                let shape: Vec<usize> =
                    t["shape"].as_array().context("shape")?.iter().map(|d| d.as_u64().unwrap() as usize).collect();
                let off = t["data_offsets"].as_array().context("data_offsets")?;
                let (b, e) = (off[0].as_u64().unwrap(), off[1].as_u64().unwrap());
                tensors.insert(
                    name.clone(),
                    TensorInfo { name: name.clone(), dtype, shape, file: fi, offset: base + b, bytes: (e - b) as usize },
                );
            }
            files.push(f);
        }
        Ok(Self { dir: dir.to_path_buf(), files, tensors })
    }

    pub fn get(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).with_context(|| format!("tensor {name} not in checkpoint"))
    }

    /// Look up `name`, check dtype BF16 and shape.
    pub fn bf16(&self, name: &str, shape: &[usize]) -> Result<&TensorInfo> {
        let t = self.get(name)?;
        if t.dtype != "BF16" || t.shape != shape {
            bail!("{name}: expected BF16 {shape:?}, checkpoint has {} {:?}", t.dtype, t.shape);
        }
        Ok(t)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }
}

/// One copy job: the whole tensor `t` to device address `dst`.
pub struct Upload<'a> {
    pub t: &'a TensorInfo,
    pub dst: DevPtr,
}

struct Worker {
    stream: Stream,
    bufs: [PinnedBuffer; 2],
    done: [Event; 2],
    used: [bool; 2],
}

/// Thread pool of pinned staging buffers for H2D uploads.
pub struct Uploader {
    workers: Vec<Mutex<Worker>>,
    chunk: usize,
    pub bytes: AtomicU64,
}

impl Uploader {
    pub fn new(threads: usize, chunk: usize) -> Result<Self> {
        let mut workers = Vec::new();
        for _ in 0..threads {
            workers.push(Mutex::new(Worker {
                stream: Stream::new()?,
                bufs: [PinnedBuffer::alloc(chunk)?, PinnedBuffer::alloc(chunk)?],
                done: [Event::new(false)?, Event::new(false)?],
                used: [false; 2],
            }));
        }
        Ok(Self { workers, chunk, bytes: AtomicU64::new(0) })
    }

    /// Upload all jobs; returns when every copy has completed.
    pub fn run(&self, ck: &Checkpoint, jobs: &[Upload]) -> Result<()> {
        // Split into chunks; interleave big tensors so all threads stream.
        let mut chunks = Vec::new();
        for j in jobs {
            let mut o = 0;
            while o < j.t.bytes {
                let n = (j.t.bytes - o).min(self.chunk);
                chunks.push((j.t.file, j.t.offset + o as u64, n, j.dst.add(o)));
                o += n;
            }
        }
        let next = AtomicUsize::new(0);
        let err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        std::thread::scope(|s| {
            for w in &self.workers {
                let (chunks, next, err) = (&chunks, &next, &err);
                s.spawn(move || {
                    let mut w = w.lock().unwrap();
                    let mut k = 0usize;
                    let r = (|| -> Result<()> {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= chunks.len() || err.lock().unwrap().is_some() {
                                break;
                            }
                            let (file, off, n, dst) = chunks[i];
                            let b = k & 1;
                            k += 1;
                            if w.used[b] {
                                w.done[b].synchronize()?;
                            }
                            let buf = unsafe { std::slice::from_raw_parts_mut(w.bufs[b].as_ptr(), n) };
                            ck.files[file].read_exact_at(buf, off).context("pread checkpoint")?;
                            unsafe { w.stream.h2d(dst, buf.as_ptr(), n)? };
                            w.done[b].record(&w.stream)?;
                            w.used[b] = true;
                            self.bytes.fetch_add(n as u64, Ordering::Relaxed);
                        }
                        w.stream.synchronize()?;
                        w.used = [false; 2];
                        Ok(())
                    })();
                    if let Err(e) = r {
                        err.lock().unwrap().get_or_insert(e);
                    }
                });
            }
        });
        match err.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}
