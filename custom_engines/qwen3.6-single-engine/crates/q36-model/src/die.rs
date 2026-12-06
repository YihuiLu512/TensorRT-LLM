// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SM -> die table of a two-die device ([`DieMap`], probed with [`q36k::die::probe`]) for die-aware kernels.

use q36_cuda::{locality_domains, DeviceBuffer, LocalizedBuffer, Stream};
use q36k::die::{MAX_SMS, PROBE_MIN_BYTES};
use q36k::DevPtr;

/// The probed SM -> die table of a two-die device: `sm_die` is the device table die-aware kernels take
/// (`MAX_SMS` bytes indexed by %smid), the rest is its host copy for planning and logs.
pub struct DieMap {
    pub sm_die: DeviceBuffer,
    /// Host copy of the table (0 / 1, 0xFF for SM ids that do not exist).
    pub host: Vec<u8>,
    pub sms_per_die: [u32; 2],
    /// Smallest far / near load-latency ratio over the SMs (> 1 when every SM's die is unambiguous).
    pub min_far_near: f32,
}

impl DieMap {
    /// Probe device `ordinal` (the current device) on `stream`; None on single-domain devices. Allocates and frees
    /// 2 x 64 MiB of die-local scratch and synchronizes `stream`. Call at startup on an idle device.
    pub fn probe(ordinal: i32, stream: &Stream) -> Result<Option<Self>, Box<dyn std::error::Error + Send + Sync>> {
        if locality_domains(ordinal)? != 2 {
            return Ok(None);
        }
        let per_die = PROBE_MIN_BYTES.next_multiple_of(LocalizedBuffer::granularity(ordinal)?);
        let pool = LocalizedBuffer::split(ordinal, 2 * per_die, per_die)?;
        let table_bytes = MAX_SMS as usize;
        let sm_die = DeviceBuffer::alloc(table_bytes)?;
        let lat_dev = DeviceBuffer::alloc(table_bytes * 2 * 4)?;
        unsafe {
            q36k::die::probe(
                DevPtr::new(sm_die.ptr().0),
                Some(DevPtr::new(lat_dev.ptr().0)),
                DevPtr::new(pool.ptr().0),
                per_die,
                stream.raw().into(),
            )?
        };
        let mut host = vec![0u8; table_bytes];
        let mut lat = vec![0f32; table_bytes * 2];
        unsafe {
            stream.d2h(host.as_mut_ptr(), sm_die.ptr(), table_bytes)?;
            stream.d2h(lat.as_mut_ptr() as *mut u8, lat_dev.ptr(), table_bytes * 2 * 4)?;
        }
        stream.synchronize()?;
        let mut sms_per_die = [0u32; 2];
        let mut min_far_near = f32::INFINITY;
        for (s, &d) in host.iter().enumerate() {
            if d <= 1 {
                sms_per_die[d as usize] += 1;
                let (l0, l1) = (lat[2 * s], lat[2 * s + 1]);
                min_far_near = min_far_near.min(l0.max(l1) / l0.min(l1).max(1.0));
            }
        }
        Ok(Some(Self {
            sm_die,
            host,
            sms_per_die,
            min_far_near,
        }))
    }
}
