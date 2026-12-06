// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-step metadata arena: int32 (and raw byte) arrays are appended on the host into a pinned staging buffer and
//! uploaded with one H2D copy into a device buffer of the same layout. `push` returns the device address the array
//! will have after `upload`. `begin` sizes the arena for the step (it may reallocate, so it is called before any
//! push). Callers must not begin a new step on an arena before the stream has finished the step that last used it
//! (the executor alternates two arenas and waits for each step's sampler output before preparing the next).

use anyhow::{ensure, Result};
use q36_cuda::{DevPtr, DeviceBuffer, PinnedBuffer, Stream};

pub struct MetaArena {
    host: PinnedBuffer,
    dev: DeviceBuffer,
    /// Bytes used this step.
    len: usize,
}

impl MetaArena {
    pub fn new(bytes: usize) -> Result<Self> {
        Ok(Self { host: PinnedBuffer::alloc(bytes)?, dev: DeviceBuffer::alloc(bytes)?, len: 0 })
    }

    /// Start a step needing at most `bytes` (each push adds up to 16 bytes of alignment padding: include it).
    pub fn begin(&mut self, bytes: usize) -> Result<()> {
        self.len = 0;
        if bytes > self.host.len() {
            let cap = bytes.next_power_of_two();
            self.host = PinnedBuffer::alloc(cap)?;
            self.dev = DeviceBuffer::alloc(cap)?;
        }
        Ok(())
    }

    fn take(&mut self, n: usize) -> Result<usize> {
        let start = self.len.div_ceil(16) * 16;
        ensure!(start + n <= self.host.len(), "metadata arena overflow ({} > {})", start + n, self.host.len());
        self.len = start + n;
        Ok(start)
    }

    /// Append raw bytes (16-byte aligned start); returns the future device address.
    pub fn push_t<T: Copy>(&mut self, data: &[T]) -> Result<DevPtr> {
        let n = std::mem::size_of_val(data);
        let start = self.take(n)?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, self.host.as_ptr().add(start), n) };
        Ok(self.dev.ptr().add(start))
    }

    pub fn push(&mut self, data: &[i32]) -> Result<DevPtr> {
        self.push_t(data)
    }

    /// Reserve `n` zeroed int32 (device scratch written by kernels, e.g. outputs).
    pub fn zeros(&mut self, n: usize) -> Result<DevPtr> {
        let start = self.take(n * 4)?;
        unsafe { std::ptr::write_bytes(self.host.as_ptr().add(start), 0, n * 4) };
        Ok(self.dev.ptr().add(start))
    }

    /// Device base address (changes only when `begin` grows the arena).
    pub fn base(&self) -> DevPtr {
        self.dev.ptr()
    }

    pub fn upload(&self, s: &Stream) -> Result<()> {
        if self.len > 0 {
            unsafe { s.h2d(self.dev.ptr(), self.host.as_ptr(), self.len)? };
        }
        Ok(())
    }
}
