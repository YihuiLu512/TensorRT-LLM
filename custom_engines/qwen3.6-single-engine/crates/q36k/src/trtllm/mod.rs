// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared host pieces of the trtllm-gen kernel runners (FMHA for attn, dense / batched GEMM for gemm and moe): TMA
//! descriptor builders, KernelParams helpers, cubin module caches over crate::blobs. Used by the gemm, attn and moe
//! areas.
//!
//! - [`gen`]: the `trtllm::gen` enums and helpers (Dtype, MmaKind, SfLayout, CudaArch, Sparsity, ceil_div, ...).
//! - [`tma`]: `buildNdTmaDescriptor` / `buildSfTmaDescriptor` (TmaDescriptor.h).
//! - [`gemm`]: the dense GEMM export (GemmOptions.h, KernelParams.h, GemmInterface.h) over the fimoe/gemm blobs.
//! - `bmm`: the batched GEMM export over the fimoe/bmm blobs.

pub mod bmm;
pub mod gemm;
pub mod gen;
pub mod tma;

/// A trtllm-gen kernel name without its trailing arch suffix (`_sm107a`, `_sm100f`, `_sm103a`).
fn arch_stem(name: &[u8]) -> &[u8] {
    for sfx in [&b"_sm107a"[..], b"_sm100f", b"_sm103a"] {
        if let Some(s) = name.strip_suffix(sfx) {
            return s;
        }
    }
    name
}

/// `name` split around the MMA-K digits of its first `_m<M>x<N>x<K>_` token: (up to `x`, from the `_` after K); the
/// whole name and an empty tail without such a token.
fn split_mma_k(name: &[u8]) -> (&[u8], &[u8]) {
    let digits = |s: &[u8], at: usize| s[at..].iter().take_while(|c| c.is_ascii_digit()).count();
    let mut i = 0;
    while i + 2 < name.len() {
        if name[i] == b'_' && name[i + 1] == b'm' {
            let mut j = i + 2;
            let mut ok = true;
            for sep in [b'x', b'x'] {
                let d = digits(name, j);
                ok &= d > 0 && name.get(j + d) == Some(&sep);
                if !ok {
                    break;
                }
                j += d + 1;
            }
            let d = if ok { digits(name, j) } else { 0 };
            if d > 0 && name.get(j + d) == Some(&b'_') {
                return (&name[..j], &name[j + d..]);
            }
        }
        i += 1;
    }
    (name, &[])
}

/// Whether two trtllm-gen kernel names are builds of one config for different archs: equal up to the arch suffix and
/// the MMA-K of the `_m<M>x<N>x<K>_` token. The shipped tactic tables name sm_107a kernels; a sm_103a bundle ships
/// their `_sm100f` twins (csrc/third_party/flashinfer_moe/tools/filter_metainfo.py), matched by this (after exact
/// names): the sm_107a MoE kernels use Rubin's 2x MMA-K (`x64`), their Sm100f twins MMA-K 32; the dense-GEMM twins
/// differ only in the suffix.
pub(crate) fn twin_names(a: &[u8], b: &[u8]) -> bool {
    split_mma_k(arch_stem(a)) == split_mma_k(arch_stem(b))
}

#[cfg(test)]
#[test]
fn twin_names_rule() {
    let a = b"bmm_MxE4m3_MxE4m3MxE4m3_Fp32_t128x8x256_s6_et128x8_m128x8x64_c1x1x1_rM_TN_swiGlu_dynB_sm107a";
    let b = b"bmm_MxE4m3_MxE4m3MxE4m3_Fp32_t128x8x256_s6_et128x8_m128x8x32_c1x1x1_rM_TN_swiGlu_dynB_sm100f";
    let c = b"bmm_MxE4m3_MxE4m3MxE4m3_Fp32_t128x8x256_s5_et128x8_m128x8x32_c1x1x1_rM_TN_swiGlu_dynB_sm100f";
    assert!(twin_names(a, b));
    assert!(twin_names(a, a));
    assert!(!twin_names(a, c));
    assert!(twin_names(
        b"gemm_x_t128x8x128_m128x8x32_c1_sm107a",
        b"gemm_x_t128x8x128_m128x8x32_c1_sm100f"
    ));
    assert!(!twin_names(
        b"gemm_x_m128x8x32_c1_sm107a",
        b"gemm_x_m128x16x32_c1_sm100f"
    ));
}

/// An error raised by the vendored host code (trtllm-gen / FlashInfer: upstream std::runtime_error / TLLM_CHECK /
/// CUDA checks): its what() text and, when a driver call failed, that call's CUresult. Area operations convert it with
/// [`Error::into_error`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub what: String,
    pub code: Option<crate::ffi::CUresult>,
}

impl Error {
    /// An error without a driver code (a failed check, a missing cubin, no kernel for the arguments).
    pub fn new(what: String) -> Self {
        Error { what, code: None }
    }

    /// A failed driver call: its CUresult and upstream's message.
    pub fn cuda(code: crate::ffi::CUresult, what: String) -> Self {
        Error { what, code: Some(code) }
    }

    /// `op`'s [`crate::Error`]: [`crate::Error::Cuda`] with the driver's code for a failed driver call, else
    /// [`crate::Error::Unsupported`] with the message.
    pub(crate) fn into_error(self, op: &'static str) -> crate::Error {
        match self.code {
            Some(code) => crate::Error::cuda(op, code),
            None => crate::Error::unsupported(op, self.what),
        }
    }
}

impl From<String> for Error {
    fn from(what: String) -> Self {
        Error::new(what)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.what)
    }
}
