// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Content hash chain over full token blocks, and the hasher of the scheduler's maps.
//!
//! `h_j = H(h_{j-1}, tokens[j*B..(j+1)*B])` with `h_{-1} = ROOT`. 128-bit, two independent 64-bit lanes of a
//! multiply/xorshift mixer (murmur3 finaliser). Not cryptographic: the cache trusts its clients (single tenant).

pub type BlockHash = u128;

pub const ROOT: BlockHash = 0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c834;

#[inline]
fn fmix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

pub fn block_hash(parent: BlockHash, tokens: &[u32]) -> BlockHash {
    let mut a = (parent as u64) ^ 0x243f_6a88_85a3_08d3;
    let mut b = ((parent >> 64) as u64) ^ 0x1319_8a2e_0370_7344;
    let (pairs, rest) = tokens.as_chunks::<2>();
    for &[t0, t1] in pairs {
        let x = (t0 as u64) | ((t1 as u64) << 32);
        a = fmix(a.wrapping_add(x).wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(23);
        b = fmix((b ^ x).wrapping_mul(0xbf58_476d_1ce4_e5b9)).wrapping_add(0x94d0_49bb_1331_11eb);
    }
    if let [t] = rest {
        let x = (*t as u64) | (1 << 63);
        a = fmix(a.wrapping_add(x).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        b = fmix((b ^ x).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    }
    let n = tokens.len() as u64;
    a = fmix(a ^ n);
    b = fmix(b ^ n.rotate_left(32) ^ a);
    ((b as u128) << 64) | a as u128
}

/// Extends `hashes` to cover every full block of `tokens`.
pub fn extend_hashes(hashes: &mut Vec<BlockHash>, tokens: &[u32], block: usize) {
    let full = tokens.len() / block;
    while hashes.len() < full {
        let j = hashes.len();
        let parent = if j == 0 { ROOT } else { hashes[j - 1] };
        hashes.push(block_hash(parent, &tokens[j * block..(j + 1) * block]));
    }
}

/// Map hasher for keys that are block hashes (already uniform) or request / node ids: one multiply-xorshift round
/// instead of SipHash (the prefix tree looks up every block of a prompt, and the sequence map is read several times
/// per running request per step). No DoS resistance, like the block hash itself.
#[derive(Clone, Copy, Default)]
pub(crate) struct IdHasher(u64);

impl IdHasher {
    #[inline]
    fn add(&mut self, x: u64) {
        let h = (self.0 ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = h ^ (h >> 29);
    }
}

impl std::hash::Hasher for IdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(b));
        }
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.add(x as u64);
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.add(x);
    }
    #[inline]
    fn write_u128(&mut self, x: u128) {
        self.add(x as u64 ^ ((x >> 64) as u64).rotate_left(32));
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.add(x as u64);
    }
}

pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<IdHasher>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_depends_on_prefix_and_content() {
        let a: Vec<u32> = (0..256).collect();
        let mut b = a.clone();
        b[3] = 7;
        let (mut ha, mut hb) = (vec![], vec![]);
        extend_hashes(&mut ha, &a, 128);
        extend_hashes(&mut hb, &b, 128);
        assert_ne!(ha[0], hb[0]);
        // Identical second-block content, different prefix -> different hash.
        assert_eq!(a[128..], b[128..]);
        assert_ne!(ha[1], hb[1]);
        let mut hc = vec![];
        extend_hashes(&mut hc, &a[..200], 128);
        assert_eq!(hc, ha[..1]);
    }
}
