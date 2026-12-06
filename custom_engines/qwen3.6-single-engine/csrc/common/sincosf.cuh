// sincosf without fp64 instructions: the same values as CUDA's sincosf, bit for bit, for every non-NaN fp32 input
// (NaN inputs give NaN results).
//
// Why: CUDA's sincosf (libdevice __nv_sincosf, CUDA 13.4) reduces |x| >= 105,615 by Payne-Hanek and converts the
// 64-bit remainder with three fp64 instructions (I2F.F64.S64, DMUL, F2F.F32.F64). The RoPE tables of the prep
// kernels hit that path for positions >= 105,615 (inv_freq 1) and >= 174,770 (inv_freq 0.604), and a launch that
// executes fp64 runs at a 5-11 % lower SM clock on Rubin (ROTFUSE e70), even for 2 instructions.
//
// How: the fast path, the polynomials and the quadrant logic are libdevice's, operation for operation (the same
// fp32 constants, explicit rounding intrinsics so nothing contracts). The slow path keeps libdevice's integer
// Payne-Hanek product and replaces the fp64 tail r = (float)((double)(int64)v * (pi/2 * 2^-64)) by integer
// arithmetic that rounds exactly as that chain does: v to 53 bits (int64 -> double), the 106-bit product with
// pi/2's 53-bit significand to 53 bits (DMUL), then to 24 bits (double -> float), each round-to-nearest-even.
// Bitwise equality with the toolkit's sincosf is tested over all 2^32 inputs and the RoPE domain by
// csrc/tests/test_sincosf.cu (on the GPU; build line in its header). CUDA 13.4.92 and 13.5.0 libdevice have the same
// __nv_sincosf. A new toolkit major version stops the build below: re-run the test, then widen the check.
#pragma once

#include <cstdint>

#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ != 13
#error "q36k::sincosf_nofp64 replicates CUDA 13 libdevice sincosf: re-run csrc/tests/test_sincosf.cu, then update this check"
#endif

namespace q36k {

namespace sincosf_detail {

// 2/pi in fixed point, least significant word first (libdevice __cudart_i2opi_f).
__device__ __forceinline__ uint32_t i2opi(int i) {
  return i == 0 ? 0x3C439041u : i == 1 ? 0xDB629599u : i == 2 ? 0xF534DDC0u : i == 3 ? 0xFC2757D1u
       : i == 4 ? 0x4E441529u : 0xA2F9836Eu;
}

struct Reduced {
  float r;  // a - q pi/2
  int q;    // quadrant
};

// Payne-Hanek reduction of a finite |a| >= 105,615, as libdevice's slow path returns it. Out of line (returned in
// registers): only positions past ~105K run it, and the callers' unrolled loops stay small.
__device__ __noinline__ Reduced slow_reduce(float a) {
  const uint32_t ua = __float_as_uint(a);
  uint32_t sign = ua & 0x80000000u;
  const uint32_t e = ((ua >> 23) & 0xFFu) - 128u;
  const uint32_t ia = (ua << 8) | 0x80000000u;
  // 32 x 192-bit product of the significand with 2/pi: words w[0..6] (libdevice result[]).
  uint32_t w[7];
  uint32_t carry = 0;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    uint32_t lo, hi;
    asm("{\n\tmad.lo.cc.u32 %0, %2, %3, %4;\n\tmadc.hi.u32 %1, %2, %3, 0;\n\t}"
        : "=r"(lo), "=r"(hi)
        : "r"(i2opi(i)), "r"(ia), "r"(carry));
    w[i] = lo;
    carry = hi;
  }
  w[6] = carry;
  // Words b + 2, b + 1, b with b = 4 - (e >> 5) in [1, 4] (selects: no local array).
  const uint32_t b = 4u - (e >> 5);
  const uint32_t w2 = b == 1 ? w[3] : b == 2 ? w[4] : b == 3 ? w[5] : w[6];
  const uint32_t w1 = b == 1 ? w[2] : b == 2 ? w[3] : b == 3 ? w[4] : w[5];
  const uint32_t w0 = b == 1 ? w[1] : b == 2 ? w[2] : b == 3 ? w[3] : w[4];
  const uint32_t s = e & 31u;
  uint32_t hi = w2, lo = w1;
  if (s != 0) {
    hi = (w2 << s) + (w1 >> (32u - s));
    lo = (w1 << s) + (w0 >> (32u - s));
  }
  const uint32_t h2 = (hi << 2) + (lo >> 30);
  const uint32_t half = h2 >> 31;  // fraction >= 1/2: next quadrant, remainder from it
  int q = static_cast<int>((hi >> 30) + half);
  if (sign) q = -q;
  uint64_t v = (static_cast<uint64_t>(h2) << 32) | static_cast<uint64_t>(lo << 2);
  if (half) {
    v = ~v;
    sign ^= 0x80000000u;
  }
  // v in [0, 2^63): r = (float)((double)v * 0x3BF921FB54442D19), each rounding to nearest even, in integers.
  float r = 0.f;
  if (v != 0) {
    // (double)v: v to 53 significant bits, value m 2^sh.
    int sh = 0;
    uint64_t m = v;
    const int n = 64 - __clzll(static_cast<long long>(v));
    if (n > 53) {
      sh = n - 53;
      m = v >> sh;
      const uint64_t rest = v << (64 - sh);  // dropped bits, left aligned
      if (rest > 0x8000000000000000ull || (rest == 0x8000000000000000ull && (m & 1))) {
        ++m;
        if (m >> 53) {
          m >>= 1;
          ++sh;
        }
      }
    }
    // DMUL: the exact product m x significand(pi/2) (<= 106 bits; constant = 0x1921FB54442D19 2^-116) to 53 bits.
    constexpr uint64_t kPio2 = 0x1921FB54442D19ull;
    const uint64_t pl = m * kPio2, ph = __umul64hi(m, kPio2);
    const int lz = ph ? __clzll(static_cast<long long>(ph)) : 64 + __clzll(static_cast<long long>(pl));
    uint64_t top, low;  // the product shifted so that its leading bit is bit 127 of top:low
    if (lz >= 64) {
      top = pl << (lz - 64);
      low = 0;
    } else if (lz == 0) {
      top = ph;
      low = pl;
    } else {
      top = (ph << lz) | (pl >> (64 - lz));
      low = pl << lz;
    }
    int ex = 127 - lz + sh - 116;  // exponent of the leading bit
    uint64_t d = top >> 11;        // 53 bits
    const uint64_t rb = top & 0x7FFull;
    if (rb > 0x400ull || (rb == 0x400ull && (low != 0 || (d & 1)))) {
      ++d;
      if (d >> 53) {
        d >>= 1;
        ++ex;
      }
    }
    // double -> float: 53 to 24 bits. Always a normal float: v is in [1, 2^63), so r is in [2^-64 pi/2, 0.786) and
    // its exponent in [-64, -1].
    uint32_t f = static_cast<uint32_t>(d >> 29);
    const uint32_t rf = static_cast<uint32_t>(d) & 0x1FFFFFFFu;
    if (rf > 0x10000000u || (rf == 0x10000000u && (f & 1))) {
      ++f;
      if (f >> 24) {
        f >>= 1;
        ++ex;
      }
    }
    r = __uint_as_float((static_cast<uint32_t>(ex + 127) << 23) | (f & 0x7FFFFFu));
  }
  return {sign ? -r : r, q};
}

}  // namespace sincosf_detail

// sin(a), cos(a) as CUDA 13.4's sincosf (no FTZ), without fp64 instructions.
__device__ __forceinline__ void sincosf_nofp64(float a, float* sp, float* cp) {
  int q = __float2int_rn(__fmul_rn(a, __uint_as_float(0x3F22F983u)));  // a 2/pi
  const float qf = __int2float_rn(q);
  float t = __fmaf_rn(qf, __uint_as_float(0xBFC90FDAu), a);  // three-part pi/2
  t = __fmaf_rn(qf, __uint_as_float(0xB3A22168u), t);
  t = __fmaf_rn(qf, __uint_as_float(0xA7C234C5u), t);
  if (fabsf(a) >= 105615.0f) {
    if (fabsf(a) == __uint_as_float(0x7F800000u)) {
      t = __fmul_rn(a, 0.0f);
      q = 0;
    } else {
      const sincosf_detail::Reduced rq = sincosf_detail::slow_reduce(a);
      t = rq.r;
      q = rq.q;
    }
  }
  const float t2 = __fmul_rn(t, t);
  float c = __fmaf_rn(__uint_as_float(0x37CBAC00u), t2, __uint_as_float(0xBAB607EDu));
  c = __fmaf_rn(c, t2, __uint_as_float(0x3D2AAABBu));
  c = __fmaf_rn(c, t2, __uint_as_float(0xBEFFFFFFu));
  c = __fmaf_rn(c, t2, 1.0f);
  const float t3 = __fmaf_rn(t2, t, 0.0f);
  float s = __fmaf_rn(__uint_as_float(0xB94D4153u), t2, __uint_as_float(0x3C0885E4u));
  s = __fmaf_rn(s, t2, __uint_as_float(0xBE2AAAA8u));
  s = __fmaf_rn(s, t3, t);
  if (q & 1) {
    const float x = s;
    s = c;
    c = x;
  }
  if (q & 2) s = -s;
  if ((q + 1) & 2) c = -c;
  *sp = s;
  *cp = c;
}

}  // namespace q36k
