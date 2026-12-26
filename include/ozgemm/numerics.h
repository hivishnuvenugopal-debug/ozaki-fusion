// Per-element arithmetic of the emulation, usable on CPU and GPU.
//
// These functions decide whether a result is right to the last bit, so they are
// kept apart from the kernels, which only move data. The CPU versions are tested
// against the exact Python reference for extreme values.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "ozgemm/crt_table.h"
#include "ozgemm/modular.h"

namespace ozgemm {

// ---- Bits of a double -----------------------------------------------------------

OZGEMM_HOST_DEVICE inline uint64_t to_bits(double x) {
  uint64_t b;
  memcpy(&b, &x, sizeof(b));  // compiles to a plain register move
  return b;
}

OZGEMM_HOST_DEVICE inline double from_bits(uint64_t b) {
  double x;
  memcpy(&x, &b, sizeof(x));
  return x;
}

// Number of leading zero bits; x must not be 0.
OZGEMM_HOST_DEVICE inline int count_leading_zeros(uint64_t x) {
#ifdef __CUDA_ARCH__
  return __clzll(static_cast<long long>(x));
#else
  return __builtin_clzll(x);
#endif
}

// 2^e for -1022 <= e <= 1023, built directly from the exponent field.
OZGEMM_HOST_DEVICE inline double pow2(int e) {
  return from_bits(static_cast<uint64_t>(e + 1023) << 52);
}

// x * 2^e for |e| <= 2000. A shift can be as large as 1136 (a row of subnormal
// numbers), which no single double can represent, so the factor is split in two.
// Exact unless the result is subnormal or overflows.
OZGEMM_HOST_DEVICE inline double times_pow2(double x, int e) {
  const int half = e >> 1;  // arithmetic shift, rounds down for negative e
  return x * pow2(half) * pow2(e - half);
}

// floor(log2(x)) for the magnitude bits of a finite, nonzero double.
OZGEMM_HOST_DEVICE inline int exponent_of(uint64_t magnitude_bits) {
  const int field = static_cast<int>(magnitude_bits >> 52);
  if (field != 0) return field - 1023;
  // Subnormal: the value is the bit pattern times 2^-1074.
  return 63 - count_leading_zeros(magnitude_bits) - 1074;
}

// ---- Step 1: scaling --------------------------------------------------------------

// trunc(x * 2^shift), an integer held in FP64. Always exact: if the product
// becomes subnormal and is rounded, it is far below 1 and truncates to 0 anyway.
OZGEMM_HOST_DEVICE inline double scale_entry(double x, int shift) {
  return trunc(times_pow2(x, shift));
}

// Largest s with 4^s * norm2 * 4^exponent <= limit, where norm2 * 4^exponent is
// an upper bound of a squared row norm. `ratio` must be limit / norm2 rounded
// down, so the result is never too large.
OZGEMM_HOST_DEVICE inline int shift_from_ratio(double ratio, int exponent) {
  // 4^u <= ratio  <=>  2u <= floor(log2(ratio)).
  return (exponent_of(to_bits(ratio)) >> 1) - exponent;
}

// ---- Step 2: residues ---------------------------------------------------------------

// x mod m as a balanced INT8, for an integer |x| < 2^78 held in FP64.
// inverse = 1/m rounded to FP64.
//
// Why it is exact:
//  1. q differs from x/m by at most 1/2 + |x/m| * 2^-52, below 2^19 in the
//     worst case. x - q*m is therefore below 2^27, and it is a multiple of the
//     last bit of x or q*m, so FP64 represents it. fma computes it without
//     rounding the product first.
//  2. The same step on this small integer gives the residue closest to 0. The
//     rounding error of r * inverse is far smaller than 1/(2m), the distance of
//     r/m from a tie for odd m, so rint cannot go the wrong way.
//  3. For m = 256 a tie can give +128. The conversion to INT8 keeps the low 8
//     bits, which turns it into -128, the value the reference uses.
OZGEMM_HOST_DEVICE inline int8_t balanced_residue(double x, double m,
                                                  double inverse) {
  double r = fma(-rint(x * inverse), m, x);
  r = fma(-rint(r * inverse), m, r);
  return static_cast<int8_t>(static_cast<int32_t>(r));
}

// ---- Step 6: rounding ---------------------------------------------------------------

// mantissa * 2^e rounded once, to nearest even, including subnormal results.
// The top bit of mantissa must be set. Bits lost earlier must be represented by
// a 1 in its lowest bit ("sticky bit"): it lies below the rounding position, so
// it only tells an exact tie from a value just above one.
OZGEMM_HOST_DEVICE inline double round_to_double(uint64_t mantissa, int e) {
  if (e + 63 >= -1022) {
    // The conversion rounds correctly to 53 bits. The scaling is then exact,
    // or overflows to infinity as it should.
    return times_pow2(static_cast<double>(mantissa), e);
  }
  // Subnormal result: fewer than 53 bits remain, so round at that position by
  // hand. Converting first would round twice. The result counts units of 2^-1074.
  const int drop = -1074 - e;  // number of low bits to remove, at least 12
  if (drop > 64) return 0.0;   // below half a unit
  const uint64_t kept = drop == 64 ? 0 : mantissa >> drop;
  const uint64_t rest = mantissa << (64 - drop);  // removed bits, left-aligned
  const uint64_t tie = uint64_t{1} << 63;
  const bool up = rest > tie || (rest == tie && (kept & 1));
  // The integer is the bit pattern. A carry into the exponent field gives the
  // smallest normal number, which is right.
  return from_bits(kept + up);
}

// ---- Steps 5 and 6: Chinese Remainder Theorem -----------------------------------------

// Limbs needed for N moduli. The largest number is the sum of r_q * w_q, below
// 256 * N * M. It takes 122 bits for N = 14, 137 for N = 16, 168 for N = 20.
OZGEMM_HOST_DEVICE inline constexpr int limbs_needed(int num_moduli) {
  return num_moduli <= 14 ? 4 : num_moduli <= 18 ? 5 : 6;
}

// Return X * 2^-shift rounded once, where X is the integer in [-H, H] with
// residues r[q]. L is the number of limbs, at least limbs_needed(N).
// inverse_product = 1/M rounded to FP64.
template <int L>
OZGEMM_HOST_DEVICE inline double crt_to_double(const CrtTable& t,
                                               const uint32_t* r, int shift,
                                               double inverse_product) {
  static_assert(L >= 4 && L <= kLimbs, "unsupported number of limbs");

  // S = sum_q r_q * w_q. Each limb is summed in 64 bits without carries: 20
  // products of 8 and 32 bits stay below 2^45.
  uint64_t sum[L] = {};
  for (int q = 0; q < t.num_moduli; ++q) {
    for (int l = 0; l < L; ++l) sum[l] += uint64_t{r[q]} * t.weight[q][l];
  }
  uint32_t x[L];
  uint64_t carry = 0;
  for (int l = 0; l < L; ++l) {
    carry += sum[l];
    x[l] = static_cast<uint32_t>(carry);
    carry >>= 32;
  }

  // X = S - k * M with k = S / M rounded to nearest, so X is centred on 0.
  double approx = 0;
  for (int l = L - 1; l >= 0; --l) approx = approx * 0x1p32 + x[l];
  const double quotient = approx * inverse_product;  // below 256 * 20
  double k = rint(quotient);

  // If S/M is extremely close to a half, its rounding error could select the
  // wrong neighbour. This happens only for |X| next to H. Then decide exactly,
  // by comparing x = S - floor(S/M) * M with H.
  const bool close = fabs(fabs(quotient - k) - 0.5) < 1e-6;
  if (close) k = floor(quotient);

  auto subtract_multiple = [&](uint32_t factor) {
    uint64_t product = 0;
    int64_t borrow = 0;
    for (int l = 0; l < L; ++l) {
      product += uint64_t{factor} * t.product[l];
      borrow += int64_t{x[l]} - int64_t{static_cast<uint32_t>(product)};
      x[l] = static_cast<uint32_t>(borrow);
      borrow >>= 32;  // 0 or -1
      product >>= 32;
    }
  };
  subtract_multiple(static_cast<uint32_t>(k));
  if (close) {
    bool above = false;  // x > H, decided by the highest limb that differs
    for (int l = 0; l < L; ++l) {
      if (x[l] != t.max_abs_result[l]) above = x[l] > t.max_abs_result[l];
    }
    if (above) subtract_multiple(1);
  }

  // Split into sign and magnitude (two's complement).
  const bool negative = x[L - 1] >> 31;
  if (negative) {
    uint64_t c = 1;
    for (int l = 0; l < L; ++l) {
      c += static_cast<uint32_t>(~x[l]);
      x[l] = static_cast<uint32_t>(c);
      c >>= 32;
    }
  }

  // Move the highest nonzero limb to the top. Fixed positions let the compiler
  // keep all limbs in registers; a variable index would need slow memory.
  int e = 32 * (L - 2) - shift;  // exponent of the lowest bit of x[L-2]
  for (int step = 0; step < L - 1; ++step) {
    if (x[L - 1] == 0) {
      for (int l = L - 1; l > 0; --l) x[l] = x[l - 1];
      x[0] = 0;
      e -= 32;
    }
  }
  if (x[L - 1] == 0) return 0.0;

  // Take the leading 64 bits; everything below goes into the sticky bit.
  const uint64_t top = (uint64_t{x[L - 1]} << 32) | x[L - 2];
  uint64_t low = uint64_t{x[L - 3]} << 32;
  bool sticky = false;
  for (int l = 0; l < L - 3; ++l) sticky |= x[l] != 0;
  const int z = count_leading_zeros(top);  // 0 to 31
  uint64_t mantissa = top;
  if (z > 0) {
    mantissa = (top << z) | (low >> (64 - z));
    low <<= z;
  }
  mantissa |= (sticky || low != 0) ? 1 : 0;

  const double value = round_to_double(mantissa, e - z);
  return negative ? -value : value;
}

}  // namespace ozgemm
