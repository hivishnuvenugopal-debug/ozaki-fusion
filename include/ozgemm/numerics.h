// Per-element arithmetic of the emulation, usable on CPU and GPU.
//
// These functions decide whether a result is right to the last bit, so they are
// kept apart from the kernels, which only move data. The CPU versions are tested
// against the exact Python reference for extreme values.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "ozgemm/crt_table.h"
#include "ozgemm/modular.h"

// Ask the GPU compiler to unroll the next loop. CPU compilers do not know this and
// would warn.
#ifdef __CUDA_ARCH__
#define OZGEMM_UNROLL _Pragma("unroll")
#else
#define OZGEMM_UNROLL
#endif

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

// Largest s with 4^s * norm2 * 4^exponent <= limit, where norm2 * 4^exponent is
// an upper bound of a squared row norm. `ratio` must be limit / norm2 rounded
// down, so the result is never too large.
OZGEMM_HOST_DEVICE inline int shift_from_ratio(double ratio, int exponent) {
  // 4^u <= ratio  <=>  2u <= floor(log2(ratio)).
  return (exponent_of(to_bits(ratio)) >> 1) - exponent;
}

// ---- Step 2: residues ---------------------------------------------------------------

// A scaled entry, truncated to an integer X and cut into pieces of 22 bits:
//   |X| = piece[0] + piece[1] * 2^22 + piece[2] * 2^44 + piece[3] * 2^66
// 32-bit integer arithmetic then gives the residue for any modulus. It is much
// faster than FP64, because the GPU rounds FP64 values to integers at a low rate.
struct EntryPieces {
  uint32_t piece[4];
  bool negative;
};
inline constexpr int kPieceBits = 22;

// Pieces needed for N moduli. By the choice of the shift, |X| <= sqrt(M / 2),
// which is below 2^65.98 for 17 moduli and below 2^77.2 for 20.
OZGEMM_HOST_DEVICE inline constexpr int pieces_needed(int num_moduli) {
  return num_moduli <= 17 ? 3 : 4;
}

// floor(x) as an integer, for 0 <= x < 2^52.
OZGEMM_HOST_DEVICE inline uint64_t floor_to_integer(double x) {
#ifdef __CUDA_ARCH__
  // The last bit of a double in [2^52, 2^53) counts ones. Adding 2^52 with
  // rounding toward zero therefore removes the fraction, and the integer is left
  // in the low bits. This is one addition instead of two slow conversions.
  return to_bits(__dadd_rz(x, 0x1p52)) & 0xFFFFFFFFFFFFFull;
#else
  return static_cast<uint64_t>(x);
#endif
}

// Truncate y toward zero and cut it into pieces, for |y| < 2^88.
OZGEMM_HOST_DEVICE inline EntryPieces split_entry(double y) {
  const double magnitude = fabs(y);
  const uint64_t high = floor_to_integer(magnitude * 0x1p-44);
  // `high` back in FP64: put the integer into the low bits of 2^52 and subtract
  // 2^52. Exact, like the fma: the difference is what is left of the magnitude.
  const double high_part = from_bits(high | 0x4330000000000000ull) - 0x1p52;
  const uint64_t low = floor_to_integer(fma(-high_part, 0x1p44, magnitude));
  const uint32_t mask = (1u << kPieceBits) - 1;
  return {{static_cast<uint32_t>(low) & mask, static_cast<uint32_t>(low >> 22),
           static_cast<uint32_t>(high) & mask, static_cast<uint32_t>(high >> 22)},
          y < 0};
}

// Constants of one modulus m for balanced_residue.
struct ResidueModulus {
  uint32_t m;
  uint32_t mu;        // floor(2^32 / m)
  uint32_t half;      // floor(m / 2)
  uint32_t power[3];  // 2^22, 2^44 and 2^66 modulo m
};
inline ResidueModulus residue_modulus(uint32_t m, uint32_t mu) {
  const uint32_t p1 = (1u << kPieceBits) % m;
  const uint32_t p2 = p1 * p1 % m;
  return {m, mu, m / 2, {p1, p2, p2 * p1 % m}};
}

// X mod m as a balanced INT8. kPieces = 3 leaves out piece[3], which must be 0.
//
// Why it is exact:
//  1. The sum is below 2^22 + 3 * 2^22 * 255 + 128 < 2^32 and has the residue of
//     |X| + half. Barrett reduction (see modular.h) gives r in [0, 2m).
//  2. The minimum subtracts m if r >= m: otherwise r - m wraps around to a huge
//     number and r is the smaller one.
//  3. Subtracting `half` gives the residue closest to 0. For odd m it is symmetric,
//     so the sign of X can be applied afterwards. For m = 256 the range is
//     [-128, 127], and -(-128) = 128 becomes -128 again in 8 bits, which is the
//     value the reference uses.
template <int kPieces>
OZGEMM_HOST_DEVICE inline uint8_t balanced_residue(const EntryPieces& x,
                                                   const ResidueModulus& c) {
  static_assert(kPieces == 3 || kPieces == 4, "unsupported number of pieces");
  uint32_t sum = x.piece[0] + c.half;
  for (int i = 1; i < kPieces; ++i) sum += x.piece[i] * c.power[i - 1];
  const uint32_t q = static_cast<uint32_t>((uint64_t{sum} * c.mu) >> 32);
  uint32_t r = sum - q * c.m;
  const uint32_t reduced = r - c.m;
  r = reduced < r ? reduced : r;
  const uint32_t balanced = r - c.half;
  return static_cast<uint8_t>(x.negative ? 0u - balanced : balanced);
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

// Limbs needed for N moduli. The largest number is the sum over the groups, just
// above num_groups(N) * M. It takes 128 bits for N = 16 and 158 for N = 20; the
// table generator checks these limits.
OZGEMM_HOST_DEVICE inline constexpr int limbs_needed(int num_moduli) {
  return num_moduli <= 16 ? 4 : 5;
}

// A value below M_g + 3072 with the same residue as `sum` modulo M_g, for
// sum < 2^42 and M_g >= 2^15. See CrtTable for mu and shift.
//
// Why: the estimated quotient is never too large. It loses less than 2^10 / M_g
// because the low 10 bits of the sum are dropped, less than 2^10 / 2^b because mu
// is rounded down, and is then rounded down itself. The remainder is therefore
// below M_g + 2^10 + 2^10 * M_g / 2^b, and M_g < 2 * 2^b.
OZGEMM_HOST_DEVICE inline uint32_t reduce_group(uint64_t sum, uint32_t product,
                                                uint32_t mu, uint32_t shift) {
  const uint32_t leading = static_cast<uint32_t>(sum >> 10);
  const uint32_t q = static_cast<uint32_t>((uint64_t{leading} * mu) >> 32) >> shift;
  // The result fits 32 bits, so the upper half of the sum is not needed.
  return static_cast<uint32_t>(sum) - q * product;
}

// Return X * 2^-shift rounded once, where X is the integer in [-H, H] with
// residues r[q]. inverse_product = 1/M rounded to FP64.
//
// The number of moduli is a template parameter: the compiler can then unroll all
// loops and place the constants directly into the instructions.
template <int kNumModuli>
OZGEMM_HOST_DEVICE inline double crt_to_double(const CrtTable& t,
                                               const uint32_t* r, int shift,
                                               double inverse_product) {
  constexpr int L = limbs_needed(kNumModuli);
  constexpr int kGroups = num_groups(kNumModuli);

  // S = sum_g c_g * M / M_g. For 16 moduli this takes 16 + 4 * 3 wide products,
  // and the reduction 2 per group. One large weight per modulus would take 16 * 5.
  uint32_t x[L] = {};
OZGEMM_UNROLL
  for (int g = 0; g < kGroups; ++g) {
    uint64_t sum = 0;  // at most 4 * 255 * 2^32 < 2^42
OZGEMM_UNROLL
    for (int q = group_begin(kNumModuli, g); q < group_begin(kNumModuli, g + 1); ++q) {
      sum += uint64_t{r[q]} * t.unit[q];
    }
    const uint64_t c =
        reduce_group(sum, t.group_product[g], t.group_mu[g], t.group_shift[g]);
    // x += c * M / M_g. The cofactor has at most L - 1 limbs. Each step stays
    // below 2^64: (2^32 - 1)^2 + 2 * (2^32 - 1) = 2^64 - 1.
    uint64_t carry = 0;
OZGEMM_UNROLL
    for (int l = 0; l < L - 1; ++l) {
      carry += c * t.group_cofactor[g][l] + x[l];
      x[l] = static_cast<uint32_t>(carry);
      carry >>= 32;
    }
    x[L - 1] += static_cast<uint32_t>(carry);
  }

  // X = S - k * M with k = S / M rounded to nearest, so X is centred on 0. The two
  // highest limbs are enough for the quotient: with 12 or more moduli, M is above
  // 2^94, so for L = 4 the rest is below 2^64 / M < 1e-9. The same holds for L = 5.
  double approx = 0;
  if (kNumModuli >= 12) {
    const uint64_t leading = (uint64_t{x[L - 1]} << 32) | x[L - 2];
    approx = static_cast<double>(leading) * (L == 4 ? 0x1p64 : 0x1p96);
  } else {
    for (int l = L - 1; l >= 0; --l) approx = approx * 0x1p32 + x[l];
  }
  const double quotient = approx * inverse_product;  // below 6
  double k = rint(quotient);

  // If S/M is extremely close to a half, its rounding error could select the
  // wrong neighbour. This happens only for |X| next to H. Then decide exactly,
  // by comparing x = S - floor(S/M) * M with H.
  const bool close = fabs(fabs(quotient - k) - 0.5) < 1e-6;
  if (close) k = floor(quotient);

  auto subtract_multiple = [&](uint32_t factor) {
    uint64_t product = 0;
    int64_t borrow = 0;
OZGEMM_UNROLL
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

// Call f(std::integral_constant<int, N>) for N = num_moduli, which selects the
// template instance that belongs to a number known only at run time.
template <int N = kMinModuli, typename F>
void with_num_moduli(int num_moduli, F&& f) {
  if (num_moduli == N) {
    f(std::integral_constant<int, N>{});
  } else if constexpr (N < kMaxModuli) {
    with_num_moduli<N + 1>(num_moduli, f);
  }
}

}  // namespace ozgemm
