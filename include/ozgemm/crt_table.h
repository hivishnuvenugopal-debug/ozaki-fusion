// Constants of Ozaki scheme II for each supported number of moduli.
//
// The values are generated at build time by tools/gen_crt_tables.py from the
// Python reference, so both always use the same moduli. This file defines what
// each value means.
#pragma once

#include <cstdint>
#include <type_traits>

#include "ozgemm/modular.h"

namespace ozgemm {

inline constexpr int kMinModuli = 2;
inline constexpr int kMaxModuli = 20;

// Large integers are stored as 32-bit limbs, least significant first. 32 bits
// is the native integer width of the GPU.
//
// Six limbs (192 bits) hold the largest value that occurs in the CRT sum:
//   sum_q r_q * w_q  <  kMaxModuli * 256 * M  <  2^168   for 20 moduli.
// The generator checks this bound for every table.
inline constexpr int kLimbs = 6;

// Everything needed for one choice of N = num_moduli. The struct contains only
// plain values, so it can be passed to a kernel by value. Kernel arguments are
// placed in constant memory, which is fast to read for all threads. Entries for
// q >= num_moduli are zero.
struct CrtTable {
  int32_t num_moduli;

  // Pairwise coprime moduli, largest first.
  uint32_t modulus[kMaxModuli];

  // Constants for reducing an INT32 product to [0, m); see modular.h.
  uint32_t barrett_mu[kMaxModuli];      // floor(2^32 / m)
  uint32_t barrett_offset[kMaxModuli];  // smallest multiple of m that is
                                        // >= kMaxAbsProduct

  // M = product of all moduli.
  uint32_t product[kLimbs];

  // H = floor((M - 1) / 2), the largest |X| that can be recovered. A CRT result
  // in [0, M) that is larger than H stands for the negative number X - M.
  uint32_t max_abs_result[kLimbs];

  // w_q, with w_q = 1 (mod m_q) and w_q = 0 (mod every other modulus). The
  // result with residues r_q is  X = (sum_q r_q * w_q) mod M.
  uint32_t weight[kMaxModuli][kLimbs];

  // Upper limit for the squared 2-norm of each scaled row of A and column of B.
  // This is H rounded down to FP64, so using it is always safe.
  double norm2_limit;
};

static_assert(std::is_trivially_copyable<CrtTable>::value,
              "must be passable as a kernel argument");
static_assert(sizeof(CrtTable) <= 1024,
              "keep well below the 4 KB limit for kernel arguments");

}  // namespace ozgemm

#include "ozgemm/generated/crt_tables.inc"

namespace ozgemm {

// Table for `num_moduli`, or nullptr if that number is not supported.
inline const CrtTable* find_crt_table(int num_moduli) {
  if (num_moduli < kMinModuli || num_moduli > kMaxModuli) return nullptr;
  return &kCrtTables[num_moduli - kMinModuli];
}

}  // namespace ozgemm
