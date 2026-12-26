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
// is the native integer width of the GPU. Six limbs (192 bits) hold every value
// that occurs. The generator checks this for every table.
inline constexpr int kLimbs = 6;

// The reconstruction first combines groups of 2 to 4 neighbouring moduli whose
// product still fits 32 bits, and then combines the groups. Group g of N moduli
// holds the moduli group_begin(N, g) to group_begin(N, g + 1) - 1.
inline constexpr int kMaxGroups = 5;
OZGEMM_HOST_DEVICE inline constexpr int num_groups(int num_moduli) {
  return (num_moduli + 3) / 4;
}
OZGEMM_HOST_DEVICE inline constexpr int group_begin(int num_moduli, int g) {
  return g * num_moduli / num_groups(num_moduli);
}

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

  // Grouped CRT. Let M_g be the product of the moduli in group g. With
  //   c_g = (sum_{q in g} r_q * unit[q]) mod M_g
  // the result with residues r_q is  X = (sum_g c_g * M / M_g) mod M.
  //
  // unit[q] = inverse of M / m_q modulo m_q, times M_g / m_q, reduced modulo M_g.
  uint32_t unit[kMaxModuli];
  uint32_t group_product[kMaxGroups];  // M_g
  // Constants of the reduction modulo M_g; see reduce_group in numerics.h. With
  // b = floor(log2(M_g)):
  uint32_t group_mu[kMaxGroups];       // floor(2^(32 + b) / M_g)
  uint32_t group_shift[kMaxGroups];    // b - 10
  uint32_t group_cofactor[kMaxGroups][kLimbs];  // M / M_g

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
