// Modular reduction shared by all backends and by the CPU tests.
#pragma once

#include <cstdint>

// Lets one definition serve both CPU and GPU code. Plain C++ compilers do not
// know the CUDA keywords.
#ifdef __CUDACC__
#define OZGEMM_HOST_DEVICE __host__ __device__
#else
#define OZGEMM_HOST_DEVICE
#endif

namespace ozgemm {

// Largest inner dimension k for which INT32 sums cannot overflow. A product of
// two INT8 residues is at most 128^2 = 2^14 in magnitude.
inline constexpr int32_t kMaxInnerDim = ((int64_t{1} << 31) - 1) >> 14;

// Largest magnitude of one entry of the INT32 product: 2^31 - 2^14.
inline constexpr uint32_t kMaxAbsProduct = uint32_t(kMaxInnerDim) << 14;

// Reduce an INT32 product entry to [0, m) without a division (Barrett).
//
// Requires |c| <= kMaxAbsProduct, mu = floor(2^32 / m), and offset = the
// smallest multiple of m that is >= kMaxAbsProduct.
//
// Why it is exact:
//  1. x = c + offset is not negative, has the same residue as c, and is below
//     2 * (2^31 - 2^14) + 256 < 2^32, so it fits UINT32.
//  2. mu differs from 2^32 / m by less than 1, so x * mu / 2^32 is below x / m
//     by less than x / 2^32 < 1. After rounding down, q is therefore either
//     floor(x / m) or one less.
//  3. So r = x - q * m is in [0, 2m), and one conditional subtraction is enough.
OZGEMM_HOST_DEVICE inline uint32_t reduce_product(int32_t c, uint32_t m,
                                                  uint32_t mu,
                                                  uint32_t offset) {
  // Unsigned addition wraps modulo 2^32, which gives the right x for negative c.
  const uint32_t x = static_cast<uint32_t>(c) + offset;
  // High half of a 32 x 32 bit product; one instruction on the GPU.
  const uint32_t q = static_cast<uint32_t>((uint64_t{x} * mu) >> 32);
  const uint32_t r = x - q * m;
  return r >= m ? r - m : r;
}

}  // namespace ozgemm
