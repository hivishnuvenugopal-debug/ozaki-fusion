// GPU kernels around the INT8 products. Each launch function returns at once and
// reports errors through cudaGetLastError. For .cu files only.
#pragma once

#include <cstdint>

#include "ozgemm/crt_table.h"

namespace ozgemm {

// A set of `count` vectors of length k inside an FP64 matrix: the rows of A or
// the columns of B. Entry l of vector v is data[v * vector_step + l * entry_step].
struct Vectors {
  const double* data;
  int count;
  int k;
  int64_t vector_step;
  int64_t entry_step;
};
inline Vectors rows_of(const double* a, int m, int k, int lda) {
  return {a, m, k, 1, lda};
}
inline Vectors columns_of(const double* b, int n, int k, int ldb) {
  return {b, n, k, ldb, 1};
}

// Bytes of temporary memory that the scaling kernels need.
size_t scaling_workspace(int count, int k);

// What the scaling found in the input. Set to 1 by the kernels, never to 0.
struct ScalingFlags {
  int32_t not_finite;  // there is a NaN or Inf
  int32_t extreme;     // the shifts are not valid; use the two functions below
};

// Shift of each vector from its norm: the largest that is safe for the CRT range.
void launch_norms(const Vectors& x, double norm2_limit, void* partial, int32_t* shift,
                  ScalingFlags* flags);

// The same in two steps, which work for all finite numbers but take twice as long.
// First the largest exponent of each vector, then the shift.
void launch_exponents(const Vectors& x, void* partial, int32_t* exponent);
void launch_shifts(const Vectors& x, const int32_t* exponent, double norm2_limit,
                   void* partial, int32_t* shift);

// INT8 residues for all moduli. Entry l of vector v goes to out[v * ld + l].
void launch_residues(const Vectors& x, const int32_t* shift, const CrtTable& table,
                     int8_t* out, int ld, size_t stride);

// INT32 products to UINT8 residues in [0, m). `count` must be a multiple of 4.
void launch_reduce(const int32_t* p, uint8_t* r, size_t count, uint32_t m,
                   uint32_t mu, uint32_t offset);

// INT8 product for one modulus with a CUTLASS kernel. The rows of A and columns of
// B are contiguous with leading dimension ld_in, the output is column-major with
// leading dimension ld_out. m, k and both leading dimensions must be multiples of
// 16. Return false if the kernel could not be started.
//
// Unfused: INT32 sums, to be followed by launch_reduce.
bool launch_unfused_product(int m, int n, int k, const int8_t* a, const int8_t* b,
                            int ld_in, int32_t* p, int ld_out);
// Fused: residues in [0, m_q) for modulus number q of the table.
bool launch_fused_product(int m, int n, int k, const int8_t* a, const int8_t* b,
                          int ld_in, uint8_t* r, int ld_out, const CrtTable& table,
                          int q);

// The products for all moduli of a table. Those of different moduli are `stride`
// elements apart. The requirements are the same as for a single product.
struct ProductBatch {
  int m, n, k;
  const int8_t* a;
  size_t a_stride;
  const int8_t* b;
  size_t b_stride;
  int ld_in;
  size_t out_stride;
  int ld_out;
};

// The kernels above, but with a single launch for all moduli.
bool launch_unfused_products(const ProductBatch& p, int32_t* out, const CrtTable& table);
bool launch_fused_products(const ProductBatch& p, uint8_t* out, const CrtTable& table);
void launch_reduce_all(const int32_t* p, uint8_t* r, size_t stride,
                       const CrtTable& table);

// Reconstruct the product and store alpha * AB + beta * C.
void launch_crt(const uint8_t* r, int ld, size_t stride, int m, int n,
                const int32_t* shift_a, const int32_t* shift_b,
                const CrtTable& table, double alpha, double beta, double* c,
                int ldc);

}  // namespace ozgemm
