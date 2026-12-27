// GPU kernels around the INT8 products. Each launch function returns at once and
// reports errors through cudaGetLastError. For .cu files only.
#pragma once

#include <cuda_runtime.h>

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
// The rows of a column-major A (m x k), and the columns of a column-major B (k x n).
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

// What the truncation costs. `size` is a sum of scaled magnitudes, `lost` the part of it
// that is cut off or meets a part that is cut off in the other matrix.
struct Loss {
  double size, lost;
};
// Bound of the average error of the worst row or column of C, relative to |A| |B|; see
// scaling_loss in reference/ozaki2.py. The result goes to *worst, in GPU memory.
// `partial` needs loss_workspace bytes, and `sums` room for 2 * k values.
size_t loss_workspace(int m, int n, int k);
void launch_loss(const double* a, int lda, const double* b, int ldb, int m, int n, int k,
                 const int32_t* shift_a, const int32_t* shift_b, void* partial, Loss* sums,
                 double* worst);

// INT8 residues for all moduli. Entry l of vector v goes to out[v * ld + l].
void launch_residues(const Vectors& x, const int32_t* shift, const CrtTable& table,
                     int8_t* out, int ld, size_t stride);

// INT8 products of equal shape that one launch computes, one per modulus. Those of
// different moduli are `stride` elements apart.
//
// The rows of A and columns of B are contiguous with leading dimension ld_in, the output
// is column-major with leading dimension ld_out. m, k, the leading dimensions and the
// strides must be multiples of 16.
struct ProductBatch {
  int count;
  int m, n, k;
  const int8_t* a;
  int64_t a_stride;
  const int8_t* b;
  int64_t b_stride;
  int ld_in;
  int64_t out_stride;
  int ld_out;
};

// Compute the products with a CUTLASS kernel. `variant` is an index into
// kKernelVariants. Return false if the kernel could not be started.
//
// Unfused: INT32 sums, to be followed by launch_reduce.
bool launch_unfused(int variant, const ProductBatch& p, int32_t* out);
// Fused: residues in [0, m). Product number i belongs to modulus number first + i of
// the table.
bool launch_fused(int variant, const ProductBatch& p, uint8_t* out,
                  const CrtTable& table, int first);
// Registers and other properties of these kernels.
cudaError_t kernel_attributes(int variant, bool fused, cudaFuncAttributes* out);

// INT32 products to UINT8 residues in [0, m), for `count` products as above. All
// `stride` entries of each are reduced; `stride` must be a multiple of 4.
void launch_reduce(const int32_t* p, uint8_t* r, size_t stride, int count,
                   const CrtTable& table, int first);

// Reconstruct the product and store alpha * AB + beta * C.
void launch_crt(const uint8_t* r, int ld, size_t stride, int m, int n,
                const int32_t* shift_a, const int32_t* shift_b,
                const CrtTable& table, double alpha, double beta, double* c,
                int ldc);

}  // namespace ozgemm
