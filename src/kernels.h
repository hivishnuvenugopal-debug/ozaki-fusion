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

// Elements of temporary memory (8 bytes each) that the scaling kernels need.
size_t scaling_workspace(int count, int k);

// Largest exponent of each vector. Sets *flag to 1 if there is a NaN or Inf.
void launch_exponents(const Vectors& x, uint64_t* partial, int32_t* exponent,
                      int32_t* flag);

// Shift of each vector from its norm: the largest that is safe for the CRT range.
void launch_shifts(const Vectors& x, const int32_t* exponent, double norm2_limit,
                   double* partial, int32_t* shift);

// INT8 residues for all moduli. Entry l of vector v goes to out[v * ld + l].
void launch_residues(const Vectors& x, const int32_t* shift, const CrtTable& table,
                     int8_t* out, int ld, size_t stride);

// INT32 products to UINT8 residues in [0, m). `count` must be a multiple of 4.
void launch_reduce(const int32_t* p, uint8_t* r, size_t count, uint32_t m,
                   uint32_t mu, uint32_t offset);

// Reconstruct the product and store alpha * AB + beta * C.
void launch_crt(const uint8_t* r, int ld, size_t stride, int m, int n,
                const int32_t* shift_a, const int32_t* shift_b,
                const CrtTable& table, double alpha, double beta, double* c,
                int ldc);

}  // namespace ozgemm
