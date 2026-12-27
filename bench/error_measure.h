// Errors of a computed product C = A * B in all entries, against a reference in twice
// the working precision. For .cu files only.
//
// Three measures, each the largest value over all entries. With e the error of an
// entry of C, a its row of A and b its column of B:
//   relative        |e| / |exact entry|   The measure used in the papers. It is large
//                                         for every method where the sum cancels.
//   componentwise   |e| / (|a| . |b|)     |a| . |b| is the sum of the absolute values
//                                         of the products. For native DGEMM at most
//                                         about k * 1.1e-16, whatever the input.
//   normwise        |e| / (‖a‖ ‖b‖)       What the Ozaki scheme limits: it scales
//                                         each row and column by its norm. ‖a‖ ‖b‖ is
//                                         never smaller than |a| . |b|.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <vector>

#include "bench_util.h"
#include "gpu_data.h"
#include "ozgemm/check.h"

namespace ozbench {

// Largest error over all entries in each of the three measures.
struct Errors {
  double relative = 0, componentwise = 0, normwise = 0;
};

// The exact entry is high + low. `absolute` is |a| . |b| and `norms` is ‖a‖ ‖b‖.
struct ExactEntry {
  double high, low, absolute, norms;
};

// Compensated dot product (Ogita, Rump, Oishi: Dot2). The rounding error of every
// product and sum is computed exactly and added up separately. Its own error is about
// (k * 1.1e-16)^2 in the componentwise measure, which is negligible here.
//
// One thread computes one entry. The threads of a block share a column of B and take
// neighbouring rows of A, so their loads are combined.
__global__ inline void exact_product_kernel(const double* a, const double* b, int m,
                                            int n, int k, ExactEntry* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
  if (i >= m) return;
  double high = 0, low = 0, absolute = 0, norm2_a = 0, norm2_b = 0;
  for (int p = 0; p < k; ++p) {
    const double x = a[i + size_t(p) * m], y = b[p + size_t(j) * k];
    // The intrinsics stop the compiler from merging a product and a sum into one
    // instruction with a single rounding. That would make the error terms wrong.
    const double product = __dmul_rn(x, y);
    const double product_error = __fma_rn(x, y, -product);
    const double sum = __dadd_rn(high, product);
    const double t = __dsub_rn(sum, high);
    const double sum_error =
        __dadd_rn(__dsub_rn(high, __dsub_rn(sum, t)), __dsub_rn(product, t));
    high = sum;
    low += __dadd_rn(product_error, sum_error);
    absolute += fabs(product);
    norm2_a += x * x;
    norm2_b += y * y;
  }
  out[i + size_t(j) * m] = {high, low, absolute, sqrt(norm2_a) * sqrt(norm2_b)};
}

// The matrices are column-major without padding: A is m x k, B is k x n, C is m x n.
class ErrorMeasure {
 public:
  ErrorMeasure(const double* a, const double* b, int m, int n, int k)
      : exact_(size_t(m) * n) {
    Buffer<ExactEntry> exact(exact_.size());
    exact_product_kernel<<<dim3((m + kThreads - 1) / kThreads, n), kThreads>>>(
        a, b, m, n, k, exact.get());
    OZGEMM_CHECK_CUDA(cudaMemcpy(exact_.data(), exact.get(),
                                 exact.size() * sizeof(ExactEntry),
                                 cudaMemcpyDeviceToHost));
  }

  Errors errors(const double* c) const {
    std::vector<double> computed(exact_.size());
    OZGEMM_CHECK_CUDA(cudaMemcpy(computed.data(), c, computed.size() * sizeof(double),
                                 cudaMemcpyDeviceToHost));
    Errors worst;
    for (size_t i = 0; i < computed.size(); ++i) {
      const ExactEntry& x = exact_[i];
      const double e = std::fabs((computed[i] - x.high) - x.low);
      if (e == 0) continue;  // also avoids 0 / 0
      keep_largest(worst.relative, e / std::fabs(x.high + x.low));
      keep_largest(worst.componentwise, e / x.absolute);
      keep_largest(worst.normwise, e / x.norms);
    }
    return worst;
  }

 private:
  std::vector<ExactEntry> exact_;
};

}  // namespace ozbench
