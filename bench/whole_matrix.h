// Compare two results on the GPU entry by entry, for matrices too large to copy.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "gpu_data.h"
#include "ozgemm/check.h"

namespace ozbench {

// What the kernel collects. The doubles are stored as their bits: for numbers >= 0 the
// order is the same, and NaN counts as larger than every number, so it is never lost.
struct DifferenceBits {
  unsigned long long different, largest_difference, largest_entry;
};

// Threads step through the data, so the number of blocks does not depend on its size.
inline __global__ void difference_kernel(const double* x, const double* y, size_t count,
                                         DifferenceBits* out) {
  unsigned long long different = 0, difference = 0, entry = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x) {
    const auto bits = [](double v) {
      return static_cast<unsigned long long>(__double_as_longlong(fabs(v)));
    };
    different += __double_as_longlong(x[i]) != __double_as_longlong(y[i]);
    difference = max(difference, bits(x[i] - y[i]));
    entry = max(entry, bits(y[i]));
  }
  atomicAdd(&out->different, different);
  atomicMax(&out->largest_difference, difference);
  atomicMax(&out->largest_entry, entry);
}

struct Difference {
  size_t different;  // entries that are not equal bit for bit
  double largest;    // largest |x - y| relative to the largest |y|; NaN if there is one
};

inline Difference compare_all(const double* x, const double* y, size_t count) {
  const Buffer<DifferenceBits> result(1);
  OZGEMM_CHECK_CUDA(cudaMemset(result.get(), 0, sizeof(DifferenceBits)));
  difference_kernel<<<4096, 256>>>(x, y, count, result.get());
  DifferenceBits bits;
  OZGEMM_CHECK_CUDA(
      cudaMemcpy(&bits, result.get(), sizeof(bits), cudaMemcpyDeviceToHost));
  double difference, entry;
  std::memcpy(&difference, &bits.largest_difference, sizeof(double));
  std::memcpy(&entry, &bits.largest_entry, sizeof(double));
  return {bits.different, difference == 0 ? 0 : difference / entry};
}

}  // namespace ozbench
