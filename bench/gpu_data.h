// GPU buffers and random input data for the benchmarks. For .cu files only.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "ozgemm/check.h"

namespace ozbench {

// GPU memory that is released at the end of the scope.
template <typename T>
class Buffer {
 public:
  explicit Buffer(size_t count) : count_(count) {
    OZGEMM_CHECK_CUDA(cudaMalloc(&data_, count * sizeof(T)));
  }
  ~Buffer() { cudaFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* get() const { return data_; }
  size_t size() const { return count_; }

 private:
  T* data_ = nullptr;
  size_t count_;
};

// A cuBLAS handle with its own workspace of a given size in GPU memory, instead of
// the small default one. cuBLAS may choose a slower algorithm when the workspace is
// too small, and it does not report this.
class HandleWithWorkspace {
 public:
  explicit HandleWithWorkspace(size_t mebibytes) : memory_(mebibytes << 20) {
    OZGEMM_CHECK_CUBLAS(cublasCreate(&handle_));
    OZGEMM_CHECK_CUBLAS(cublasSetWorkspace(handle_, memory_.get(), memory_.size()));
  }
  // The handle goes first: it must not outlive the memory it uses.
  ~HandleWithWorkspace() { cublasDestroy(handle_); }
  HandleWithWorkspace(const HandleWithWorkspace&) = delete;
  HandleWithWorkspace& operator=(const HandleWithWorkspace&) = delete;
  cublasHandle_t get() const { return handle_; }

 private:
  Buffer<char> memory_;
  cublasHandle_t handle_ = nullptr;
};

// Number of 256-thread blocks that covers `count` items, limited so that large
// arrays are handled by a loop inside each thread.
inline constexpr int kThreads = 256;
inline int blocks_for(size_t count) {
  const size_t blocks = (count + kThreads - 1) / kThreads;
  return static_cast<int>(blocks < 65536 ? blocks : 65536);
}

// Mixes the bits of the index, so neighbouring entries are unrelated
// (SplitMix64). Random data matters because power use, and with it the clock
// speed, depends on how many bits change; zeros would give flattering results.
__device__ inline uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

__device__ inline void random_value(uint64_t bits, double& out) {
  // 53 random bits, scaled to [-0.5, 0.5).
  out = static_cast<double>(bits >> 11) * 0x1p-53 - 0.5;
}
__device__ inline void random_value(uint64_t bits, int8_t& out) {
  // Full INT8 range, like the residues modulo 256.
  out = static_cast<int8_t>(bits >> 56);
}

template <typename T>
__global__ void fill_kernel(T* data, size_t count, uint64_t seed) {
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    random_value(mix(seed + i), data[i]);
  }
}

template <typename T>
void fill_random(const Buffer<T>& b, uint64_t seed) {
  fill_kernel<<<blocks_for(b.size()), kThreads>>>(b.get(), b.size(), seed << 40);
  OZGEMM_CHECK_CUDA(cudaDeviceSynchronize());
}

}  // namespace ozbench
