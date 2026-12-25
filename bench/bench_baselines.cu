// A100 baselines that the rest of the study is compared with:
//
//   dgemm        native FP64 GEMM from cuBLAS
//   int8-NN      cuBLAS INT8 GEMM with INT32 sums, A stored column-major
//   int8-TN      the same product, but A stored so that k is contiguous
//   mem-*        GPU memory bandwidth for reading, writing and copying
//
// INT8 rates count 2*m*n*k operations, the convention behind the 624 TOPS in
// the A100 data sheet.
//
// Usage: bench_baselines [--sizes 1024,2048] [--k-values 256,512]
//                        [--k-sweep-mn 8192] [harness options]
//   --sizes       square matrices, m = n = k
//   --k-values    inner dimensions for the sweep at fixed m = n

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "harness.h"
#include "ozgemm/check.h"
#include "ozgemm/modular.h"

namespace {

// ---- Buffers and input data ----------------------------------------------------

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

// Number of 256-thread blocks that covers `count` items, limited so that large
// arrays are handled by a loop inside each thread.
constexpr int kThreads = 256;
int blocks_for(size_t count) {
  const size_t blocks = (count + kThreads - 1) / kThreads;
  return static_cast<int>(blocks < 65536 ? blocks : 65536);
}

// Mixes the bits of the index, so neighbouring entries are unrelated
// (SplitMix64). Random data matters because power use, and with it the clock
// speed, depends on how many bits change; zeros would give flattering results.
__device__ uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

__device__ void random_value(uint64_t bits, double& out) {
  // 53 random bits, scaled to [-0.5, 0.5).
  out = static_cast<double>(bits >> 11) * 0x1p-53 - 0.5;
}
__device__ void random_value(uint64_t bits, int8_t& out) {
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

// ---- Matrix products -------------------------------------------------------------

void bench_dgemm(ozbench::Harness& bench, cublasHandle_t handle, int m, int n,
                 int k) {
  Buffer<double> a(size_t(m) * k), b(size_t(k) * n), c(size_t(m) * n);
  fill_random(a, 1);
  fill_random(b, 2);
  const double one = 1.0, zero = 0.0;
  bench.measure({"dgemm", m, n, k, 0, 2.0 * m * n * k, "TFLOPS"}, [&] {
    OZGEMM_CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                                    &one, a.get(), m, b.get(), k, &zero, c.get(),
                                    m));
  });
}

void bench_int8(ozbench::Harness& bench, cublasHandle_t handle, int m, int n,
                int k) {
  if (k > ozgemm::kMaxInnerDim) {
    std::fprintf(stderr, "k = %d could overflow INT32 sums\n", k);
    std::exit(1);
  }
  // Both layouts use the same number of bytes, so one buffer serves both.
  Buffer<int8_t> a(size_t(m) * k), b(size_t(k) * n);
  Buffer<int32_t> c(size_t(m) * n);
  fill_random(a, 3);
  fill_random(b, 4);
  const int32_t one = 1, zero = 0;
  auto call = [&](cublasOperation_t op_a, int lda) {
    OZGEMM_CHECK_CUBLAS(cublasGemmEx(
        handle, op_a, CUBLAS_OP_N, m, n, k, &one, a.get(), CUDA_R_8I, lda,
        b.get(), CUDA_R_8I, k, &zero, c.get(), CUDA_R_32I, m,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
  };
  const double ops = 2.0 * m * n * k;
  bench.compare({
      {{"int8-NN", m, n, k, 1, ops, "TOPS"}, [&] { call(CUBLAS_OP_N, m); }},
      {{"int8-TN", m, n, k, 1, ops, "TOPS"}, [&] { call(CUBLAS_OP_T, k); }},
  });
}

// ---- Memory bandwidth --------------------------------------------------------------

enum class Access { kRead, kWrite, kCopy };

// Moves 16 bytes per thread and step, the widest access the GPU offers.
// Consecutive threads touch consecutive addresses, so every block of 256
// threads covers whole cache lines.
template <Access kAccess>
__global__ void memory_kernel(const uint4* src, uint4* dst, size_t count) {
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  uint32_t sum = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    if constexpr (kAccess == Access::kRead) {
      const uint4 v = src[i];
      sum += v.x ^ v.y ^ v.z ^ v.w;
    } else if constexpr (kAccess == Access::kWrite) {
      dst[i] = make_uint4(1, 2, 3, 4);
    } else {
      dst[i] = src[i];
    }
  }
  // Without a use of `sum` the compiler would remove the reads. The source is
  // zero, so this store never happens.
  if (kAccess == Access::kRead && sum != 0) dst[threadIdx.x].x = sum;
}

void bench_memory(ozbench::Harness& bench) {
  // 4 GiB per buffer, about 100 times the L2 cache, so the cache cannot help.
  constexpr size_t kBytes = size_t{4} << 30;
  constexpr size_t kCount = kBytes / sizeof(uint4);
  Buffer<uint4> src(kCount), dst(kCount);
  OZGEMM_CHECK_CUDA(cudaMemset(src.get(), 0, kBytes));
  OZGEMM_CHECK_CUDA(cudaMemset(dst.get(), 0, kBytes));
  const int blocks = blocks_for(kCount);
  // The matrix size columns do not apply here and stay 0.
  auto info = [](const char* name, double bytes) {
    return ozbench::Case{name, 0, 0, 0, 0, bytes, "TB/s"};
  };
  bench.compare({
      {info("mem-read", kBytes),
       [&] {
         memory_kernel<Access::kRead>
             <<<blocks, kThreads>>>(src.get(), dst.get(), kCount);
       }},
      {info("mem-write", kBytes),
       [&] {
         memory_kernel<Access::kWrite>
             <<<blocks, kThreads>>>(src.get(), dst.get(), kCount);
       }},
      // A copy reads and writes every byte, so it counts twice.
      {info("mem-copy", 2.0 * kBytes),
       [&] {
         memory_kernel<Access::kCopy>
             <<<blocks, kThreads>>>(src.get(), dst.get(), kCount);
       }},
  });
}

}  // namespace

int main(int argc, char** argv) try {
  std::vector<int> sizes = {1024, 2048, 4096, 8192, 12288, 16384};
  std::vector<int> k_values = {256, 512, 1024, 2048, 4096, 16384};
  int sweep_mn = 8192;  // k = 8192 is already covered by the square sizes

  const ozbench::Options options = ozbench::parse_options(argc, argv);
  for (size_t i = 0; i < options.rest.size(); i += 2) {
    const std::string& name = options.rest[i];
    if (i + 1 >= options.rest.size()) {
      throw std::invalid_argument("unknown option or missing value: " + name);
    }
    const std::string& value = options.rest[i + 1];
    if (name == "--sizes") {
      sizes = ozbench::parse_int_list(name, value);
    } else if (name == "--k-values") {
      k_values = ozbench::parse_int_list(name, value);
    } else if (name == "--k-sweep-mn") {
      sweep_mn = ozbench::parse_positive_int(name, value);
    } else {
      throw std::invalid_argument("unknown option: " + name);
    }
  }

  // cuBLAS can replace FP64 GEMM by its own emulation if this is set. The
  // baseline must be the native version.
  if (std::getenv("CUBLAS_EMULATE_DOUBLE_PRECISION")) {
    throw std::invalid_argument("unset CUBLAS_EMULATE_DOUBLE_PRECISION first");
  }

  ozbench::Harness bench("baselines", options);
  cublasHandle_t handle;
  OZGEMM_CHECK_CUBLAS(cublasCreate(&handle));

  bench_memory(bench);
  for (int n : sizes) {
    bench_dgemm(bench, handle, n, n, n);
    bench_int8(bench, handle, n, n, n);
  }
  for (int k : k_values) {
    bench_dgemm(bench, handle, sweep_mn, sweep_mn, k);
    bench_int8(bench, handle, sweep_mn, sweep_mn, k);
  }

  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
