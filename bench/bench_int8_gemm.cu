// CUTLASS INT8 GEMM kernels compared with cuBLAS, before any fusion.
//
// A fused kernel can only pay off if its multiply loop is nearly as fast as the
// one in cuBLAS. This program measures that loop on its own: every variant
// computes the same INT32 product and writes it to memory, exactly like cuBLAS.
//
// The operands have the layout of the DGEMM library:
//   A  m x k, stored by rows, so that k is contiguous ("transposed" for cuBLAS)
//   B  k x n, stored by columns, so that k is contiguous
//   C  m x n, stored by columns
//
// How a CUTLASS kernel works. The output is cut into tiles, and each tile is
// computed by one block of threads. The block walks along k. In each step it
// copies a slice of A and of B from GPU memory to shared memory and multiplies
// it with "mma.sync". The sums stay in registers until the end. A variant is
// defined by:
//   M x N    output tile per block. A large tile reuses each loaded slice more
//            often, so it needs less memory traffic. The limit is the register
//            file, which has to hold all sums.
//   K        depth of a slice.
//   stages   slices in flight: while one is multiplied, the next are loading.
//   swizzle  order in which blocks take tiles. 1 walks along one dimension of C.
//            8 keeps blocks that run together in a strip 8 tiles wide, so they
//            share more rows of A and columns of B in the L2 cache.
//
// CUTLASS computes a column-major C as C^T = B^T * A^T. Tile dimension M
// therefore runs along the n columns of our product, and N along its m rows.
//
// Every variant must first reproduce the cuBLAS result bit for bit.
//
// Usage: bench_int8_gemm [--sizes 1024,2048] [--k-values 256,1024]
//                        [--k-sweep-mn 8192] [harness options]

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "cutlass/epilogue/thread/linear_combination_clamp.h"
#include "cutlass/gemm/device/gemm.h"
#include "gpu_data.h"
#include "harness.h"
#include "ozgemm/check.h"
#include "ozgemm/modular.h"

namespace {

using ozbench::blocks_for;
using ozbench::Buffer;
using ozbench::fill_random;
using ozbench::kThreads;

// One INT8 product. All leading dimensions are tight: A and B have k, C has m.
struct Problem {
  int m, n, k;
  const int8_t* a;
  const int8_t* b;
  int32_t* c;
};

// ---- Kernels -----------------------------------------------------------------

// What happens to each finished sum: C = 1 * sum, without reading the old C.
// The last argument is the type of this calculation. CUTLASS uses float unless
// told otherwise, but float is exact only up to 2^24 and our sums reach 2^31.
using StoreInt32 =
    cutlass::epilogue::thread::LinearCombinationClamp<int32_t, 4, int32_t, int32_t>;

// The per-warp tile is 64 x 64 throughout: 4096 sums over 32 threads are 128
// registers per thread, about as many as fit beside everything else.
template <int kM, int kN, int kK, int kStages, int kSwizzle>
using Int8Gemm = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor,      // A
    int8_t, cutlass::layout::ColumnMajor,   // B
    int32_t, cutlass::layout::ColumnMajor,  // C
    int32_t,                                // sums
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<kM, kN, kK>, cutlass::gemm::GemmShape<64, 64, kK>,
    cutlass::gemm::GemmShape<16, 8, 32>,    // one mma.sync
    StoreInt32,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<kSwizzle>,
    kStages>;

template <typename Gemm>
void run_cutlass(const Problem& p) {
  // Factor 0 for the old C: it is never read, so the output can stand in for it.
  typename Gemm::Arguments args{{p.m, p.n, p.k}, {p.a, p.k}, {p.b, p.k},
                                {p.c, p.m},      {p.c, p.m}, {1, 0}};
  cutlass::Status status = Gemm::can_implement(args);
  Gemm gemm;
  if (status == cutlass::Status::kSuccess) status = gemm(args);
  if (status != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "CUTLASS failed: %s\n", cutlassGetStatusString(status));
    std::exit(1);
  }
}

void run_cublas(cublasHandle_t handle, const Problem& p) {
  const int32_t one = 1, zero = 0;
  OZGEMM_CHECK_CUBLAS(cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, p.m, p.n, p.k, &one, p.a, CUDA_R_8I, p.k,
      p.b, CUDA_R_8I, p.k, &zero, p.c, CUDA_R_32I, p.m, CUBLAS_COMPUTE_32I,
      CUBLAS_GEMM_DEFAULT));
}

// The transposed product C^T = B^T * A^T from the same A and B, which is how
// CUTLASS computes it. The output is C stored by rows, so this is not a drop-in
// replacement. It shows whether cuBLAS is held back by the orientation.
void run_cublas_swapped(cublasHandle_t handle, const Problem& p) {
  run_cublas(handle, {p.n, p.m, p.k, p.b, p.a, p.c});
}

struct Kernel {
  std::string name;
  std::function<void(const Problem&)> run;
  cudaFuncAttributes attributes;
};

// The name carries the whole configuration, so a CSV row explains itself.
template <int kM, int kN, int kK, int kStages, int kSwizzle>
Kernel make_kernel() {
  using Gemm = Int8Gemm<kM, kN, kK, kStages, kSwizzle>;
  Kernel kernel;
  kernel.name = std::to_string(kM) + "x" + std::to_string(kN) + "x" +
                std::to_string(kK) + "-p" + std::to_string(kStages) + "-s" +
                std::to_string(kSwizzle);
  kernel.run = run_cutlass<Gemm>;
  OZGEMM_CHECK_CUDA(cudaFuncGetAttributes(
      &kernel.attributes, cutlass::Kernel<typename Gemm::GemmKernel>));
  // Local memory means registers were spilled to GPU memory inside the kernel.
  std::printf("%-20s %3d registers per thread, %zu bytes spilled, %zu KiB shared "
              "memory\n",
              kernel.name.c_str(), kernel.attributes.numRegs,
              kernel.attributes.localSizeBytes,
              sizeof(typename Gemm::GemmKernel::SharedStorage) / 1024);
  return kernel;
}

// ---- Exactness -----------------------------------------------------------------

// Entries of -128 or -127. All products are positive and near 2^14, so sums grow
// to almost k * 2^14 and also use their lowest bits. Uniformly random entries
// would mostly cancel and never leave the range in which float is exact.
__global__ void fill_large_kernel(int8_t* data, size_t count, uint64_t seed) {
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    data[i] = static_cast<int8_t>(-128 + int(ozbench::mix(seed + i) >> 63));
  }
}

__global__ void count_different_kernel(const int32_t* x, const int32_t* y,
                                       size_t count, unsigned long long* total) {
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  unsigned long long different = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    different += x[i] != y[i];
  }
  if (different) atomicAdd(total, different);
}

// Compare every kernel with cuBLAS on one shape. Returns the number of failures.
int check_shape(cublasHandle_t handle, const std::vector<Kernel>& kernels, int m,
                int n, int k, bool large) {
  Buffer<int8_t> a(size_t(m) * k), b(size_t(k) * n);
  Buffer<int32_t> expected(size_t(m) * n), actual(size_t(m) * n);
  Buffer<unsigned long long> different(1);
  if (large) {
    fill_large_kernel<<<blocks_for(a.size()), kThreads>>>(a.get(), a.size(), 5);
    fill_large_kernel<<<blocks_for(b.size()), kThreads>>>(b.get(), b.size(), 6);
  } else {
    fill_random(a, 5);
    fill_random(b, 6);
  }
  run_cublas(handle, {m, n, k, a.get(), b.get(), expected.get()});

  int failures = 0;
  for (const Kernel& kernel : kernels) {
    // Clear the output, so a kernel that writes nothing cannot pass.
    OZGEMM_CHECK_CUDA(
        cudaMemset(actual.get(), 0x5A, actual.size() * sizeof(int32_t)));
    OZGEMM_CHECK_CUDA(cudaMemset(different.get(), 0, sizeof(unsigned long long)));
    kernel.run({m, n, k, a.get(), b.get(), actual.get()});
    count_different_kernel<<<blocks_for(actual.size()), kThreads>>>(
        expected.get(), actual.get(), actual.size(), different.get());
    unsigned long long count = 0;
    OZGEMM_CHECK_CUDA(cudaMemcpy(&count, different.get(), sizeof(count),
                                 cudaMemcpyDeviceToHost));
    if (count) {
      std::fprintf(stderr, "%s, m=%d n=%d k=%d: %llu entries differ from cuBLAS\n",
                   kernel.name.c_str(), m, n, k, count);
      ++failures;
    }
  }
  return failures;
}

int check_all(cublasHandle_t handle, const std::vector<Kernel>& kernels) {
  int failures = 0;
  for (bool large : {false, true}) {
    // Smaller than one tile, partly filled tiles at the edges, k that is not a
    // multiple of the slice depth, and the largest k (a multiple of 16) for
    // which INT32 sums cannot overflow.
    failures += check_shape(handle, kernels, 16, 16, 16, large);
    failures += check_shape(handle, kernels, 1040, 2000, 528, large);
    failures += check_shape(handle, kernels, 2000, 1040, 1072, large);
    failures += check_shape(handle, kernels, 400, 272,
                            ozgemm::kMaxInnerDim / 16 * 16, large);
  }
  return failures;
}

// ---- Timing --------------------------------------------------------------------

void bench_shape(ozbench::Harness& bench, cublasHandle_t handle,
                 const std::vector<Kernel>& kernels, int m, int n, int k) {
  Buffer<int8_t> a(size_t(m) * k), b(size_t(k) * n);
  Buffer<int32_t> c(size_t(m) * n);
  fill_random(a, 3);
  fill_random(b, 4);
  const Problem p{m, n, k, a.get(), b.get(), c.get()};
  // Operations as in the A100 data sheet: a multiplication and an addition each
  // count as one.
  const double ops = 2.0 * m * n * k;

  // All variants run in turns, so they see the same clock speed and temperature.
  std::vector<ozbench::Variant> variants;
  variants.push_back(
      {{"cublas", m, n, k, 1, ops, "TOPS"}, [&] { run_cublas(handle, p); }});
  variants.push_back({{"cublas-swapped", m, n, k, 1, ops, "TOPS"},
                      [&] { run_cublas_swapped(handle, p); }});
  for (const Kernel& kernel : kernels) {
    variants.push_back(
        {{kernel.name, m, n, k, 1, ops, "TOPS"}, [&] { kernel.run(p); }});
  }
  const std::vector<ozbench::Result> results = bench.compare(variants);

  // Time ratios are what the crossover formula needs, so show them directly.
  std::printf("  speed relative to cuBLAS:");
  for (size_t i = 1; i < results.size(); ++i) {
    std::printf("  %s %.3f", results[i].info.variant.c_str(),
                results[0].seconds.median / results[i].seconds.median);
  }
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) try {
  std::vector<int> sizes = {1024, 2048, 4096, 8192, 16384};
  std::vector<int> k_values = {256, 1024, 4096};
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

  ozbench::Harness bench("int8_gemm", options);
  cublasHandle_t handle;
  OZGEMM_CHECK_CUBLAS(cublasCreate(&handle));

  std::vector<Kernel> kernels;
  // Tile shape, stages and block order that CUTLASS selects by default.
  kernels.push_back(make_kernel<128, 256, 64, 3, 1>());
  // The same kernel with only the block order changed.
  kernels.push_back(make_kernel<128, 256, 64, 3, 8>());
  // Tile turned by 90 degrees.
  kernels.push_back(make_kernel<256, 128, 64, 3, 8>());
  // Deeper slices, so fewer loop steps with the same traffic.
  kernels.push_back(make_kernel<128, 256, 128, 3, 8>());
  // Half the tile: more traffic, but room for more stages.
  kernels.push_back(make_kernel<128, 128, 64, 5, 8>());
  kernels.push_back(make_kernel<128, 128, 128, 4, 8>());

  // Speed is meaningless if the result is wrong, so stop on any difference.
  // The timed shapes are checked as well: a kernel that skipped part of a large
  // product would look fast.
  int failures = check_all(handle, kernels);
  for (int n : sizes) failures += check_shape(handle, kernels, n, n, n, true);
  for (int k : k_values) {
    failures += check_shape(handle, kernels, sweep_mn, sweep_mn, k, true);
  }
  if (failures) {
    std::fprintf(stderr, "%d checks FAILED\n", failures);
    return 1;
  }
  std::printf("all kernels match cuBLAS bit for bit\n");

  for (int n : sizes) bench_shape(bench, handle, kernels, n, n, n);
  for (int k : k_values) {
    bench_shape(bench, handle, kernels, sweep_mn, sweep_mn, k);
  }
  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
