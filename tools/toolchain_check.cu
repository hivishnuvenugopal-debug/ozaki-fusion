// Toolchain check: do compiler, driver, cuBLAS and CUTLASS work together?
//
// The program multiplies two small INT8 matrices with INT32 accumulation in
// three ways: a plain CPU loop, cuBLAS, and a stock CUTLASS SM80 Tensor Core
// kernel. This is the operation Ozaki-II runs once per modulus. All arithmetic
// is exact integer arithmetic, so the results must agree bit for bit. Any
// difference is an error, not rounding.
//
// Exit code: 0 if everything agrees, 1 otherwise.

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "cutlass/gemm/device/gemm.h"
#include "cutlass/version.h"

// Stop with a readable message if a CUDA runtime call fails.
#define CHECK_CUDA(call)                                                  \
  do {                                                                    \
    const cudaError_t err_ = (call);                                      \
    if (err_ != cudaSuccess) {                                            \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__,  \
                   #call, cudaGetErrorString(err_));                      \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

// Same for cuBLAS, which has its own status type.
#define CHECK_CUBLAS(call)                                                \
  do {                                                                    \
    const cublasStatus_t err_ = (call);                                   \
    if (err_ != CUBLAS_STATUS_SUCCESS) {                                  \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__,  \
                   #call, cublasGetStatusString(err_));                   \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

namespace {

// Three different sizes, so that swapped dimensions cannot go unnoticed.
// All are multiples of 16 because CUTLASS loads INT8 data in 16-byte vectors.
constexpr int kM = 272;
constexpr int kN = 208;
constexpr int kK = 512;

// Memory layout used by all three versions:
//   A: row-major    M x K, so each row (the k direction) is contiguous
//   B: column-major K x N, so each column (the k direction) is contiguous
//   C: row-major    M x N
// The INT8 Tensor Core instruction reads operands that are contiguous along k,
// so this layout needs no rearranging inside the kernel.
using CutlassGemm = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor,        // A
    int8_t, cutlass::layout::ColumnMajor,     // B
    int32_t, cutlass::layout::RowMajor,       // C
    int32_t,                                  // accumulator: exact sums
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80>;

// Reference result on the CPU.
std::vector<int32_t> host_gemm(const std::vector<int8_t>& a,
                               const std::vector<int8_t>& b) {
  std::vector<int32_t> c(static_cast<size_t>(kM) * kN);
  for (int i = 0; i < kM; ++i) {
    for (int j = 0; j < kN; ++j) {
      int32_t sum = 0;  // |sum| <= K * 128^2 = 2^23, far below the INT32 limit
      for (int l = 0; l < kK; ++l) {
        sum += int32_t(a[size_t(i) * kK + l]) * int32_t(b[size_t(j) * kK + l]);
      }
      c[size_t(i) * kN + j] = sum;
    }
  }
  return c;
}

// Copy a result back and count the entries that differ from the reference.
size_t count_mismatches(const int32_t* device_c,
                        const std::vector<int32_t>& reference) {
  std::vector<int32_t> c(reference.size());
  CHECK_CUDA(cudaMemcpy(c.data(), device_c, c.size() * sizeof(int32_t),
                        cudaMemcpyDeviceToHost));
  size_t bad = 0;
  for (size_t i = 0; i < c.size(); ++i) bad += (c[i] != reference[i]);
  return bad;
}

void run_cublas(const int8_t* a, const int8_t* b, int32_t* c) {
  cublasHandle_t handle;
  CHECK_CUBLAS(cublasCreate(&handle));
  int version = 0;
  CHECK_CUBLAS(cublasGetVersion(handle, &version));
  std::printf("cuBLAS version        %d\n", version);

  // cuBLAS assumes column-major storage. Our row-major C (M x N) is the same
  // memory as column-major C^T (N x M), so we ask for C^T = B^T * A^T:
  //   B is column-major K x N, so it needs "transpose".
  //   Row-major A (M x K) is already column-major A^T (K x M).
  const int32_t one = 1, zero = 0;
  CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, kN, kM, kK, &one,
                            b, CUDA_R_8I, kK, a, CUDA_R_8I, kK, &zero, c,
                            CUDA_R_32I, kN, CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT));
  // cuBLAS returns before the GPU has finished, so wait and collect errors.
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUBLAS(cublasDestroy(handle));
}

void run_cutlass(int8_t* a, int8_t* b, int32_t* c) {
  // D = alpha * A * B + beta * C. With beta = 0, C is never read, so the
  // output buffer can be passed for both C and D.
  typename CutlassGemm::Arguments args{{kM, kN, kK}, {a, kK}, {b, kK},
                                       {c, kN},      {c, kN}, {1, 0}};
  cutlass::Status status = CutlassGemm::can_implement(args);
  CutlassGemm gemm;
  if (status == cutlass::Status::kSuccess) status = gemm(args);
  if (status != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "CUTLASS failed: %s\n",
                 cutlassGetStatusString(status));
    std::exit(1);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
}

}  // namespace

int main() {
  // ---- Versions, for the benchmark record -----------------------------------
  int driver = 0, runtime = 0;
  CHECK_CUDA(cudaDriverGetVersion(&driver));
  CHECK_CUDA(cudaRuntimeGetVersion(&runtime));
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("GPU                   %s (sm_%d%d, %.1f GiB)\n", prop.name,
              prop.major, prop.minor, prop.totalGlobalMem / 1073741824.0);
  std::printf("CUDA supported/runtime %d / %d\n", driver, runtime);
  std::printf("nvcc                  %d.%d.%d\n", __CUDACC_VER_MAJOR__,
              __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__);
  std::printf("host compiler         gcc %s\n", __VERSION__);
  std::printf("CUTLASS               %d.%d.%d\n", CUTLASS_MAJOR, CUTLASS_MINOR,
              CUTLASS_PATCH);

  // ---- Inputs ---------------------------------------------------------------
  // The full INT8 range including -128, because residues modulo 256 use it.
  std::mt19937 rng(12345);  // fixed seed: every run tests the same data
  std::uniform_int_distribution<int> dist(-128, 127);
  std::vector<int8_t> a(size_t(kM) * kK), b(size_t(kN) * kK);
  for (auto& x : a) x = static_cast<int8_t>(dist(rng));
  for (auto& x : b) x = static_cast<int8_t>(dist(rng));
  const std::vector<int32_t> reference = host_gemm(a, b);

  int8_t *da = nullptr, *db = nullptr;
  int32_t* dc = nullptr;
  const size_t c_bytes = reference.size() * sizeof(int32_t);
  CHECK_CUDA(cudaMalloc(&da, a.size()));
  CHECK_CUDA(cudaMalloc(&db, b.size()));
  CHECK_CUDA(cudaMalloc(&dc, c_bytes));
  CHECK_CUDA(cudaMemcpy(da, a.data(), a.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(db, b.data(), b.size(), cudaMemcpyHostToDevice));

  // ---- Compare --------------------------------------------------------------
  // The output is filled with a marker before each run. Otherwise a kernel
  // that wrote nothing could pass on the previous run's correct result.
  CHECK_CUDA(cudaMemset(dc, 0x5A, c_bytes));
  run_cublas(da, db, dc);
  const size_t bad_cublas = count_mismatches(dc, reference);

  CHECK_CUDA(cudaMemset(dc, 0x5A, c_bytes));
  run_cutlass(da, db, dc);
  const size_t bad_cutlass = count_mismatches(dc, reference);

  std::printf("cuBLAS  INT8 GEMM     %zu of %zu entries wrong\n", bad_cublas,
              reference.size());
  std::printf("CUTLASS INT8 GEMM     %zu of %zu entries wrong\n", bad_cutlass,
              reference.size());

  CHECK_CUDA(cudaFree(da));
  CHECK_CUDA(cudaFree(db));
  CHECK_CUDA(cudaFree(dc));

  const bool ok = bad_cublas == 0 && bad_cutlass == 0;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
