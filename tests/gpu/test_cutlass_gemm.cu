// Tests of the CUTLASS kernels: the unfused one, which writes INT32 sums, and the
// fused one, which reduces them modulo m and writes UINT8.
//
// The expected sums come from cuBLAS. The expected residues are calculated from
// them with the ordinary remainder operator, which shares no code and no
// constants with the reduction being tested.
//
// Every modulus that occurs in any table is tested on every shape, with three
// kinds of operands:
//   random     the full INT8 range
//   positive   all products near +2^14, so sums come close to +2^31 at the
//              largest k
//   negative   all products near -2^14
//
// Exit code: 0 if everything is exact and no kernel spills registers.

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>

#include "cutlass_gemm.h"
#include "gpu_data.h"
#include "ozgemm/check.h"
#include "ozgemm/crt_table.h"

namespace {

using ozbench::blocks_for;
using ozbench::Buffer;
using ozbench::fill_random;
using ozbench::kThreads;

constexpr uint8_t kMarker = 0x5A;  // fills the outputs before each run

// Entries `base` or `base + 1` at random, so that the lowest bits of the sums vary.
__global__ void fill_near_kernel(int8_t* data, size_t count, int base,
                                 uint64_t seed) {
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    data[i] = static_cast<int8_t>(base + int(ozbench::mix(seed + i) >> 63));
  }
}

void fill_near(const Buffer<int8_t>& b, int base, uint64_t seed) {
  fill_near_kernel<<<blocks_for(b.size()), kThreads>>>(b.get(), b.size(), base,
                                                       seed);
}

// What must be in memory for one entry of the buffer `sums`.
//   modulus = 0: the sum itself.
//   otherwise:   its remainder in [0, m). In C++ the remainder of a negative
//                number is negative or zero, so m is added.
__device__ int32_t expected_value(int32_t sum, int modulus) {
  if (modulus == 0) return sum;
  const int32_t r = sum % modulus;
  return r < 0 ? r + modulus : r;
}

// Count wrong entries of an output with leading dimension ld. Rows m to ld - 1
// do not belong to the matrix and must still hold the marker.
template <typename T>
__global__ void count_wrong_kernel(const int32_t* sums, const T* actual,
                                   size_t count, int m, int ld, int modulus,
                                   T marker, unsigned long long* total) {
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  unsigned long long wrong = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const bool inside = int(i % ld) < m;
    wrong += inside ? int32_t(actual[i]) != expected_value(sums[i], modulus)
                    : actual[i] != marker;
  }
  if (wrong) atomicAdd(total, wrong);
}

template <typename T>
unsigned long long count_wrong(const Buffer<int32_t>& sums, const Buffer<T>& actual,
                               int m, int ld, int modulus) {
  Buffer<unsigned long long> total(1);
  OZGEMM_CHECK_CUDA(cudaMemset(total.get(), 0, sizeof(unsigned long long)));
  T marker;
  memset(&marker, kMarker, sizeof(T));
  count_wrong_kernel<<<blocks_for(sums.size()), kThreads>>>(
      sums.get(), actual.get(), sums.size(), m, ld, modulus, marker, total.get());
  unsigned long long result = 0;
  OZGEMM_CHECK_CUDA(cudaMemcpy(&result, total.get(), sizeof(result),
                               cudaMemcpyDeviceToHost));
  return result;
}

void require(cutlass::Status status) {
  if (status == cutlass::Status::kSuccess) return;
  std::fprintf(stderr, "CUTLASS failed: %s\n", cutlassGetStatusString(status));
  std::exit(1);
}

int failures = 0;

void report(const char* kernel, const char* data, int m, int n, int k, int modulus,
            unsigned long long wrong) {
  if (!wrong) return;
  ++failures;
  std::printf("%s, %s, m=%d n=%d k=%d modulus=%d: %llu wrong entries\n", kernel,
              data, m, n, k, modulus, wrong);
}

enum class Data { kRandom, kPositive, kNegative };

// `parameters` holds each distinct modulus once.
void test_shape(cublasHandle_t handle, int m, int n, int k, Data data,
                const std::map<int, ozgemm::ReduceProduct::Params>& parameters) {
  // Leading dimensions larger than the matrix, as in the DGEMM library.
  const int ld_in = k + 64, ld_out = m + 48;
  Buffer<int8_t> a(size_t(ld_in) * m), b(size_t(ld_in) * n);
  Buffer<int32_t> expected(size_t(ld_out) * n), product(size_t(ld_out) * n);
  Buffer<uint8_t> fused(size_t(ld_out) * n);
  const char* name = "random";
  if (data == Data::kRandom) {
    fill_random(a, 1);
    fill_random(b, 2);
  } else {
    // A is -128 or -127. B is the same for positive sums, or 126 or 127.
    name = data == Data::kPositive ? "positive" : "negative";
    fill_near(a, -128, 1);
    fill_near(b, data == Data::kPositive ? -128 : 126, 2);
  }

  const int32_t one = 1, zero = 0;
  OZGEMM_CHECK_CUBLAS(cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, a.get(), CUDA_R_8I, ld_in,
      b.get(), CUDA_R_8I, ld_in, &zero, expected.get(), CUDA_R_32I, ld_out,
      CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));

  OZGEMM_CHECK_CUDA(cudaMemset(product.get(), kMarker, 4 * product.size()));
  require(ozgemm::launch_gemm<ozgemm::ProductGemm>(
      m, n, k, a.get(), ld_in, b.get(), ld_in, product.get(), ld_out, {1, 0}));
  report("unfused", name, m, n, k, 0, count_wrong(expected, product, m, ld_out, 0));

  for (const auto& [modulus, params] : parameters) {
    OZGEMM_CHECK_CUDA(cudaMemset(fused.get(), kMarker, fused.size()));
    require(ozgemm::launch_gemm<ozgemm::FusedGemm>(m, n, k, a.get(), ld_in, b.get(),
                                                   ld_in, fused.get(), ld_out,
                                                   params));
    report("fused", name, m, n, k, modulus,
           count_wrong(expected, fused, m, ld_out, modulus));
  }
}

// Registers that do not fit are spilled to GPU memory, which would add the very
// traffic that fusion is meant to save.
void test_registers(const char* name, const void* kernel) {
  cudaFuncAttributes attributes;
  OZGEMM_CHECK_CUDA(cudaFuncGetAttributes(&attributes, kernel));
  std::printf("%-22s %d registers per thread, %zu bytes spilled\n", name,
              attributes.numRegs, attributes.localSizeBytes);
  if (attributes.localSizeBytes != 0) ++failures;
}

}  // namespace

int main() {
  // CUTLASS starts batched kernels through a second entry function, "Kernel2".
  test_registers("unfused", (void*)cutlass::Kernel<ozgemm::ProductGemm::GemmKernel>);
  test_registers("fused", (void*)cutlass::Kernel<ozgemm::FusedGemm::GemmKernel>);
  test_registers("unfused, all moduli",
                 (void*)cutlass::Kernel2<ozgemm::ProductGemms::GemmKernel>);
  test_registers("fused, all moduli",
                 (void*)cutlass::Kernel2<ozgemm::FusedGemms::GemmKernel>);

  std::map<int, ozgemm::ReduceProduct::Params> parameters;
  for (int count = ozgemm::kMinModuli; count <= ozgemm::kMaxModuli; ++count) {
    const ozgemm::CrtTable& table = *ozgemm::find_crt_table(count);
    for (int q = 0; q < count; ++q) {
      parameters.emplace(int(table.modulus[q]),
                         ozgemm::ReduceProduct::Params(table, q));
    }
  }

  cublasHandle_t handle;
  OZGEMM_CHECK_CUBLAS(cublasCreate(&handle));
  // Smaller than one tile, several tiles with partly filled ones at the edges in
  // both orientations, k that is not a multiple of the slice depth, any n, and
  // the largest k (a multiple of 16) for which INT32 sums cannot overflow.
  const int shapes[][3] = {{16, 1, 16},
                           {1040, 1999, 528},
                           {2000, 1037, 1072},
                           {400, 273, ozgemm::kMaxInnerDim / 16 * 16}};
  int cases = 0;
  for (const auto& s : shapes) {
    for (Data data : {Data::kRandom, Data::kPositive, Data::kNegative}) {
      test_shape(handle, s[0], s[1], s[2], data, parameters);
      ++cases;
    }
  }
  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));

  std::printf("%zu moduli from %d to %d, %d cases each: %d failures\n",
              parameters.size(), parameters.begin()->first,
              parameters.rbegin()->first, cases, failures);
  return failures ? 1 : 0;
}
