// Tests of the CUTLASS kernels: the unfused ones, which write INT32 sums, and the
// fused ones, which reduce them modulo m and write UINT8.
//
// The expected sums come from cuBLAS. The expected residues are calculated from
// them with the ordinary remainder operator, which shares no code and no
// constants with the reduction being tested.
//
// Every kernel variant is tested with every modulus on every shape, with three kinds
// of operands:
//   random     the full INT8 range
//   positive   all products near +2^14, so sums come close to +2^31 at the
//              largest k
//   negative   all products near -2^14
//
// Also tested: no kernel spills registers, and the automatic choice returns the
// variant that the tuning found. Exit code: 0 if everything is right.

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gpu_data.h"
#include "kernels.h"
#include "ozgemm/check.h"
#include "ozgemm/crt_table.h"
#include "ozgemm/kernel_variants.h"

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
unsigned long long count_wrong(const Buffer<int32_t>& sums, const T* actual, int m,
                               int ld, int modulus) {
  Buffer<unsigned long long> total(1);
  OZGEMM_CHECK_CUDA(cudaMemset(total.get(), 0, sizeof(unsigned long long)));
  T marker;
  memset(&marker, kMarker, sizeof(T));
  count_wrong_kernel<<<blocks_for(sums.size()), kThreads>>>(
      sums.get(), actual, sums.size(), m, ld, modulus, marker, total.get());
  unsigned long long result = 0;
  OZGEMM_CHECK_CUDA(cudaMemcpy(&result, total.get(), sizeof(result),
                               cudaMemcpyDeviceToHost));
  return result;
}

void require(bool started) {
  if (started) return;
  std::fprintf(stderr, "a CUTLASS kernel could not be started\n");
  std::exit(1);
}

int failures = 0;

void report(int variant, const char* kernel, const char* data, int m, int n, int k,
            int modulus, unsigned long long wrong) {
  if (!wrong) return;
  ++failures;
  std::printf("%s %s, %s, m=%d n=%d k=%d modulus=%d: %llu wrong entries\n",
              ozgemm::kKernelVariants[variant].name, kernel, data, m, n, k, modulus,
              wrong);
}

enum class Data { kRandom, kPositive, kNegative };

// The table must contain every modulus.
void test_shape(cublasHandle_t handle, int m, int n, int k, Data data,
                const ozgemm::CrtTable& table) {
  // Leading dimensions larger than the matrix, as in the DGEMM library.
  const int ld_in = k + 64, ld_out = m + 48;
  Buffer<int8_t> a(size_t(ld_in) * m), b(size_t(ld_in) * n);
  const size_t stride = size_t(ld_out) * n;
  Buffer<int32_t> expected(stride), product(2 * stride);
  Buffer<uint8_t> fused(table.num_moduli * stride);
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

  for (int v = 0; v < ozgemm::kNumKernelVariants; ++v) {
    // An input stride of 0 gives every product the same operands. That products with
    // different operands are not mixed up is tested in test_dgemm.py.
    ozgemm::ProductBatch batch{2,       m, n,     k,           a.get(), 0,
                               b.get(), 0, ld_in, int64_t(stride), ld_out};
    OZGEMM_CHECK_CUDA(cudaMemset(product.get(), kMarker, 4 * product.size()));
    require(ozgemm::launch_unfused(v, batch, product.get()));
    for (int i = 0; i < batch.count; ++i) {
      report(v, "unfused", name, m, n, k, 0,
             count_wrong(expected, product.get() + i * stride, m, ld_out, 0));
    }

    // All moduli in one launch.
    OZGEMM_CHECK_CUDA(cudaMemset(fused.get(), kMarker, fused.size()));
    batch.count = table.num_moduli;
    require(ozgemm::launch_fused(v, batch, fused.get(), table, 0));
    for (int q = 0; q < table.num_moduli; ++q) {
      const int modulus = table.modulus[q];
      report(v, "fused", name, m, n, k, modulus,
             count_wrong(expected, fused.get() + q * stride, m, ld_out, modulus));
    }
  }
}

// Registers that do not fit are spilled to GPU memory, which would add the very
// traffic that fusion is meant to save.
void test_registers(int variant) {
  for (bool fused : {false, true}) {
    cudaFuncAttributes attributes;
    OZGEMM_CHECK_CUDA(ozgemm::kernel_attributes(variant, fused, &attributes));
    std::printf("%-18s %-8s %d registers per thread, %zu bytes spilled\n",
                ozgemm::kKernelVariants[variant].name, fused ? "fused" : "unfused",
                attributes.numRegs, attributes.localSizeBytes);
    if (attributes.localSizeBytes != 0) ++failures;
  }
}

// Each measured shape is the closest one to itself, so its own result must be used.
void test_selection() {
  for (const ozgemm::TunedShape& t : ozgemm::kTunedShapes) {
    const int got = ozgemm::select_kernel_variant(t.mn, t.mn, t.k);
    if (got == t.variant) continue;
    ++failures;
    std::printf("mn=%d k=%d: variant %d selected instead of %d\n", t.mn, t.k, got,
                t.variant);
  }
}

}  // namespace

int main() {
  for (int v = 0; v < ozgemm::kNumKernelVariants; ++v) test_registers(v);
  test_selection();

  // The largest table contains all moduli.
  const ozgemm::CrtTable& table = *ozgemm::find_crt_table(ozgemm::kMaxModuli);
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
      test_shape(handle, s[0], s[1], s[2], data, table);
      ++cases;
    }
  }
  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));

  std::printf("%d variants, %d moduli, %d cases each: %d failures\n",
              ozgemm::kNumKernelVariants, table.num_moduli, cases, failures);
  return failures ? 1 : 0;
}
