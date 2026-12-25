// How fast can INT8 Tensor Core instructions run when nothing else limits them?
//
// The kernel repeats "mma.sync" on operands that stay in registers. It loads
// nothing from memory inside the loop, so the result is the ceiling for every
// real INT8 GEMM kernel on this GPU.
//
// The instruction. All 32 threads of a warp together compute
//     C (16 x 8, INT32)  +=  A (16 x 32, INT8) * B (32 x 8, INT8)
// which is 16 * 8 * 32 = 4096 multiplications and as many additions. Each thread
// holds a small part ("fragment") of the matrices: 4 registers of A, 2 of B and
// 4 of C.
//
// Expected peak. 624 TOPS / (108 SMs * 1.41 GHz) = 4096 operations per clock and
// SM. One instruction is 8192 operations, and an SM has 4 Tensor Cores, one for
// each quarter of its warps. So each Tensor Core completes one instruction every
// 8 clocks.
//
// What is varied:
//   warps  per block. Block and SM have 4 quarters, so 4 warps are 1 per quarter.
//   sums   independent results C per warp. An instruction must wait for the
//          previous one that adds to the same C. With a single C and a single
//          warp per quarter the time per instruction is therefore the latency.
//
// Usage: bench_mma_peak [harness options]

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "harness.h"
#include "ozgemm/check.h"

namespace {

constexpr int kOpsPerMma = 2 * 16 * 8 * 32;  // multiplications plus additions
constexpr int kOperandWords = 16;            // operand registers per thread
constexpr int kTensorCoresPerSm = 4;

// C += A * B for one warp.
//   aligned   all threads of the warp execute it together
//   row.col   A fragments are stored by rows, B fragments by columns, so both
//             are contiguous along k. No other layout exists for INT8.
//   s32.s8.s8.s32   types of the result, A, B and the value added to
__device__ __forceinline__ void mma_s8(uint32_t (&c)[4], const uint32_t* a,
                                       const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Every warp performs iters * kSums instructions. `words` supplies the operand
// registers. The final sums are written to `out` if it is not null.
template <int kSums>
__global__ void mma_kernel(const uint32_t* words, int iters, uint32_t* out) {
  // Two A fragments and four B fragments, used in rotation. Real kernels also
  // reuse a few fragments for many results, and changing operands keep the power
  // use realistic.
  uint32_t a[2][4], b[4][2];
  for (int i = 0; i < 8; ++i) {
    a[i / 4][i % 4] = words[i];
    b[i / 2][i % 2] = words[8 + i];
  }

  uint32_t c[kSums][4];
#pragma unroll
  for (int s = 0; s < kSums; ++s) {
#pragma unroll
    for (int i = 0; i < 4; ++i) c[s][i] = 0;
  }

  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int s = 0; s < kSums; ++s) mma_s8(c[s], a[s % 2], b[(s / 2) % 4]);
  }

  if (out == nullptr) return;
  const size_t thread = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
#pragma unroll
  for (int s = 0; s < kSums; ++s) {
#pragma unroll
    for (int i = 0; i < 4; ++i) out[(thread * kSums + s) * 4 + i] = c[s][i];
  }
}

int num_sms = 0;

// With all operands equal to 1, each entry of C grows by 32 (the k extent) per
// instruction. The exact final value proves that every instruction was executed.
template <int kSums>
bool check_count(int warps) {
  const int iters = 100, blocks = num_sms, threads = warps * 32;
  const size_t count = size_t(blocks) * threads * kSums * 4;

  uint32_t *words, *out;
  OZGEMM_CHECK_CUDA(cudaMalloc(&words, kOperandWords * sizeof(uint32_t)));
  OZGEMM_CHECK_CUDA(cudaMalloc(&out, count * sizeof(uint32_t)));
  OZGEMM_CHECK_CUDA(cudaMemset(words, 1, kOperandWords * sizeof(uint32_t)));
  OZGEMM_CHECK_CUDA(cudaMemset(out, 0xFF, count * sizeof(uint32_t)));
  mma_kernel<kSums><<<blocks, threads>>>(words, iters, out);

  std::vector<uint32_t> host(count);
  OZGEMM_CHECK_CUDA(cudaMemcpy(host.data(), out, count * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost));
  OZGEMM_CHECK_CUDA(cudaFree(words));
  OZGEMM_CHECK_CUDA(cudaFree(out));
  for (uint32_t v : host) {
    if (v != uint32_t(32 * iters)) return false;
  }
  return true;
}

// Measure one configuration. Returns false if the check fails.
template <int kSums>
bool run(ozbench::Harness& bench, int warps, const uint32_t* words,
         double clock_hz) {
  const std::string name =
      "mma-w" + std::to_string(warps) + "-c" + std::to_string(kSums);
  if (!check_count<kSums>(warps)) {
    std::fprintf(stderr, "%s: wrong sums\n", name.c_str());
    return false;
  }
  // One block per SM. The iteration count gives a few milliseconds per launch,
  // so that launch overhead does not matter.
  const int iters = 800000 / (warps * kSums) + 1;
  const double per_tensor_core =
      double(iters) * kSums * warps / kTensorCoresPerSm;
  const double ops = per_tensor_core * kTensorCoresPerSm * num_sms * kOpsPerMma;
  // The matrix size columns do not apply here and stay 0.
  const ozbench::Result r =
      bench.measure({name, 0, 0, 0, 0, ops, "TOPS"}, [&] {
        mma_kernel<kSums><<<num_sms, warps * 32>>>(words, iters, nullptr);
      });
  std::printf("           %.1f clocks per instruction and Tensor Core at %.0f MHz\n",
              r.seconds.median * clock_hz / per_tensor_core, clock_hz / 1e6);
  return true;
}

}  // namespace

int main(int argc, char** argv) try {
  const ozbench::Options options = ozbench::parse_options(argc, argv);
  if (!options.rest.empty()) {
    throw std::invalid_argument("unknown option: " + options.rest.front());
  }
  ozbench::Harness bench("mma_peak", options);

  int clock_khz = 0;  // highest SM clock, not the current one
  OZGEMM_CHECK_CUDA(
      cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
  OZGEMM_CHECK_CUDA(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
  const double clock_hz = clock_khz * 1e3;
  const double peak =
      double(num_sms) * clock_hz * kTensorCoresPerSm * kOpsPerMma / 8 / 1e12;
  std::printf("%d SMs at %.0f MHz: expected peak %.1f TOPS\n", num_sms,
              clock_hz / 1e6, peak);

  // Arbitrary mixed bit patterns for the timed runs.
  uint32_t host_words[kOperandWords];
  for (int i = 0; i < kOperandWords; ++i) host_words[i] = 0x9E3779B9u * (i + 1);
  uint32_t* words;
  OZGEMM_CHECK_CUDA(cudaMalloc(&words, sizeof(host_words)));
  OZGEMM_CHECK_CUDA(cudaMemcpy(words, host_words, sizeof(host_words),
                               cudaMemcpyHostToDevice));

  bool ok = true;
  for (int warps : {4, 8, 16}) {
    ok &= run<1>(bench, warps, words, clock_hz);
    ok &= run<2>(bench, warps, words, clock_hz);
    ok &= run<4>(bench, warps, words, clock_hz);
    ok &= run<8>(bench, warps, words, clock_hz);
    ok &= run<16>(bench, warps, words, clock_hz);
  }
  OZGEMM_CHECK_CUDA(cudaFree(words));
  std::printf("%s\n", ok ? "all sums correct" : "FAILED");
  return ok ? 0 : 1;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
