// Fused against unfused: the time to get from INT8 residues to the UINT8 residues
// of the product, for one modulus.
//
// Complete variants, which all produce the same UINT8 matrix:
//   cublas         cuBLAS INT8 GEMM, then the reduction kernel
//   unfused        CUTLASS kernel with INT32 output, then the reduction kernel
//   fused          the same CUTLASS kernel with the reduction inside
// Parts, to see where the time goes:
//   cublas-gemm    only the INT32 product
//   unfused-gemm   only the INT32 product
//   reduce         only the reduction
//
// "unfused" against "fused" shows the effect of fusion alone. "cublas" also has a
// different multiply loop.
//
// Usage: bench_fusion [--sizes 1024,2048] [--k-values 256,512]
//                     [--k-sweep-mn 8192] [--once yes] [harness options]
//   --sizes       square products, m = n = k
//   --k-values    inner dimensions at fixed m = n. If only one of the two lists is
//                 given, the other is left out.
//   --once yes    run every part once without timing it, for scripts/profile.sh

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gpu_data.h"
#include "harness.h"
#include "kernels.h"
#include "ozgemm/check.h"
#include "ozgemm/crt_table.h"
#include "ozgemm/kernel_variants.h"

namespace {

using ozbench::blocks_for;
using ozbench::Buffer;
using ozbench::kThreads;

// Modulus number 1 of 16. The kernels take every modulus as an argument, so the
// choice does not affect the time.
constexpr int kNumModuli = 16, kModulus = 1;

void require(bool started) {
  if (started) return;
  std::fprintf(stderr, "a CUTLASS kernel could not be started\n");
  std::exit(1);
}

// All variants for one shape, with their data.
class Problem {
 public:
  Problem(int m, int n, int k)
      : m_(m), n_(n), k_(k), a_(size_t(m) * k), b_(size_t(n) * k),
        p_(size_t(m) * n), r_(size_t(m) * n) {
    ozbench::fill_random(a_, 3);
    ozbench::fill_random(b_, 4);
  }

  void cublas_gemm(cublasHandle_t handle) const {
    const int32_t one = 1, zero = 0;
    OZGEMM_CHECK_CUBLAS(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, m_, n_, k_, &one, a_.get(), CUDA_R_8I, k_,
        b_.get(), CUDA_R_8I, k_, &zero, p_.get(), CUDA_R_32I, m_,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
  }
  void unfused_gemm() const {
    require(ozgemm::launch_unfused(variant_, batch_, p_.get()));
  }
  void reduce() const {
    ozgemm::launch_reduce(p_.get(), r_.get(), p_.size(), 1, table_, kModulus);
  }
  void fused() const {
    require(ozgemm::launch_fused(variant_, batch_, r_.get(), table_, kModulus));
  }

  const Buffer<uint8_t>& result() const { return r_; }
  ozbench::Case info(const char* name, double work) const {
    return {name, m_, n_, k_, 1, work, "TOPS"};
  }
  double operations() const { return 2.0 * m_ * n_ * k_; }

 private:
  int m_, n_, k_;
  Buffer<int8_t> a_, b_;
  Buffer<int32_t> p_;
  Buffer<uint8_t> r_;
  const ozgemm::CrtTable& table_ = *ozgemm::find_crt_table(kNumModuli);
  // A batch of one product has no use for the strides.
  const ozgemm::ProductBatch batch_{1,        m_, n_, k_, a_.get(), 0,
                                    b_.get(), 0,  k_, 0,  m_};
  // The same variant for both kernels, chosen as in the library.
  const int variant_ = ozgemm::select_kernel_variant(m_, n_, k_);
};

__global__ void count_different_kernel(const uint8_t* x, const uint8_t* y,
                                       size_t count, unsigned long long* total) {
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  unsigned long long different = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    different += x[i] != y[i];
  }
  if (different) atomicAdd(total, different);
}

// All complete variants must give the same matrix. Bit-exactness is proven by the
// tests on smaller shapes; this extends it to the shapes that are timed.
void check_results(const Problem& p, cublasHandle_t handle) {
  Buffer<uint8_t> expected(p.result().size());
  Buffer<unsigned long long> total(1);
  OZGEMM_CHECK_CUDA(cudaMemset(total.get(), 0, sizeof(unsigned long long)));
  p.cublas_gemm(handle);
  p.reduce();
  OZGEMM_CHECK_CUDA(cudaMemcpy(expected.get(), p.result().get(), expected.size(),
                               cudaMemcpyDeviceToDevice));
  const std::function<void()> others[] = {[&] { p.unfused_gemm(); p.reduce(); },
                                          [&] { p.fused(); }};
  for (const auto& run : others) {
    // Clear the output, so a variant that writes nothing cannot pass.
    OZGEMM_CHECK_CUDA(cudaMemset(p.result().get(), 0xFF, expected.size()));
    run();
    count_different_kernel<<<blocks_for(expected.size()), kThreads>>>(
        expected.get(), p.result().get(), expected.size(), total.get());
  }
  unsigned long long different = 0;
  OZGEMM_CHECK_CUDA(cudaMemcpy(&different, total.get(), sizeof(different),
                               cudaMemcpyDeviceToHost));
  if (different) throw std::runtime_error("the backends disagree");
}

void bench_shape(ozbench::Harness& bench, cublasHandle_t handle, int m, int n, int k) {
  const Problem p(m, n, k);
  check_results(p, handle);
  const double ops = p.operations();
  // The reduction alone does no INT8 products, so it has no rate.
  const std::vector<ozbench::Result> r = bench.compare({
      {p.info("cublas", ops), [&] { p.cublas_gemm(handle); p.reduce(); }},
      {p.info("unfused", ops), [&] { p.unfused_gemm(); p.reduce(); }},
      {p.info("fused", ops), [&] { p.fused(); }},
      {p.info("cublas-gemm", ops), [&] { p.cublas_gemm(handle); }},
      {p.info("unfused-gemm", ops), [&] { p.unfused_gemm(); }},
      {p.info("reduce", 0), [&] { p.reduce(); }},
  });
  const double fused = r[2].seconds.median;
  std::printf("  time saved by fused: %.1f%% against unfused, %.1f%% against cublas\n",
              100 * (1 - fused / r[1].seconds.median),
              100 * (1 - fused / r[0].seconds.median));
}

}  // namespace

int main(int argc, char** argv) try {
  std::vector<int> sizes, k_values;
  int sweep_mn = 8192;
  bool once = false;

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
    } else if (name == "--once" && value == "yes") {
      once = true;
    } else {
      throw std::invalid_argument("unknown option: " + name);
    }
  }
  if (sizes.empty() && k_values.empty()) {
    sizes = {1024, 2048, 4096, 8192, 16384};
    k_values = {256, 512, 1024, 2048, 4096, 8192, 16384};
  }

  cublasHandle_t handle;
  OZGEMM_CHECK_CUBLAS(cublasCreate(&handle));

  // The harness creates its CSV file at once, so only make it for timed runs.
  std::unique_ptr<ozbench::Harness> bench;
  if (!once) bench = std::make_unique<ozbench::Harness>("fusion", options);
  auto run = [&](int m, int n, int k) {
    if (!once) return bench_shape(*bench, handle, m, n, k);
    const Problem p(m, n, k);
    p.cublas_gemm(handle);
    p.unfused_gemm();
    p.reduce();
    p.fused();
    OZGEMM_CHECK_CUDA(cudaDeviceSynchronize());
    std::printf("ran m=%d n=%d k=%d\n", m, n, k);
  };
  for (int n : sizes) run(n, n, n);
  for (int k : k_values) run(sweep_mn, sweep_mn, k);

  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
