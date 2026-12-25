// Does the FP64 emulation built into cuBLAS run on this GPU?
//
// cuBLAS may silently use native FP64 instead of emulation, so the absence of an
// error proves nothing. This program looks for effects that only emulation can
// have:
//   * Accuracy. In "fixed" mode the caller chooses how many bits are kept. With
//     24 bits, a result from emulation must be far less accurate than FP64. If
//     it is identical to the native result in every bit, native FP64 was used.
//   * Time. Fewer bits need fewer INT8 products and take less time.
//
// Two known reasons for a fallback are excluded: the strategy "eager" asks for
// emulation even if it is slower, and a workspace of 8 GB is provided, the most
// that emulation needs according to the documentation.
//
// Usage: bench_cublas_emulation [--sizes 4096,8192] [harness options]

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "gpu_data.h"
#include "harness.h"
#include "ozgemm/check.h"

namespace {

using ozbench::Buffer;

struct Difference {
  size_t entries = 0;    // number of entries that are not bit-identical
  double relative = 0;   // largest difference / largest result
};

Difference compare(const std::vector<double>& x, const std::vector<double>& y) {
  Difference d;
  double largest = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    d.entries += x[i] != y[i];
    d.relative = std::fmax(d.relative, std::fabs(x[i] - y[i]));
    largest = std::fmax(largest, std::fabs(y[i]));
  }
  d.relative /= largest;
  return d;
}

std::vector<double> to_host(const Buffer<double>& b) {
  std::vector<double> h(b.size());
  OZGEMM_CHECK_CUDA(cudaMemcpy(h.data(), b.get(), h.size() * sizeof(double),
                               cudaMemcpyDeviceToHost));
  return h;
}

// One way of asking for emulation.
struct Request {
  const char* name;
  bool fixed;           // fixed number of bits, or chosen by cuBLAS
  int bits;             // only for fixed
  bool via_math_mode;   // plain cublasDgemm with a math mode, instead of
                        // cublasGemmEx with an emulated compute type
};

void run_size(ozbench::Harness& bench, cublasHandle_t handle, int n) {
  const size_t count = size_t(n) * n;
  Buffer<double> a(count), b(count), c(count);
  ozbench::fill_random(a, 1);
  ozbench::fill_random(b, 2);
  const double one = 1.0, zero = 0.0;
  const double work = 2.0 * n * n * n;

  auto dgemm = [&] {
    OZGEMM_CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                                    &one, a.get(), n, b.get(), n, &zero, c.get(),
                                    n));
  };
  auto emulated_gemm = [&] {
    OZGEMM_CHECK_CUBLAS(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a.get(), CUDA_R_64F, n,
        b.get(), CUDA_R_64F, n, &zero, c.get(), CUDA_R_64F, n,
        CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT));
  };

  OZGEMM_CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
  bench.measure({"native", n, n, n, 0, work, "TFLOPS"}, dgemm);
  const std::vector<double> native = to_host(c);

  // Sanity check of the method: a repeated native call must be bit-identical,
  // otherwise "identical" and "different" would mean nothing.
  dgemm();
  OZGEMM_CHECK_CUDA(cudaDeviceSynchronize());
  std::printf("           native repeated: %zu entries differ\n",
              compare(to_host(c), native).entries);

  const Request requests[] = {{"emu-dynamic", false, 0, false},
                              {"emu-24bit", true, 24, false},
                              {"emu-40bit", true, 40, false},
                              {"emu-55bit", true, 55, false},
                              {"emu-24bit-mode", true, 24, true}};
  for (const Request& r : requests) {
    OZGEMM_CHECK_CUBLAS(cublasSetFixedPointEmulationMantissaControl(
        handle, r.fixed ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED
                        : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
    if (r.fixed) {
      OZGEMM_CHECK_CUBLAS(
          cublasSetFixedPointEmulationMaxMantissaBitCount(handle, r.bits));
    }
    OZGEMM_CHECK_CUBLAS(cublasSetMathMode(
        handle, r.via_math_mode ? CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH
                                : CUBLAS_DEFAULT_MATH));

    // Clear the output, so that an earlier result cannot be mistaken for it.
    OZGEMM_CHECK_CUDA(cudaMemset(c.get(), 0, count * sizeof(double)));
    const ozbench::Case info{r.name, n, n, n, 0, work, "TFLOPS"};
    if (r.via_math_mode) {
      bench.measure(info, dgemm);
    } else {
      bench.measure(info, emulated_gemm);
    }
    const Difference d = compare(to_host(c), native);
    std::printf("           compared with native: %zu of %zu entries differ, "
                "largest relative difference %.1e\n",
                d.entries, count, d.relative);
  }
  OZGEMM_CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
}

}  // namespace

int main(int argc, char** argv) try {
  std::vector<int> sizes = {4096, 8192};
  const ozbench::Options options = ozbench::parse_options(argc, argv);
  if (options.rest.size() == 2 && options.rest[0] == "--sizes") {
    sizes = ozbench::parse_int_list("--sizes", options.rest[1]);
  } else if (!options.rest.empty()) {
    throw std::invalid_argument("unknown option: " + options.rest.front());
  }

  ozbench::Harness bench("cublas_emulation", options);
  cublasHandle_t handle;
  OZGEMM_CHECK_CUBLAS(cublasCreate(&handle));
  int version = 0;
  OZGEMM_CHECK_CUBLAS(cublasGetVersion(handle, &version));
  std::printf("cuBLAS version %d\n", version);

  Buffer<char> workspace(size_t{8} << 30);
  OZGEMM_CHECK_CUBLAS(
      cublasSetWorkspace(handle, workspace.get(), workspace.size()));
  OZGEMM_CHECK_CUBLAS(
      cublasSetEmulationStrategy(handle, CUBLAS_EMULATION_STRATEGY_EAGER));

  for (int n : sizes) run_size(bench, handle, n);

  // Return to the default workspace before the buffer is released.
  OZGEMM_CHECK_CUBLAS(cublasSetWorkspace(handle, nullptr, 0));
  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
