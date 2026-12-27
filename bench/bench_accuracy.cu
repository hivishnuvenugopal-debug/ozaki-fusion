// Accuracy of the emulated DGEMM against native DGEMM, including inputs for which the
// emulation is not good enough. No times are measured.
//
// Inputs, named as in the output file:
//   phi      entries (uniform - 0.5) * exp(phi * normal), as in the papers on the Ozaki
//            scheme. A larger phi spreads the exponents more widely. With phi = 0 all
//            entries are multiples of 2^-53, so from 15 moduli on nothing is cut off
//            when they are scaled to integers. That is better than for real data.
//   graded   entries as for phi = 0.5, but column l of A is multiplied by 2^g and row l of B by
//            2^-g, with a random whole number g in [-spread/2, spread/2]. The exact
//            product and the errors of native DGEMM do not depend on the spread at
//            all. The emulation scales whole rows of A and columns of B, so it loses
//            the small entries.
//
// Output: accuracy_sweep.csv with the three measures of error_measure.h, and the error that
// the library itself reports in its check for badly scaled inputs.
// num_moduli = 0 is native DGEMM. scripts/summarize_accuracy.py finds the smallest
// sufficient number of moduli.
//
// The errors depend on k but not on m or n, except that more entries make it more
// likely to meet a bad one. So m = n = 1024 throughout, and all entries are checked.
//
// Usage: bench_accuracy [--k-values 1024,4096,16384] [--seeds 10] [--first-seed 1]

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_util.h"
#include "error_measure.h"
#include "gpu_data.h"
#include "ozgemm/check.h"
#include "ozgemm/dgemm.h"

namespace {

using ozbench::blocks_for;
using ozbench::Buffer;
using ozbench::kThreads;

constexpr int kSize = 1024;  // m and n
constexpr int kMinModuli = 13, kMaxModuli = 20;

enum class Input { kPhi, kGraded };

// Uniform in (0, 1), so that its logarithm is finite.
__device__ double uniform(uint64_t bits) {
  return (double(bits >> 12) + 0.5) * 0x1p-52;
}

// Entry (i, l) of A or (l, j) of B. Every random number has its own seed.
__global__ void fill_phi_kernel(double* data, size_t count, double phi,
                                uint64_t seed) {
  constexpr double kTwoPi = 6.283185307179586;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const double u = uniform(ozbench::mix(seed + 3 * i));
    // Box-Muller: a normally distributed number from two uniform ones.
    const double r = sqrt(-2 * log(uniform(ozbench::mix(seed + 3 * i + 1))));
    const double normal = r * cos(kTwoPi * uniform(ozbench::mix(seed + 3 * i + 2)));
    data[i] = (u - 0.5) * exp(phi * normal);
  }
}

// Multiply entry i by 2^g or 2^-g, where g belongs to the inner index l. In A (stored
// by columns of `rows` entries) l is the column, in B it is the row.
__global__ void grade_kernel(double* data, size_t count, int rows, bool is_a,
                             int spread, uint64_t seed) {
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const uint64_t l = is_a ? i / rows : i % rows;
    const int g = int(ozbench::mix(seed + l) % uint64_t(spread + 1)) - spread / 2;
    data[i] = ldexp(data[i], is_a ? g : -g);
  }
}

void check(ozgemm::Status s) {
  if (s != ozgemm::Status::kSuccess) throw std::runtime_error(ozgemm::status_text(s));
}

// Writes accuracy_sweep.csv into the result directory, or nothing if there is none.
class Output {
 public:
  Output() {
    const char* dir = std::getenv("OZGEMM_RESULT_DIR");
    if (!dir) return;
    const std::string path = std::string(dir) + "/accuracy_sweep.csv";
    file_ = std::fopen(path.c_str(), "wx");  // "x": never replace old results
    if (!file_) throw std::runtime_error("cannot create " + path);
    std::fputs("input,spread,k,seed,num_moduli,relative,componentwise,normwise,"
               "scaling_check\n",
               file_);
  }
  ~Output() {
    if (file_) std::fclose(file_);
  }
  void add(const char* input, double spread, int k, int seed, int num_moduli,
           const ozbench::Errors& e, double scaling_check) {
    std::printf("%-6s %4.1f  k=%-5d seed %d  N=%-2d  relative %.1e  componentwise %.1e"
                "  normwise %.1e  check %.1e\n",
                input, spread, k, seed, num_moduli, e.relative, e.componentwise,
                e.normwise, scaling_check);
    if (!file_) return;
    std::fprintf(file_, "%s,%g,%d,%d,%d,%.6g,%.6g,%.6g,%.6g\n", input, spread, k, seed,
                 num_moduli, e.relative, e.componentwise, e.normwise, scaling_check);
    std::fflush(file_);
  }

 private:
  std::FILE* file_ = nullptr;
};

// Errors of native DGEMM and of every number of moduli for one input and one seed.
void run_case(Output& output, cublasHandle_t handle, ozgemm::Dgemm& gemm, Input input,
              double spread, int k, int seed) {
  constexpr int n = kSize;
  const size_t count = size_t(n) * k;
  const Buffer<double> a(count), b(count), c(size_t(n) * n);
  // Seeds far apart, so that no two matrices share random numbers.
  const uint64_t base = uint64_t(seed) << 44;
  const double phi = input == Input::kPhi ? spread : 0.5;
  fill_phi_kernel<<<blocks_for(count), kThreads>>>(a.get(), count, phi, base);
  fill_phi_kernel<<<blocks_for(count), kThreads>>>(b.get(), count, phi,
                                                   base + (1ull << 42));
  if (input == Input::kGraded) {
    const uint64_t grades = base + (1ull << 43);  // the same for A and B
    grade_kernel<<<blocks_for(count), kThreads>>>(a.get(), count, n, true, int(spread),
                                                  grades);
    grade_kernel<<<blocks_for(count), kThreads>>>(b.get(), count, k, false,
                                                  int(spread), grades);
  }
  const ozbench::ErrorMeasure measure(a.get(), b.get(), n, n, k);
  const char* name = input == Input::kPhi ? "phi" : "graded";

  const double one = 1.0, zero = 0.0;
  OZGEMM_CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, k, &one,
                                  a.get(), n, b.get(), k, &zero, c.get(), n));
  output.add(name, spread, k, seed, 0, measure.errors(c.get()), 0);

  // The backends give identical results, so one of them is enough.
  ozgemm::Options options;
  options.backend = ozgemm::Backend::kFused;
  for (int num_moduli = kMinModuli; num_moduli <= kMaxModuli; ++num_moduli) {
    options.num_moduli = num_moduli;
    // Overwrite the last result, so that a call that does nothing is noticed.
    OZGEMM_CHECK_CUDA(cudaMemset(c.get(), 0xFF, c.size() * sizeof(double)));
    check(gemm.run(n, n, k, one, a.get(), n, b.get(), k, zero, c.get(), n, options));
    if (gemm.used_native()) throw std::runtime_error("native DGEMM was used");
    ozgemm::ScalingCheck scaling;
    check(gemm.scaling_check(&scaling));
    output.add(name, spread, k, seed, num_moduli, measure.errors(c.get()), scaling.error);
  }
}

}  // namespace

int main(int argc, char** argv) try {
  std::vector<int> k_values = {1024, 4096, 16384};
  int seeds = 10, first_seed = 1;
  const ozbench::Options options = ozbench::parse_options(argc, argv);
  for (size_t i = 0; i < options.rest.size(); i += 2) {
    const std::string& name = options.rest[i];
    if (i + 1 == options.rest.size()) {
      throw std::invalid_argument("unknown option or missing value: " + name);
    }
    if (name == "--k-values") {
      k_values = ozbench::parse_int_list(name, options.rest[i + 1]);
    } else if (name == "--seeds") {
      seeds = ozbench::parse_positive_int(name, options.rest[i + 1]);
    } else if (name == "--first-seed") {
      first_seed = ozbench::parse_positive_int(name, options.rest[i + 1]);
    } else {
      throw std::invalid_argument("unknown option: " + name);
    }
  }
  Output output;
  cublasHandle_t handle;
  OZGEMM_CHECK_CUBLAS(cublasCreate(&handle));
  ozgemm::Dgemm gemm;
  for (int k : k_values) {
    for (int seed = first_seed; seed < first_seed + seeds; ++seed) {
      for (double phi : {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0}) {
        run_case(output, handle, gemm, Input::kPhi, phi, k, seed);
      }
      for (double bits : {0.0, 10.0, 20.0, 30.0, 40.0}) {
        run_case(output, handle, gemm, Input::kGraded, bits, k, seed);
      }
    }
  }
  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
