// This library against GEMMul8 and fp64-emu: speed and accuracy.
//
// All libraries run in one process on the same GPU, with the same input memory,
// the same cuBLAS and the same timing code. They run in groups, one library per
// group, and free their workspace afterwards, because at n = 16384 the
// workspaces of all three do not fit into 80 GB together. Every group contains
// native DGEMM, so a drift of the GPU speed between groups would be visible.
//
// Output:
//   compare.csv    time per call, from the harness. The variant names have the
//                  form group/variant.
//   accuracy.csv   error of each variant on sampled entries
//
// Usage: bench_compare [--sizes 1024,2048] [--k-values 256,512]
//                      [--k-sweep-mn 8192] [harness options]
//   --sizes      square products, m = n = k
//   --k-values   inner dimensions at fixed m = n; none by default

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "fp64_emu_adapter.h"
#include "gemmul8.hpp"
#include "gpu_data.h"
#include "harness.h"
#include "ozgemm/check.h"
#include "ozgemm/dgemm.h"

namespace {

using ozbench::Buffer;

// ---- Accuracy ------------------------------------------------------------------

// Compares sampled entries of C = A * B with a reference in twice the working
// precision. The reported number is the largest value of
//     |computed - exact| / (|A| * |B|)
// per entry, where |A| * |B| is the product of the absolute values. It does not
// depend on cancellation in the sums, and native DGEMM is bounded by about
// k * 1.1e-16 in this measure.
class Reference {
 public:
  Reference(const Buffer<double>& a, const Buffer<double>& b, int n, int k)
      : n_(n), exact_(kSamples * kSamples), scale_(kSamples * kSamples) {
    std::vector<double> rows(size_t(kSamples) * k), cols(size_t(kSamples) * k);
    for (int s = 0; s < kSamples; ++s) {
      // A row of a column-major matrix is a strided copy: k pieces of 1 entry.
      OZGEMM_CHECK_CUDA(cudaMemcpy2D(&rows[size_t(s) * k], sizeof(double),
                                     a.get() + index(s), n * sizeof(double),
                                     sizeof(double), k, cudaMemcpyDeviceToHost));
      OZGEMM_CHECK_CUDA(cudaMemcpy(&cols[size_t(s) * k],
                                   b.get() + size_t(index(s)) * k,
                                   k * sizeof(double), cudaMemcpyDeviceToHost));
    }
    for (int i = 0; i < kSamples; ++i) {
      for (int j = 0; j < kSamples; ++j) {
        dot(&rows[size_t(i) * k], &cols[size_t(j) * k], k, i * kSamples + j);
      }
    }
  }

  double error(const Buffer<double>& c) const {
    double worst = 0;
    std::vector<double> column(n_);
    for (int j = 0; j < kSamples; ++j) {
      OZGEMM_CHECK_CUDA(cudaMemcpy(column.data(), c.get() + size_t(index(j)) * n_,
                                   n_ * sizeof(double), cudaMemcpyDeviceToHost));
      for (int i = 0; i < kSamples; ++i) {
        const Sum& e = exact_[i * kSamples + j];
        const double d = std::fabs((column[index(i)] - e.high) - e.low) /
                         scale_[i * kSamples + j];
        ozbench::keep_largest(worst, d);
      }
    }
    return worst;
  }

 private:
  static constexpr int kSamples = 16;  // rows and columns, so 256 entries
  struct Sum {
    double high, low;
  };

  // Sample positions spread over the whole range, including both ends.
  int index(int s) const { return int(int64_t(s) * (n_ - 1) / (kSamples - 1)); }

  // Compensated dot product (Ogita, Rump, Oishi: Dot2). The rounding error of
  // every product and sum is computed exactly and added up separately.
  void dot(const double* x, const double* y, int k, int entry) {
    double high = 0, low = 0, absolute = 0;
    for (int p = 0; p < k; ++p) {
      const double product = x[p] * y[p];
      const double product_error = std::fma(x[p], y[p], -product);
      const double sum = high + product;
      const double t = sum - high;
      const double sum_error = (high - (sum - t)) + (product - t);
      high = sum;
      low += product_error + sum_error;
      absolute += std::fabs(product);
    }
    exact_[entry] = {high, low};
    scale_[entry] = absolute;
  }

  int n_;
  std::vector<Sum> exact_;
  std::vector<double> scale_;
};

// Writes accuracy.csv into the result directory, or nothing if there is none.
class AccuracyFile {
 public:
  AccuracyFile() {
    const char* dir = std::getenv("OZGEMM_RESULT_DIR");
    if (!dir) return;
    const std::string path = std::string(dir) + "/accuracy.csv";
    file_ = std::fopen(path.c_str(), "wx");  // "x": never replace old results
    if (!file_) throw std::runtime_error("cannot create " + path);
    std::fputs("variant,n,k,num_moduli,max_error\n", file_);
  }
  ~AccuracyFile() {
    if (file_) std::fclose(file_);
  }
  void add(const ozbench::Case& c, double error) {
    std::printf("  %-32s N=%-2d largest error %.2e\n", c.variant.c_str(),
                c.num_moduli, error);
    // All settings used here keep at least about 47 bits per entry.
    if (!(error < 1e-12)) throw std::runtime_error("wrong result: " + c.variant);
    if (!file_) return;
    std::fprintf(file_, "%s,%lld,%lld,%d,%.6g\n", c.variant.c_str(), (long long)c.n,
                 (long long)c.k, c.num_moduli, error);
    std::fflush(file_);
  }

 private:
  std::FILE* file_ = nullptr;
};

// ---- Input ---------------------------------------------------------------------

// A stored by rows, for the variants that get it transposed beforehand.
__global__ void transpose_kernel(const double* in, double* out, int rows, int cols) {
  // One thread per row and a loop over the columns.
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows) return;
  for (int j = 0; j < cols; ++j) out[size_t(i) * cols + j] = in[size_t(j) * rows + i];
}

// ---- Benchmark -----------------------------------------------------------------

struct Problem {
  int n, k;  // A is n x k, B is k x n
  const Buffer<double>&a, &b;
  Buffer<double>& c;
  const Reference& reference;
};

// The part of the description that differs between variants. run_group() adds the
// group name, the shape and the amount of work.
ozbench::Case named(const std::string& name, int num_moduli = 0) {
  ozbench::Case c;
  c.variant = name;
  c.num_moduli = num_moduli;
  return c;
}

// Times the variants together with native DGEMM, then checks every result.
void run_group(ozbench::Harness& bench, AccuracyFile& accuracy, cublasHandle_t handle,
               const Problem& p, const std::string& group,
               std::vector<ozbench::Variant> variants) {
  const double one = 1.0, zero = 0.0;
  variants.insert(variants.begin(),
                  {named("native"), [&] {
                     OZGEMM_CHECK_CUBLAS(cublasDgemm(
                         handle, CUBLAS_OP_N, CUBLAS_OP_N, p.n, p.n, p.k, &one,
                         p.a.get(), p.n, p.b.get(), p.k, &zero, p.c.get(), p.n));
                   }});
  for (ozbench::Variant& v : variants) {
    v.info.variant = group + "/" + v.info.variant;
    v.info.m = v.info.n = p.n;
    v.info.k = p.k;
    v.info.work = 2.0 * p.n * p.n * p.k;
    v.info.unit = "TFLOPS";
  }
  bench.compare(variants);
  for (const ozbench::Variant& v : variants) {
    // Overwrite the last result, so that a call that does nothing is noticed.
    OZGEMM_CHECK_CUDA(cudaMemset(p.c.get(), 0xFF, p.c.size() * sizeof(double)));
    v.call();
    OZGEMM_CHECK_CUDA(cudaDeviceSynchronize());
    accuracy.add(v.info, p.reference.error(p.c));
  }
}

void run_own(ozbench::Harness& bench, AccuracyFile& accuracy, cublasHandle_t handle,
             const Problem& p) {
  ozgemm::Dgemm gemm;
  std::vector<ozbench::Variant> variants;
  auto add = [&](ozgemm::Backend backend, int num_moduli) {
    ozgemm::Options options;
    options.backend = backend;
    options.num_moduli = num_moduli;
    options.check_scaling = false;  // the other libraries have no such check
    variants.push_back(
        {named(ozgemm::backend_name(backend), num_moduli), [&, options] {
           const ozgemm::Status s =
               gemm.run(p.n, p.n, p.k, 1.0, p.a.get(), p.n, p.b.get(), p.k, 0.0,
                        p.c.get(), p.n, options);
           if (s != ozgemm::Status::kSuccess) {
             throw std::runtime_error(ozgemm::status_text(s));
           }
         }});
  };
  // Native DGEMM with a large cuBLAS workspace, to make sure that the default
  // handle is not a weak opponent.
  const ozbench::HandleWithWorkspace large(256);  // MiB
  variants.push_back({named("native-256MiB"), [&] {
                        const double one = 1.0, zero = 0.0;
                        OZGEMM_CHECK_CUBLAS(cublasDgemm(
                            large.get(), CUBLAS_OP_N, CUBLAS_OP_N, p.n, p.n, p.k,
                            &one, p.a.get(), p.n, p.b.get(), p.k, &zero, p.c.get(),
                            p.n));
                      }});
  add(ozgemm::Backend::kCublas, 16);
  add(ozgemm::Backend::kUnfused, 16);
  for (int num_moduli : {14, 15, 16}) add(ozgemm::Backend::kFused, num_moduli);
  run_group(bench, accuracy, handle, p, "ozgemm", std::move(variants));
}

void run_gemmul8(ozbench::Harness& bench, AccuracyFile& accuracy,
                 cublasHandle_t native_handle, const Problem& p) {
  // The authors recommend a cuBLAS workspace of 32 MiB. The library gets its own
  // handle, so that native DGEMM keeps the same settings in every group.
  const ozbench::HandleWithWorkspace handle(32);

  // With work = nullptr the library only returns the size of its workspace.
  auto call = [&](int num_moduli, bool fast, void* work) {
    const double one = 1.0, zero = 0.0;
    return gemmul8::gemm<gemmul8::Backend::INT8>(
        handle.get(), CUBLAS_OP_N, CUBLAS_OP_N, size_t(p.n), size_t(p.n),
        size_t(p.k), &one, p.a.get(), size_t(p.n), p.b.get(), size_t(p.k), &zero,
        p.c.get(), size_t(p.n), num_moduli, fast, work);
  };
  // "fast" is the scaling mode that the authors recommend for most cases, with 14
  // or 15 moduli. "accurate" is their other scaling method.
  struct Setting {
    int num_moduli;
    bool fast;
  };
  const std::vector<Setting> settings = {
      {14, true}, {15, true}, {16, true}, {16, false}};
  double bytes = 0;
  for (const Setting& s : settings) {
    bytes = std::max(bytes, call(s.num_moduli, s.fast, nullptr).at(0));
  }
  const Buffer<char> work(static_cast<size_t>(bytes));  // shared by all settings
  std::vector<ozbench::Variant> variants;
  for (const Setting& s : settings) {
    variants.push_back({named(s.fast ? "fast" : "accurate", s.num_moduli),
                        [&, s] { call(s.num_moduli, s.fast, work.get()); }});
  }
  run_group(bench, accuracy, native_handle, p, "gemmul8", std::move(variants));
}

void run_fp64_emu(ozbench::Harness& bench, AccuracyFile& accuracy,
                  cublasHandle_t handle, const Problem& p) {
  using fp64emu::Layout;
  using fp64emu::Path;
  {
    Buffer<double> a_transposed(p.a.size());
    transpose_kernel<<<ozbench::blocks_for(p.n), ozbench::kThreads>>>(
        p.a.get(), a_transposed.get(), p.n, p.k);
    OZGEMM_CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<ozbench::Variant> variants;
    auto add = [&](const char* name, Path path, Layout layout, int num_moduli) {
      const fp64emu::Call call{path, layout, num_moduli};
      const double* a = layout == Layout::kStandard ? p.a.get() : a_transposed.get();
      variants.push_back({named(name, num_moduli), [&p, call, a] {
                            fp64emu::dgemm(call, p.n, p.n, p.k, a, p.b.get(),
                                           p.c.get());
                          }});
    };
    add("fused", Path::kFused, Layout::kStandard, 16);
    // For n = k = 12288, 14336 and 16384 the cuBLAS path stops with an illegal
    // memory access when A is not transposed; 8192 works. The same happens from
    // the library's own Python interface at the version used here. The automatic
    // mode tries this path as well.
    if (p.n <= 8192 && p.k <= 8192) {
      add("cublas", Path::kCublas, Layout::kStandard, 16);
      add("auto", Path::kAuto, Layout::kStandard, 16);
    }
    // As in the library's published benchmark: transposed beforehand, with the
    // default number of moduli and one less.
    add("fused-transposed", Path::kFused, Layout::kTransposed, 16);
    add("cublas-transposed", Path::kCublas, Layout::kTransposed, 16);
    add("auto-transposed", Path::kAuto, Layout::kTransposed, 16);
    add("auto-transposed", Path::kAuto, Layout::kTransposed, 15);
    run_group(bench, accuracy, handle, p, "fp64emu", std::move(variants));
  }
  fp64emu::release_memory();
}

void run_shape(ozbench::Harness& bench, AccuracyFile& accuracy, cublasHandle_t handle,
               int n, int k) {
  const Buffer<double> a(size_t(n) * k), b(size_t(n) * k);
  Buffer<double> c(size_t(n) * n);
  ozbench::fill_random(a, 1);
  ozbench::fill_random(b, 2);
  const Reference reference(a, b, n, k);
  const Problem p{n, k, a, b, c, reference};
  run_own(bench, accuracy, handle, p);
  run_gemmul8(bench, accuracy, handle, p);
  run_fp64_emu(bench, accuracy, handle, p);
}

// PyTorch brings its own cuBLAS. Print the file that is really in use, and stop
// if there are two, because the comparison would then not be fair.
void check_single_cublas() {
  std::ifstream maps("/proc/self/maps");
  std::string found;
  for (std::string line; std::getline(maps, line);) {
    if (line.find("/libcublas.so") == std::string::npos) continue;
    const std::string path = line.substr(line.find('/'));
    if (!found.empty() && path != found) {
      throw std::runtime_error("two cuBLAS libraries loaded: " + found + ", " + path);
    }
    found = path;
  }
  std::printf("cuBLAS     %s\n", found.c_str());
}

}  // namespace

int main(int argc, char** argv) try {
  std::vector<int> sizes = {1024, 2048, 4096, 8192, 16384}, k_values;
  int sweep_mn = 8192;
  const ozbench::Options options = ozbench::parse_options(argc, argv);
  for (size_t i = 0; i < options.rest.size(); i += 2) {
    const std::string& name = options.rest[i];
    if (i + 1 == options.rest.size()) {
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
  // The commits are set by CMake from the source trees that were compiled.
  std::printf("GEMMul8    %s\nfp64-emu   %s, PyTorch %s\n", OZGEMM_GEMMUL8_COMMIT,
              OZGEMM_FP64_EMU_COMMIT, fp64emu::torch_version().c_str());
  check_single_cublas();

  ozbench::Harness bench("compare", options);
  AccuracyFile accuracy;
  cublasHandle_t handle;
  OZGEMM_CHECK_CUBLAS(cublasCreate(&handle));
  for (int n : sizes) run_shape(bench, accuracy, handle, n, n);
  for (int k : k_values) run_shape(bench, accuracy, handle, sweep_mn, k);
  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
