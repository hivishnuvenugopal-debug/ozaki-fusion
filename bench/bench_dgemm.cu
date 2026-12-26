// Emulated DGEMM against native DGEMM, and where the emulation spends its time.
//
// Output:
//   dgemm.csv    total time per call, from the harness, without profiling
//   phases.csv   median GPU time of each phase, from separate profiled calls,
//                next to the total time without profiling
// The two are measured independently. If the phases add up to the total, no
// significant cost has been missed and the profiling does not disturb the run.
//
// Usage: bench_dgemm [--sizes 1024,2048] [--k-values 256,512] [--k-sweep-mn 8192]
//                    [--moduli 14,16] [--backends cublas,unfused,fused]
//                    [harness options]
//   --backends   names of the backends. With "-each" added, for example "fused-each",
//                every modulus has its own launch. With "@<name>" added at the end, for
//                example "fused@128x128x64-p5-s8", that kernel variant is used for all
//                shapes instead of the fastest one.
//   --sizes      square products, m = n = k
//   --k-values   inner dimensions at fixed m = n; none by default

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "gpu_data.h"
#include "harness.h"
#include "ozgemm/check.h"
#include "ozgemm/dgemm.h"
#include "ozgemm/kernel_variants.h"

namespace {

using ozbench::Buffer;

void check(ozgemm::Status s) {
  if (s != ozgemm::Status::kSuccess) {
    std::fprintf(stderr, "emulated DGEMM failed: %s\n", ozgemm::status_text(s));
    std::exit(1);
  }
}

double median_of(std::vector<double> v) {
  return ozbench::summarize(std::move(v)).median;
}

// Writes phases.csv into the result directory, or nothing if there is none.
class PhaseFile {
 public:
  PhaseFile() {
    const char* dir = std::getenv("OZGEMM_RESULT_DIR");
    if (!dir) return;
    const std::string path = std::string(dir) + "/phases.csv";
    file_ = std::fopen(path.c_str(), "wx");  // "x": never replace old results
    if (!file_) throw std::runtime_error("cannot create " + path);
    std::fputs("backend,n,k,num_moduli,scale_s,residues_s,gemm_s,reduce_s,crt_s,"
               "events_total_s,unprofiled_total_s\n", file_);
  }
  ~PhaseFile() {
    if (file_) std::fclose(file_);
  }
  void add(const std::string& backend, int n, int k, int num_moduli,
           const ozgemm::PhaseTimes& t, double total) {
    if (!file_) return;
    std::fprintf(file_, "%s,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                 backend.c_str(), n, k, num_moduli, t.scale, t.residues,
                 t.gemm, t.reduce, t.crt, t.total, total);
    std::fflush(file_);
  }

 private:
  std::FILE* file_ = nullptr;
};

// Largest difference in 8 columns spread over the matrix, relative to the
// largest entry. A coarse check that large runs compute the right thing; the
// bit-exact tests use small matrices.
double column_difference(const Buffer<double>& x, const Buffer<double>& y, int n) {
  std::vector<double> a(n), b(n);
  double difference = 0, largest = 0;
  for (int c = 0; c < 8; ++c) {
    const size_t offset = size_t(c) * (n - 1) / 7 * n;
    OZGEMM_CHECK_CUDA(cudaMemcpy(a.data(), x.get() + offset, n * sizeof(double),
                                 cudaMemcpyDeviceToHost));
    OZGEMM_CHECK_CUDA(cudaMemcpy(b.data(), y.get() + offset, n * sizeof(double),
                                 cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      // Written so that NaN is not lost, as it would be in a plain maximum.
      const double d = std::fabs(a[i] - b[i]);
      if (!(d <= difference)) difference = d;
      largest = std::max(largest, std::fabs(b[i]));
    }
  }
  return difference / largest;
}

ozgemm::PhaseTimes profile(const std::function<void()>& call, ozgemm::Dgemm& gemm) {
  using Times = ozgemm::PhaseTimes;
  std::vector<Times> runs(10);
  for (Times& t : runs) {
    call();
    check(gemm.phase_times(&t));
  }
  auto median = [&](double Times::*phase) {
    std::vector<double> v;
    for (const Times& t : runs) v.push_back(t.*phase);
    return median_of(v);
  };
  Times m;
  for (auto phase : {&Times::scale, &Times::residues, &Times::gemm, &Times::reduce,
                     &Times::crt, &Times::total}) {
    m.*phase = median(phase);
  }
  return m;
}

// One emulated variant.
struct Setting {
  std::string name;  // as given on the command line
  ozgemm::Backend backend;
  bool single_launch;
  int kernel_variant;
  int num_moduli;
};

// A (n x k) times B (k x n).
void run_shape(ozbench::Harness& bench, PhaseFile& phases, cublasHandle_t handle,
               ozgemm::Dgemm& gemm, int n, int k,
               const std::vector<Setting>& settings) {
  const size_t count = size_t(n) * n, count_in = size_t(n) * k;
  Buffer<double> a(count_in), b(count_in), c(count), reference(count);
  ozbench::fill_random(a, 1);
  ozbench::fill_random(b, 2);
  const double one = 1.0, zero = 0.0, work = 2.0 * n * n * k;

  auto emulated = [&](const Setting& s, bool profiled) {
    ozgemm::Options options;
    options.backend = s.backend;
    options.single_launch = s.single_launch;
    options.kernel_variant = s.kernel_variant;
    options.num_moduli = s.num_moduli;
    options.profile = profiled;
    check(gemm.run(n, n, k, one, a.get(), n, b.get(), k, zero, c.get(), n, options));
  };

  std::vector<ozbench::Variant> variants = {
      {{"native", n, n, k, 0, work, "TFLOPS"}, [&] {
         OZGEMM_CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, k,
                                         &one, a.get(), n, b.get(), k, &zero,
                                         reference.get(), n));
       }}};
  for (const Setting& s : settings) {
    variants.push_back({{"oz2-" + s.name, n, n, k, s.num_moduli, work, "TFLOPS"},
                        [&, s] { emulated(s, false); }});
  }
  const std::vector<ozbench::Result> results = bench.compare(variants);

  for (size_t i = 0; i < settings.size(); ++i) {
    const ozgemm::PhaseTimes t =
        profile([&] { emulated(settings[i], true); }, gemm);
    const double total = results[i + 1].seconds.median;
    phases.add(settings[i].name, n, k, settings[i].num_moduli, t, total);
    const double sum = t.scale + t.residues + t.gemm + t.reduce + t.crt;
    std::printf("  %-12s N=%-2d ms: scale %.3f  residues %.3f  gemm %.3f  reduce %.3f  "
                "crt %.3f  sum %.3f = %.1f%% of total\n",
                settings[i].name.c_str(), settings[i].num_moduli,
                t.scale * 1e3, t.residues * 1e3, t.gemm * 1e3,
                t.reduce * 1e3, t.crt * 1e3, sum * 1e3, 100 * sum / total);
    const double difference = column_difference(c, reference, n);
    std::printf("       largest difference from native: %.1e\n", difference);
    // 14 moduli keep 47 bits per entry in the worst case studied here, so even
    // the least accurate setting must be far below this limit.
    if (!(difference < 1e-11)) throw std::runtime_error("wrong result");
  }
}

// Every backend in the comma-separated list with every number of moduli.
std::vector<Setting> parse_settings(const std::string& backends,
                                    const std::vector<int>& moduli) {
  std::vector<Setting> settings;
  std::stringstream list(backends);
  for (std::string name; std::getline(list, name, ',');) {
    const size_t at = name.find('@');
    const std::string backend = name.substr(0, at);
    int variant = ozgemm::Options::kAutomaticVariant;
    if (at != std::string::npos) {
      variant = 0;
      while (variant < ozgemm::kNumKernelVariants &&
             name.substr(at + 1) != ozgemm::kKernelVariants[variant].name) {
        ++variant;
      }
    }
    bool known = false;
    for (auto b : {ozgemm::Backend::kCublas, ozgemm::Backend::kUnfused,
                   ozgemm::Backend::kFused}) {
      const std::string single = ozgemm::backend_name(b);
      if (backend != single && backend != single + "-each") continue;
      known = variant < ozgemm::kNumKernelVariants;
      for (int q : moduli) {
        settings.push_back({name, b, backend == single, variant, q});
      }
    }
    if (!known) {
      throw std::invalid_argument("unknown backend or kernel variant: " + name);
    }
  }
  return settings;
}

}  // namespace

int main(int argc, char** argv) try {
  std::vector<int> sizes = {1024, 2048, 4096, 8192, 16384};
  std::vector<int> moduli = {14, 15, 16}, k_values;
  int sweep_mn = 8192;
  std::string backends = "cublas,unfused,fused";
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
    } else if (name == "--moduli") {
      moduli = ozbench::parse_int_list(name, value);
    } else if (name == "--backends") {
      backends = value;
    } else {
      throw std::invalid_argument("unknown option: " + name);
    }
  }
  const std::vector<Setting> settings = parse_settings(backends, moduli);
  ozbench::Harness bench("dgemm", options);
  PhaseFile phases;
  cublasHandle_t handle;
  OZGEMM_CHECK_CUBLAS(cublasCreate(&handle));
  ozgemm::Dgemm gemm;
  for (int n : sizes) run_shape(bench, phases, handle, gemm, n, n, settings);
  for (int k : k_values) {
    run_shape(bench, phases, handle, gemm, sweep_mn, k, settings);
  }
  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
