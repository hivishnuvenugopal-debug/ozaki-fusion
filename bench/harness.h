// Benchmark harness: time GPU operations and write one CSV row per result.
//
// How a measurement works:
//  * Time is wall-clock time from the call until the GPU is idle again. This is
//    what a user of the library waits for, and it includes launch overhead.
//  * Variants to be compared are measured in turns (A B, B A, A B, ...), not
//    one after the other. Slow drifts of clock speed and temperature then affect
//    all of them equally.
//  * The clock speed and the throttle reasons are read after every repetition
//    and stored with the result, so that a slowed-down run can be recognised.
//
// Example:
//   ozbench::Harness bench("dgemm", options);
//   bench.compare({{{"native", n, n, n, 0, 2.0 * n * n * n, "TFLOPS"},
//                   [&] { call_that_starts_gpu_work(); }}});
#pragma once

#include <cuda_runtime.h>
#include <nvml.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "bench_util.h"
#include "ozgemm/check.h"

namespace ozbench {

// What is being measured. The fields become CSV columns.
struct Case {
  std::string variant;     // for example "native", "cublas" or "fused"
  int64_t m = 0, n = 0, k = 0;
  int num_moduli = 0;      // 0 if the operation does not use moduli
  double work = 0;         // operations or bytes per call
  std::string unit;        // unit of work / time / 1e12: "TFLOPS", "TOPS", "TB/s"
};

// One way of computing something, with the function that is timed.
struct Variant {
  Case info;
  // Starts the GPU work. It may return before the work is finished, because the
  // harness waits. It must not include setup or checks.
  std::function<void()> call;
};

// What was measured for a variant; becomes one CSV row.
struct Result {
  Case info;
  Stats seconds;
  double rate = 0;              // from the median time, in units of 1e12 per second
  unsigned min_sm_clock = 0;    // MHz, lowest value seen right after a call
  unsigned long long throttle = 0;  // NVML reasons seen in any repetition
};

// Reads clock speed and throttle state through NVML.
class GpuMonitor {
 public:
  GpuMonitor() {
    check(nvmlInit_v2(), "nvmlInit");
    // CUDA and NVML may number GPUs differently, and Slurm hides GPUs from CUDA.
    // The PCI address identifies the same device in both.
    int device = 0;
    char bus_id[32];
    OZGEMM_CHECK_CUDA(cudaGetDevice(&device));
    OZGEMM_CHECK_CUDA(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device));
    check(nvmlDeviceGetHandleByPciBusId_v2(bus_id, &handle_), "find device");
  }
  ~GpuMonitor() { nvmlShutdown(); }
  GpuMonitor(const GpuMonitor&) = delete;
  GpuMonitor& operator=(const GpuMonitor&) = delete;

  unsigned sm_clock() const {
    unsigned mhz = 0;
    check(nvmlDeviceGetClockInfo(handle_, NVML_CLOCK_SM, &mhz), "read clock");
    return mhz;
  }

  // Reasons that mean "slower than it could be". Being idle is not one of them:
  // the GPU is always about to become idle when this is read.
  unsigned long long throttle_reasons() const {
    unsigned long long reasons = 0;
    check(nvmlDeviceGetCurrentClocksEventReasons(handle_, &reasons),
          "read throttle reasons");
    return reasons & ~static_cast<unsigned long long>(
                         nvmlClocksEventReasonGpuIdle);
  }

 private:
  static void check(nvmlReturn_t status, const char* what) {
    if (status != NVML_SUCCESS) {
      std::fprintf(stderr, "NVML: %s failed: %s\n", what, nvmlErrorString(status));
      std::exit(1);
    }
  }
  nvmlDevice_t handle_{};
};

// Short names for the throttle bits, for terminal output.
inline std::string throttle_text(unsigned long long r) {
  std::string s;
  auto add = [&](unsigned long long bit, const char* name) {
    if (r & bit) s += (s.empty() ? "" : "+") + std::string(name);
    r &= ~bit;
  };
  add(nvmlClocksEventReasonSwPowerCap, "power");
  add(nvmlClocksThrottleReasonHwSlowdown, "hw");
  add(nvmlClocksEventReasonSwThermalSlowdown, "thermal");
  add(nvmlClocksThrottleReasonHwThermalSlowdown, "hw-thermal");
  add(nvmlClocksThrottleReasonHwPowerBrakeSlowdown, "power-brake");
  add(nvmlClocksEventReasonApplicationsClocksSetting, "app-clocks");
  if (r) s += (s.empty() ? "" : "+") + std::string("other");
  return s.empty() ? "none" : s;
}

class Harness {
 public:
  Harness(std::string benchmark, const Options& options)
      : name_(std::move(benchmark)), options_(options) {
    OZGEMM_CHECK_CUDA(cudaGetDeviceProperties(&gpu_, 0));
    OZGEMM_CHECK_CUDA(cudaRuntimeGetVersion(&cuda_version_));
    open_csv();
  }
  ~Harness() {
    if (csv_) std::fclose(csv_);
  }
  Harness(const Harness&) = delete;
  Harness& operator=(const Harness&) = delete;

  // Measure variants in turns. All get the same number of repetitions.
  std::vector<Result> compare(const std::vector<Variant>& variants) {
    for (const Variant& v : variants) warm_up(v);

    std::vector<std::vector<double>> samples(variants.size());
    std::vector<Result> results(variants.size());
    std::vector<double> total(variants.size(), 0.0);
    for (Result& r : results) {
      r.min_sm_clock = std::numeric_limits<unsigned>::max();
    }

    for (int rep = 0; rep < options_.max_reps; ++rep) {
      // Every variant must reach the minimum time, not only the slowest one.
      const double least = *std::min_element(total.begin(), total.end());
      if (rep >= options_.min_reps && least >= options_.min_seconds) break;

      for (size_t i = 0; i < variants.size(); ++i) {
        // Reverse the order in every second round, so that no variant always
        // runs first or always follows the same neighbour.
        const size_t v = rep % 2 ? variants.size() - 1 - i : i;
        const double t = time_once(variants[v]);
        samples[v].push_back(t);
        total[v] += t;
        results[v].min_sm_clock =
            std::min(results[v].min_sm_clock, monitor_.sm_clock());
        results[v].throttle |= monitor_.throttle_reasons();
      }
    }

    for (size_t v = 0; v < variants.size(); ++v) {
      Result& r = results[v];
      r.info = variants[v].info;
      r.seconds = summarize(samples[v]);
      r.rate = r.info.work / r.seconds.median / 1e12;
      report(r);
    }
    return results;
  }

  Result measure(const Case& info, std::function<void()> call) {
    return compare({{info, std::move(call)}}).front();
  }

 private:
  static double time_once(const Variant& v) {
    using clock = std::chrono::steady_clock;
    OZGEMM_CHECK_CUDA(cudaDeviceSynchronize());  // start with an idle GPU
    const auto begin = clock::now();
    v.call();
    OZGEMM_CHECK_CUDA(cudaDeviceSynchronize());  // also reports kernel errors
    return std::chrono::duration<double>(clock::now() - begin).count();
  }

  // At least two calls: the first one may allocate or load code.
  void warm_up(const Variant& v) const {
    double spent = time_once(v);
    do {
      spent += time_once(v);
    } while (spent < options_.warmup_seconds);
  }

  void open_csv() {
    std::string path = options_.csv;
    const char* dir = std::getenv("OZGEMM_RESULT_DIR");
    if (path.empty() && dir) path = std::string(dir) + "/" + name_ + ".csv";
    if (path.empty()) return;
    // Never replace earlier results.
    if (std::filesystem::exists(path)) {
      std::fprintf(stderr, "%s already exists; choose another --csv\n", path.c_str());
      std::exit(1);
    }
    csv_ = std::fopen(path.c_str(), "w");
    if (!csv_) {
      std::fprintf(stderr, "cannot write %s\n", path.c_str());
      std::exit(1);
    }
    write({"benchmark", "variant", "m", "n", "k", "num_moduli", "rate", "unit",
           "median_s", "min_s", "q25_s", "q75_s", "max_s", "spread", "reps",
           "min_sm_clock_mhz", "throttle", "gpu", "gpu_mem_gib", "cuda", "source",
           "job"});
  }

  void write(const std::vector<std::string>& fields) {
    const std::string row = csv_row(fields);
    // Flush every row, so that results survive if the job hits its time limit.
    if (std::fputs(row.c_str(), csv_) < 0 || std::fflush(csv_) != 0) {
      std::fprintf(stderr, "writing the CSV file failed\n");
      std::exit(1);
    }
  }

  void report(const Result& r) {
    const Case& c = r.info;
    std::printf("%-10s %-14s m=%-6lld n=%-6lld k=%-6lld N=%-2d %10.4g %-6s "
                "%10.4f ms  spread %4.1f%%  reps %-4zu %u MHz  throttle: %s\n",
                name_.c_str(), c.variant.c_str(), (long long)c.m, (long long)c.n,
                (long long)c.k, c.num_moduli, r.rate, c.unit.c_str(),
                r.seconds.median * 1e3, r.seconds.spread() * 100, r.seconds.reps,
                r.min_sm_clock, throttle_text(r.throttle).c_str());
    std::fflush(stdout);
    if (!csv_) return;

    auto num = [](double v) {
      char s[32];
      std::snprintf(s, sizeof(s), "%.9g", v);
      return std::string(s);
    };
    auto env = [](const char* key) {
      const char* v = std::getenv(key);
      return std::string(v ? v : "unknown");
    };
    write({name_, c.variant, std::to_string(c.m), std::to_string(c.n),
           std::to_string(c.k), std::to_string(c.num_moduli), num(r.rate), c.unit,
           num(r.seconds.median), num(r.seconds.min), num(r.seconds.q25),
           num(r.seconds.q75), num(r.seconds.max), num(r.seconds.spread()),
           std::to_string(r.seconds.reps), std::to_string(r.min_sm_clock),
           throttle_text(r.throttle), gpu_.name,
           num(static_cast<double>(gpu_.totalGlobalMem) / 1073741824.0),
           std::to_string(cuda_version_), env("OZGEMM_SOURCE"),
           env("SLURM_JOB_ID")});
  }

  std::string name_;
  Options options_;
  cudaDeviceProp gpu_{};
  int cuda_version_ = 0;
  GpuMonitor monitor_;
  std::FILE* csv_ = nullptr;
};

}  // namespace ozbench
