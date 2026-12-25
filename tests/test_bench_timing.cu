// Checks the harness against kernels whose duration is known.
//
// A kernel waits for a fixed time on the GPU's own clock. If the harness forgot
// to wait for the GPU, the result would be far too small. If setup or warm-up
// calls were counted, it would be too large.

#include <cuda_runtime.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#include "harness.h"

namespace {

// Wait for `ns` nanoseconds, measured with the GPU's global timer.
__global__ void wait_kernel(unsigned long long ns) {
  unsigned long long start, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - start < ns);
}

__global__ void empty_kernel() {}

int failures = 0;

#define EXPECT(cond)                                      \
  do {                                                    \
    if (!(cond)) {                                        \
      ++failures;                                         \
      std::printf("line %d: %s\n", __LINE__, #cond);      \
    }                                                     \
  } while (0)

}  // namespace

int main() {
  const std::string csv =
      (std::filesystem::temp_directory_path() /
       ("ozgemm_timing_" + std::to_string(std::random_device{}()) + ".csv"))
          .string();

  ozbench::Options options;
  options.warmup_seconds = 0.05;
  options.min_seconds = 0.05;
  options.csv = csv;
  {
    ozbench::Harness bench("timing", options);

    int calls = 0;
    const auto r = bench.compare({
        {{"wait-2ms", 1, 1, 1, 0, 2e9, "T/s"},
         [&] { ++calls; wait_kernel<<<1, 1>>>(2'000'000); }},
        {{"wait-5ms", 1, 1, 1, 0, 5e9, "T/s"}, [] { wait_kernel<<<1, 1>>>(5'000'000); }},
    });
    // Measured on its own: next to the slow kernels it would take thousands of
    // rounds to collect the minimum measuring time.
    const auto empty = bench.measure({"empty", 1, 1, 1, 0, 0, "-"},
                                     [] { empty_kernel<<<1, 1>>>(); });

    // The measured time cannot be shorter than the wait. The upper limit allows
    // 0.2 ms for launch, synchronisation and timer resolution.
    EXPECT(r[0].seconds.median > 1.99e-3 && r[0].seconds.median < 2.2e-3);
    EXPECT(r[1].seconds.median > 4.99e-3 && r[1].seconds.median < 5.2e-3);
    EXPECT(empty.seconds.median < 0.2e-3);

    // Rate = work / median / 1e12: 2e9 in 2 ms is about 1.
    EXPECT(r[0].rate > 0.9 && r[0].rate <= 1.01);

    // All variants get equally many repetitions, and warm-up is not counted.
    EXPECT(r[0].seconds.reps == r[1].seconds.reps);
    EXPECT(r[0].seconds.reps >= 10);
    EXPECT(static_cast<size_t>(calls) > r[0].seconds.reps);
    EXPECT(r[0].min_sm_clock > 0);
  }

  // One header line and one line per variant.
  {
    std::ifstream in(csv);
    std::string line;
    size_t lines = 0, commas = 0;
    while (std::getline(in, line)) {
      const size_t c = std::count(line.begin(), line.end(), ',');
      if (lines == 0) commas = c;
      EXPECT(c == commas);  // no field contains a comma here
      ++lines;
    }
    EXPECT(lines == 4);
  }
  std::filesystem::remove(csv);

  std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
