// Every kernel variant on many shapes: from INT8 residues to the UINT8 residues of
// the product, for all moduli in one launch. tools/tune_kernels.py selects the fastest
// variant for each shape from the output.
//
// Names in the output, for each variant:
//   fused:<variant>     the kernel with the reduction inside
//   unfused:<variant>   the kernel with INT32 output, then the reduction kernel
//
// Usage: bench_variants [--sizes 1024,2048] [--k-values 256,1024] [harness options]
//   Every size m = n is combined with every k, and with k = n.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <set>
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

constexpr int kNumModuli = 16;  // the default of the library

void require(bool started) {
  if (started) return;
  std::fprintf(stderr, "a CUTLASS kernel could not be started\n");
  std::exit(1);
}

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

void bench_shape(ozbench::Harness& bench, int n, int k) {
  const ozgemm::CrtTable& table = *ozgemm::find_crt_table(kNumModuli);
  const int64_t in = int64_t(n) * k, out = int64_t(n) * n;
  Buffer<int8_t> a(kNumModuli * in), b(kNumModuli * in);
  Buffer<int32_t> p(kNumModuli * out);
  Buffer<uint8_t> r(kNumModuli * out), expected(kNumModuli * out);
  ozbench::fill_random(a, 3);
  ozbench::fill_random(b, 4);
  const ozgemm::ProductBatch batch{kNumModuli, n,  n, k,   a.get(), in,
                                   b.get(),    in, k, out, n};

  auto fused = [&](int v) {
    require(ozgemm::launch_fused(v, batch, r.get(), table, 0));
  };
  auto unfused = [&](int v) {
    require(ozgemm::launch_unfused(v, batch, p.get()));
    ozgemm::launch_reduce(p.get(), r.get(), out, kNumModuli, table, 0);
  };

  // A variant that computed something wrong could look fast. The tests prove the
  // variants exact on smaller shapes; here all must agree on the shape that is timed.
  Buffer<unsigned long long> total(1);
  OZGEMM_CHECK_CUDA(cudaMemset(total.get(), 0, sizeof(unsigned long long)));
  unfused(0);
  OZGEMM_CHECK_CUDA(cudaMemcpy(expected.get(), r.get(), r.size(),
                               cudaMemcpyDeviceToDevice));
  for (int v = 0; v < 2 * ozgemm::kNumKernelVariants; ++v) {
    // Clear the output, so a variant that writes nothing cannot pass.
    OZGEMM_CHECK_CUDA(cudaMemset(r.get(), 0xFF, r.size()));
    v % 2 ? unfused(v / 2) : fused(v / 2);
    count_different_kernel<<<blocks_for(r.size()), kThreads>>>(
        expected.get(), r.get(), r.size(), total.get());
  }
  unsigned long long different = 0;
  OZGEMM_CHECK_CUDA(cudaMemcpy(&different, total.get(), sizeof(different),
                               cudaMemcpyDeviceToHost));
  if (different) throw std::runtime_error("the variants disagree");

  const double ops = 2.0 * n * n * k * kNumModuli;
  std::vector<ozbench::Variant> variants;
  for (int v = 0; v < ozgemm::kNumKernelVariants; ++v) {
    const std::string name = ozgemm::kKernelVariants[v].name;
    variants.push_back({{"fused:" + name, n, n, k, kNumModuli, ops, "TOPS"},
                        [&, v] { fused(v); }});
    variants.push_back({{"unfused:" + name, n, n, k, kNumModuli, ops, "TOPS"},
                        [&, v] { unfused(v); }});
  }
  bench.compare(variants);
}

}  // namespace

int main(int argc, char** argv) try {
  std::vector<int> sizes = {512, 1024, 2048, 4096, 8192, 16384};
  std::vector<int> k_values = {256, 1024, 4096, 16384};
  const ozbench::Options options = ozbench::parse_options(argc, argv);
  for (size_t i = 0; i < options.rest.size(); i += 2) {
    const std::string& name = options.rest[i];
    if (i + 1 == options.rest.size()) {
      throw std::invalid_argument("unknown option or missing value: " + name);
    }
    if (name == "--sizes") {
      sizes = ozbench::parse_int_list(name, options.rest[i + 1]);
    } else if (name == "--k-values") {
      k_values = ozbench::parse_int_list(name, options.rest[i + 1]);
    } else {
      throw std::invalid_argument("unknown option: " + name);
    }
  }
  ozbench::Harness bench("variants", options);
  for (int n : sizes) {
    std::set<int> depths(k_values.begin(), k_values.end());
    depths.insert(n);
    for (int k : depths) bench_shape(bench, n, k);
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
