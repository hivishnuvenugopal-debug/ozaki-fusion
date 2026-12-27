// Could an unfused DGEMM avoid memory traffic by keeping its INT32 products in the cache?
//
// The backend `unfused` computes the products of all moduli and then reduces them. For
// large matrices they are far larger than the L2 cache (40 MB), so the reduction reads
// them from memory. Here the products are computed in panels instead: some columns of C
// for some moduli, followed at once by their reduction, while they may still be in the
// cache. If that were faster, `unfused` would be too weak an opponent for `fused`.
//
// Variants, all from INT8 residues to UINT8 residues for 16 moduli:
//   fused                 one launch for everything
//   unfused               as in the library: all products, then the reduction
//   unfused-q<c>-n<w>     panels of w columns for c moduli, 4 * m * w * c bytes of INT32
// All must give the same residues.
//
// Usage: bench_panels [--mn 8192] [--k-values 256,1024,4096] [harness options]

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu_data.h"
#include "harness.h"
#include "kernels.h"
#include "ozgemm/check.h"
#include "ozgemm/crt_table.h"
#include "ozgemm/kernel_variants.h"
#include "whole_matrix.h"

namespace {

using ozbench::Buffer;

constexpr int kNumModuli = 16;

// How the work is divided: every launch computes `columns` columns for `moduli` moduli.
struct Panels {
  int moduli, columns;
};

// The residues and products of one shape, C is mn x mn.
class Problem {
 public:
  Problem(int mn, int k)
      : mn_(mn), k_(k), a_(size_t(kNumModuli) * mn * k), b_(a_.size()),
        p_(size_t(kNumModuli) * mn * mn), r_(p_.size()) {
    ozbench::fill_random(a_, 3);
    ozbench::fill_random(b_, 4);
  }

  // Panel after panel. The residues of a panel are stored together, so their order in
  // memory depends on the panels, but not on whether the kernel is fused.
  void run(const Panels& panels, bool fused) const {
    for (int q = 0; q < kNumModuli; q += panels.moduli) {
      for (int j = 0; j < mn_; j += panels.columns) {
        const size_t input = size_t(mn_) * k_, product = size_t(panels.columns) * mn_;
        const ozgemm::ProductBatch batch{
            panels.moduli, mn_, panels.columns, k_,
            a_.get() + q * input, int64_t(input),
            b_.get() + q * input + size_t(j) * k_, int64_t(input),
            k_, int64_t(product), mn_};
        uint8_t* r = r_.get() + size_t(q) * mn_ * mn_ + size_t(j) * mn_ * panels.moduli;
        // The INT32 products always go to the same place, which the cache then holds.
        const bool started = fused
                                 ? ozgemm::launch_fused(variant_, batch, r, table_, q)
                                 : ozgemm::launch_unfused(variant_, batch, p_.get());
        if (!started) throw std::runtime_error("a CUTLASS kernel could not be started");
        if (!fused) {
          ozgemm::launch_reduce(p_.get(), r, product, panels.moduli, table_, q);
        }
      }
    }
  }

  // Both ways must give the same residues with these panels.
  void check(const Panels& panels) const {
    Buffer<uint8_t> expected(r_.size());
    run(panels, true);
    OZGEMM_CHECK_CUDA(cudaMemcpy(expected.get(), r_.get(), r_.size(),
                                 cudaMemcpyDeviceToDevice));
    // Clear the output, so that a missing panel is noticed.
    OZGEMM_CHECK_CUDA(cudaMemset(r_.get(), 0xFF, r_.size()));
    run(panels, false);
    // Compared as groups of 8 bytes; only equality counts.
    const auto difference = ozbench::compare_all(
        reinterpret_cast<const double*>(r_.get()),
        reinterpret_cast<const double*>(expected.get()), r_.size() / 8);
    if (difference.different) throw std::runtime_error("the residues differ");
  }

 private:
  int mn_, k_;
  Buffer<int8_t> a_, b_;
  Buffer<int32_t> p_;
  Buffer<uint8_t> r_;
  const ozgemm::CrtTable& table_ = *ozgemm::find_crt_table(kNumModuli);
  // One kernel for all variants, the one that the library uses for this shape.
  const int variant_ = ozgemm::select_kernel_variant(mn_, mn_, k_);
};

void bench_shape(ozbench::Harness& bench, int mn, int k) {
  const Problem p(mn, k);
  const Panels whole{kNumModuli, mn};
  const double work = 2.0 * mn * mn * k * kNumModuli;
  auto variant = [&](const std::string& name, const Panels& panels, bool fused) {
    p.check(panels);
    return ozbench::Variant{{name, mn, mn, k, kNumModuli, work, "TOPS"},
                            [&p, panels, fused] { p.run(panels, fused); }};
  };
  std::vector<ozbench::Variant> variants = {variant("fused", whole, true),
                                            variant("unfused", whole, false)};
  // From well inside the cache to several times its size. Fewer than 256 columns are only
  // one or two tiles of the kernels wide.
  for (int columns : {256, 512, 1024, 2048, 4096, 8192}) {
    for (int moduli : {1, 2, 4}) {
      if (columns > mn || size_t(columns) * moduli > 8192) continue;
      variants.push_back(variant("unfused-q" + std::to_string(moduli) + "-n" +
                                     std::to_string(columns),
                                 {moduli, columns}, false));
    }
  }
  const std::vector<ozbench::Result> results = bench.compare(variants);
  size_t best = 2;
  for (size_t i = 2; i < results.size(); ++i) {
    if (results[i].seconds.median < results[best].seconds.median) best = i;
  }
  std::printf("  best panels: %s, %+.1f%% time against unfused\n",
              variants[best].info.variant.c_str(),
              100 * (results[best].seconds.median / results[1].seconds.median - 1));
}

}  // namespace

int main(int argc, char** argv) try {
  int mn = 8192;  // a power of two from 256 on, so that the panels fit
  std::vector<int> k_values = {256, 1024, 4096};
  const ozbench::Options options = ozbench::parse_options(argc, argv);
  for (size_t i = 0; i < options.rest.size(); i += 2) {
    const std::string& name = options.rest[i];
    if (i + 1 >= options.rest.size()) {
      throw std::invalid_argument("unknown option or missing value: " + name);
    }
    if (name == "--mn") {
      mn = ozbench::parse_positive_int(name, options.rest[i + 1]);
    } else if (name == "--k-values") {
      k_values = ozbench::parse_int_list(name, options.rest[i + 1]);
    } else {
      throw std::invalid_argument("unknown option: " + name);
    }
  }
  if (mn < 256 || (mn & (mn - 1))) {
    throw std::invalid_argument("--mn must be a power of two, at least 256");
  }
  ozbench::Harness bench("panels", options);
  for (int k : k_values) bench_shape(bench, mn, k);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 2;
}
