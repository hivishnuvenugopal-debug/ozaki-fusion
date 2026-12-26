// See fp64_emu_adapter.h.
#include "fp64_emu_adapter.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/torch.h>
#include <torch/version.h>

#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "torch_binding.h"  // from fp64-emu: fp64_emu_mm, fp64_emu_mm_nt

namespace fp64emu {
namespace {

// The moduli of fp64-emu, copied from torch-ext/fp64_emu/__init__.py.
constexpr int kModuli[] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
                           223, 217, 211, 199, 197, 193, 191, 181, 179, 173};

void select_path(Path path) {
  switch (path) {
    case Path::kAuto: unsetenv("FP64EMU_PATH"); return;
    case Path::kFused: setenv("FP64EMU_PATH", "fused", 1); return;
    case Path::kCublas: setenv("FP64EMU_PATH", "cublas", 1); return;
  }
}

// A tensor that refers to existing GPU memory. PyTorch is row-major, so the
// last dimension is the contiguous one.
torch::Tensor view(const double* data, int rows, int cols) {
  return torch::from_blob(const_cast<double*>(data), {rows, cols},
                          torch::dtype(torch::kFloat64).device(torch::kCUDA, 0));
}

}  // namespace

void dgemm(const Call& call, int m, int n, int k, const double* a, const double* b,
           double* c) {
  if (call.num_moduli < 1 || call.num_moduli > int(std::size(kModuli))) {
    throw std::invalid_argument("unsupported number of moduli");
  }
  // No gradients are recorded, as in the library's own benchmark.
  const c10::InferenceMode inference;
  select_path(call.path);

  // The same memory read as row-major is the transposed matrix. Therefore
  // C^T = B^T * A^T gives the column-major C without copying anything:
  //   b (column-major k x n) is B^T, row-major n x k
  //   a (column-major m x k) is A^T, row-major k x m
  torch::Tensor out = view(c, n, m);
  const torch::Tensor first = view(b, n, k);

  const torch::Tensor moduli = torch::tensor(
      std::vector<int>(kModuli, kModuli + call.num_moduli), torch::kInt32);
  // Two more tables are part of the interface, but the kernel ignores them
  // ("accepted for ABI compatibility, never uploaded").
  const torch::Tensor unused = torch::empty({0}, torch::kInt64);

  // Settings chosen by the library's plan_config() for every size used here:
  // exact 128-bit reconstruction, 53 bits per factor, no correction products.
  const bool exact = true, correction = false;
  const int64_t bits = 53;
  if (call.layout == Layout::kStandard) {
    fp64_emu_mm_nt(out, first, view(a, k, m), moduli, unused, unused, exact, bits,
                   correction);
  } else {
    fp64_emu_mm(out, first, view(a, m, k), moduli, unused, unused, exact, bits,
                correction);
  }
}

void release_memory() { c10::cuda::CUDACachingAllocator::emptyCache(); }

std::string torch_version() { return TORCH_VERSION; }

}  // namespace fp64emu
