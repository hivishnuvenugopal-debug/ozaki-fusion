// Calls fp64-emu (https://github.com/CharlesCNorton/fp64-emu) without Python.
// scripts/build_competitors.sh fetches the exact version used here.
//
// The PyTorch headers stay behind this interface, because they are large and
// must be compiled as C++20.
#pragma once

#include <string>

namespace fp64emu {

// Where the products modulo each modulus are computed. The library reads this
// from the environment variable FP64EMU_PATH at every call.
enum class Path {
  kAuto,    // the library times both paths once per shape and keeps the faster
  kFused,   // its own Tensor Core kernel, which stores INT8 residues
  kCublas,  // cuBLAS INT8 GEMM with INT32 output
};

// How the first factor A is passed.
enum class Layout {
  kStandard,    // column-major, as for any GEMM call
  kTransposed,  // transposed before the timed region. The library's published
                // numbers are measured in this way.
};

struct Call {
  Path path = Path::kAuto;
  Layout layout = Layout::kStandard;
  int num_moduli = 16;
};

// C = A * B for column-major GPU matrices without gaps between the columns:
// A is m x k, B is k x n, C is m x n. With Layout::kTransposed, `a` must point to
// the transpose of A, column-major k x m.
void dgemm(const Call& call, int m, int n, int k, const double* a, const double* b,
           double* c);

// Release the GPU memory that PyTorch keeps for later calls.
void release_memory();

std::string torch_version();

}  // namespace fp64emu
