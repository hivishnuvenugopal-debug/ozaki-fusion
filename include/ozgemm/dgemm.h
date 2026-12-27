// DGEMM computed with INT8 matrix products (Ozaki scheme II).
//
// Example:
//   ozgemm::Dgemm gemm;
//   ozgemm::Options options;            // 16 moduli, fused kernel
//   ozgemm::Status s = gemm.run(m, n, k, 1.0, a, lda, b, ldb, 0.0, c, ldc, options);
//
// All matrices are column-major in GPU memory. The method and all conventions
// are defined by reference/ozaki2.py.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "ozgemm/crt_table.h"

namespace ozgemm {

enum class Status {
  kSuccess,
  kInvalidArgument,  // sizes, leading dimensions, moduli, or k > kMaxInnerDim
  kOutOfMemory,
  kCudaError,
  kCublasError,
};

const char* status_text(Status s);

// How the product of each modulus is computed. The results are identical bit for
// bit; only the speed differs.
enum class Backend {
  kCublas,   // cuBLAS writes INT32 sums, a second kernel reduces them
  kUnfused,  // the same two steps, but with the CUTLASS kernel of kFused
  kFused,    // CUTLASS kernel that reduces the sums before writing UINT8
};

const char* backend_name(Backend b);  // "cublas", "unfused" or "fused"

// Settings of a call. The defaults are as accurate as native DGEMM for ordinary inputs;
// README.md shows inputs for which they are not. Only check_scaling = false is faster.
struct Options {
  // More moduli keep more bits but cost one more INT8 product each. 16 keep
  // about 55 bits per entry at k = 16384, slightly more than FP64 has.
  int num_moduli = 16;

  // The fused kernel was the fastest backend at every shape measured on an A100, except
  // for a tie with kUnfused at k = 65536. It also needs the least memory.
  Backend backend = Backend::kFused;

  // Compute the products of all moduli in one kernel launch instead of one launch
  // each. This keeps the GPU busy between moduli, which matters most for small
  // matrices. The two backends without fusion then need memory for the INT32
  // products of all moduli at once: 4 * num_moduli * m * n bytes.
  bool single_launch = true;

  // Variant of the CUTLASS kernel for the backends kUnfused and kFused, an index into
  // kKernelVariants. By default the fastest one for the shape is chosen, always the
  // same for both backends, so that they still differ in fusion alone.
  int kernel_variant = kAutomaticVariant;
  static constexpr int kAutomaticVariant = -1;

  // Find out whether the inputs are scaled so badly that the result is less accurate than
  // that of native DGEMM; read the answer with scaling_check(). The result C is the same
  // with and without it. On an A100 it adds 2 to 8% to the time from n = 4096 on, but 18%
  // at n = 2048 and 43% at n = 1024.
  bool check_scaling = true;

  // Measure each phase with GPU events; read the result with phase_times().
  bool profile = false;

  // Keep the INT32 product of every modulus instead of reusing one buffer. Always
  // the case with single_launch. Only for tests, because it needs num_moduli times
  // the memory. The fused backend has no INT32 products and ignores this.
  bool keep_products = false;
};

// Used internally; see src/kernels.h.
struct ScalingFlags;
struct Vectors;

// GPU time per phase in seconds.
struct PhaseTimes {
  double scale = 0;     // norms and shifts
  double residues = 0;  // FP64 to INT8
  double gemm = 0;      // INT8 products, all moduli; includes reduction if fused
  double reduce = 0;    // INT32 to UINT8, all moduli; 0 if fused
  double crt = 0;       // reconstruction and rounding to FP64
  double total = 0;     // first to last event, including gaps between phases, but
                        // without the check for badly scaled inputs
};

// Answer of the check for badly scaled inputs.
//
// The emulation scales whole rows of A and columns of B and cuts off what is then below 1.
// An entry that is small in its row but meets a large one in B loses digits that matter,
// which never happens to native DGEMM.
struct ScalingCheck {
  // False if nothing was checked: the option was off, there was no product to compute, or
  // native DGEMM was used.
  bool checked = false;
  // Upper bound of the average error in the worst row or column of C, relative to
  // |A| |B|. 0 if nothing was cut off. The largest error of a single entry can be far
  // above it.
  double error = 0;
  // error > kLimit: use more moduli, or native DGEMM.
  bool warning = false;

  // No warning does not guarantee that every single entry is accurate, because the error
  // is an average. It finds rows of A and columns of B that are badly scaled as a whole. It
  // often misses entries of randomly spread sizes, above all for small k: in the test at
  // k = 1024 with 16 moduli it missed all of these. See results/README.md.
  static constexpr double kLimit = 1e-15;
};

// GPU memory that only grows, so repeated calls do not allocate again.
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  Status reserve(size_t bytes);
  template <typename T>
  T* as() const { return static_cast<T*>(data_); }

 private:
  void* data_ = nullptr;
  size_t bytes_ = 0;
};

// Holds the workspace and the cuBLAS handle. Not safe for use by several threads
// at once. Work is placed on the default stream of the current GPU, which must be the
// same in all calls, because the workspace stays on the GPU of the first one. run() waits
// once, for the NaN/Inf check of the scaling, and returns before the rest has
// finished.
class Dgemm {
 public:
  Dgemm() = default;
  ~Dgemm();
  Dgemm(const Dgemm&) = delete;
  Dgemm& operator=(const Dgemm&) = delete;

  // C = alpha * A * B + beta * C, with A m x k and B k x n.
  //
  // A * B is rounded once. alpha and beta are applied afterwards in FP64, so
  // with alpha = 1 and beta = 0 the result is the correctly rounded value of the
  // truncated product. As in BLAS, C is not read if beta = 0.
  //
  // If A or B contains NaN or Inf, the call is passed on to native DGEMM.
  //
  // Clears the error that CUDA has stored for this thread. If the memory does not
  // suffice, C is unchanged and the call can be repeated with other options.
  Status run(int m, int n, int k, double alpha, const double* a, int lda,
             const double* b, int ldb, double beta, double* c, int ldc,
             const Options& options);

  // Whether the last call used native DGEMM.
  bool used_native() const { return used_native_; }

  // Whether the inputs of the last successful call were badly scaled. Waits for the GPU.
  Status scaling_check(ScalingCheck* out);

  // Phase times of the last call made with options.profile. Waits for the GPU.
  Status phase_times(PhaseTimes* out);

  // Intermediate results of the last call, for tests. Matrices of different
  // moduli follow each other at a distance of `stride` elements.
  struct Layout {
    // INT8 residues. One row of A or one column of B (length k) is contiguous,
    // which cuBLAS and the Tensor Core instruction need for full speed. The
    // leading dimension is k rounded up to a multiple of 64; the added entries are 0.
    int residue_ld = 0;
    size_t a_stride = 0, b_stride = 0;
    // Products: column-major m x n, leading dimension m rounded up.
    int product_ld = 0;
    size_t product_stride = 0;
  };
  const Layout& layout() const { return layout_; }
  const int32_t* shifts_a() const { return shift_a_.as<int32_t>(); }
  const int32_t* shifts_b() const { return shift_b_.as<int32_t>(); }
  const int8_t* residues_a() const { return res_a_.as<int8_t>(); }
  const int8_t* residues_b() const { return res_b_.as<int8_t>(); }
  // Not available after a call with the fused backend.
  const int32_t* products() const { return p32_.as<int32_t>(); }
  const uint8_t* reduced() const { return r8_.as<uint8_t>(); }

 private:
  // Steps 2 to 4: from the scaled inputs to the residues of the product.
  Status multiply(int m, int n, int k, const Vectors& rows, const Vectors& columns,
                  const CrtTable& table, const Options& options);

  // Events 0..2: start, after scaling, after residues. Then for each launch of
  // products one after it and, unless fused, one after the reduction. One at the end.
  static constexpr int kMaxEvents = 3 + 2 * kMaxModuli + 1;

  Status init();
  Status reserve(int m, int n, int k, const Options& options);
  Status mark(bool profile);  // record the next event

  cublasHandle_t handle_ = nullptr;
  cudaEvent_t events_[kMaxEvents] = {};
  int num_events_ = 0;
  int profiled_launches_ = 0;  // of products, in the last profiled call
  bool profiled_fused_ = false;
  bool used_native_ = false;
  Layout layout_;

  ScalingFlags* flags_ = nullptr;  // CPU memory, written by the scaling kernels
  cudaEvent_t scaled_ = nullptr;   // the flags are complete

  double* loss_ = nullptr;         // CPU memory, result of the check
  cudaEvent_t loss_known_ = nullptr;
  bool checked_ = false;

  DeviceBuffer partial_, exponent_;  // scaling
  DeviceBuffer loss_sums_;           // check of the scaling, with its result at the end
  DeviceBuffer shift_a_, shift_b_, res_a_, res_b_, p32_, r8_;
};

}  // namespace ozgemm
