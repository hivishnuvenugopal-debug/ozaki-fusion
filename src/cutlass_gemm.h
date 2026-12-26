// CUTLASS kernels for one INT8 product per modulus. For .cu files only.
//
//   ProductGemm   writes the INT32 sums, like cuBLAS. A second kernel reduces
//                 them afterwards.
//   FusedGemm     reduces each sum modulo m inside the kernel and writes UINT8.
//
// Both have the same tiles, pipeline and block order, and differ only in what
// happens to a finished sum. Comparing them measures fusion alone. A comparison
// with cuBLAS would mix it with the speed of the multiply loop.
//
// ProductGemms and FusedGemms do the same for all moduli in one launch.
//
// Memory per output element and modulus:
//   ProductGemm + reduction   4 bytes written, 4 read, 1 written
//   FusedGemm                 1 byte written
#pragma once

#include <cstdint>

#include "cutlass/array.h"
#include "cutlass/epilogue/thread/linear_combination_clamp.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "ozgemm/crt_table.h"
#include "ozgemm/modular.h"

namespace ozgemm {

// ---- Output operators ------------------------------------------------------------

// Stores the sums unchanged. The last argument is the type CUTLASS calculates
// with. Its default is float, which is exact only up to 2^24, but sums reach 2^31.
using StoreProduct =
    cutlass::epilogue::thread::LinearCombinationClamp<int32_t, 4, int32_t, int32_t>;

// Reduces the sums to [0, m) and stores them as UINT8.
//
// CUTLASS calls the operator when a tile is complete. The sums then move from the
// multiply registers through shared memory, so that each thread gets neighbouring
// entries, and arrive here in groups of kCount. They never reach GPU memory.
class ReduceProduct {
 public:
  // 16 results of 1 byte fill the widest store instruction (128 bits).
  static int const kCount = 16;

  // Names that CUTLASS expects from every output operator.
  using ElementOutput = uint8_t;
  using ElementAccumulator = int32_t;
  using ElementCompute = int32_t;
  using FragmentOutput = cutlass::Array<uint8_t, kCount>;
  using FragmentAccumulator = cutlass::Array<int32_t, kCount>;
  static bool const kIsHeavy = false;  // small enough to unroll

  // Constants of one modulus; see reduce_product() for their meaning. They are
  // kernel arguments, not template arguments, so one compiled kernel serves all
  // moduli. Reading them is as cheap as reading a register.
  struct Params {
    uint32_t modulus = 0;
    uint32_t mu = 0;
    uint32_t offset = 0;

    Params() = default;
    Params(const CrtTable& table, int q)
        : modulus(table.modulus[q]),
          mu(table.barrett_mu[q]),
          offset(table.barrett_offset[q]) {}
  };

  CUTLASS_HOST_DEVICE explicit ReduceProduct(const Params& params)
      : params_(params) {}

  // The old output is never read, because the result does not depend on it.
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return false; }

  // Called if several blocks share one tile by splitting k. That is switched off
  // here, but CUTLASS compiles the call anyway. It could not work: residues of
  // partial sums would have to be added and reduced again.
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

  CUTLASS_HOST_DEVICE FragmentOutput
  operator()(const FragmentAccumulator& sums) const {
    FragmentOutput out;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) {
      // Moduli are at most 256, so every value in [0, m) fits UINT8.
      out[i] = static_cast<uint8_t>(reduce_product(sums[i], params_.modulus,
                                                   params_.mu, params_.offset));
    }
    return out;
  }

  // CUTLASS also compiles the path that reads the old output, although it is
  // never taken.
  CUTLASS_HOST_DEVICE FragmentOutput operator()(const FragmentAccumulator& sums,
                                                const FragmentOutput&) const {
    return (*this)(sums);
  }

 private:
  Params params_;
};

// The same for a launch that covers several moduli: product number q is reduced with
// modulus number q of the table.
class ReduceProducts : public ReduceProduct {
 public:
  struct Params {
    ReduceProduct::Params of[kMaxModuli];

    Params() = default;
    explicit Params(const CrtTable& table) {
      for (int q = 0; q < table.num_moduli; ++q) of[q] = {table, q};
    }
  };

  CUTLASS_HOST_DEVICE explicit ReduceProducts(const Params& params)
      : ReduceProduct(params.of[product_number()]) {}

 private:
  // CUTLASS does not tell the output operator which product it works on. In a
  // batched launch this is the z index of the block.
  CUTLASS_HOST_DEVICE static int product_number() {
#ifdef __CUDA_ARCH__
    return blockIdx.z;
#else
    return 0;  // the CPU never runs the operator
#endif
  }
};

// ---- Kernels -----------------------------------------------------------------------

// C (m x n) = A (m x k) * B (k x n). A is stored by rows and B by columns, so that
// k is contiguous in both; C is stored by columns.
//
// kM x kN is the output tile of one block of threads, kK the depth of the slices
// it loads, and kStages the number of slices in flight. CUTLASS computes
// C^T = B^T * A^T, so kM runs along the n columns of C and kN along its m rows.
// kSwizzle = 8 lets blocks that run together work in a strip 8 tiles wide, so they
// share more data in the L2 cache.
//
// The tile of one warp is 64 x 64: 4096 sums over 32 threads are 128 registers per
// thread, about as many as fit beside everything else.
//
// The multiply instruction clamps sums at the INT32 limits instead of wrapping.
// For k <= kMaxInnerDim no sum gets there, so the result is exact.
template <typename OutputOp, int kM, int kN, int kK, int kStages, int kSwizzle>
using Int8Gemm = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor,                                  // A
    int8_t, cutlass::layout::ColumnMajor,                               // B
    typename OutputOp::ElementOutput, cutlass::layout::ColumnMajor,     // C
    int32_t,                                                            // sums
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<kM, kN, kK>, cutlass::gemm::GemmShape<64, 64, kK>,
    cutlass::gemm::GemmShape<16, 8, 32>,                                // one mma.sync
    OutputOp, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<kSwizzle>,
    kStages>;

// The fastest shape up to n = 4096, and close to it above (results/README.md).
using ProductGemm = Int8Gemm<StoreProduct, 128, 128, 64, 5, 8>;
using FusedGemm = Int8Gemm<ReduceProduct, 128, 128, 64, 5, 8>;

// Start a kernel and return at once. Pointers and leading dimensions of A and B
// must be multiples of 16, and those of C multiples of OutputOp::kCount.
template <typename Gemm>
cutlass::Status launch_gemm(
    int m, int n, int k, const int8_t* a, int lda, const int8_t* b, int ldb,
    typename Gemm::ElementC* c, int ldc,
    const typename Gemm::EpilogueOutputOp::Params& output) {
  // CUTLASS computes C = A * B + (old C). The old C is never read here, so the
  // output can stand in for it.
  typename Gemm::Arguments args{{m, n, k}, {a, lda}, {b, ldb},
                                {c, ldc},  {c, ldc}, output};
  const cutlass::Status status = Gemm::can_implement(args);
  if (status != cutlass::Status::kSuccess) return status;
  return Gemm()(args);
}

// The same kernels for one launch that computes several products of equal shape.
//
// One launch per modulus wastes time on small matrices. At n = 1024 a product has 64
// tiles, but the 108 processors (SMs) of an A100 have room for about 200 blocks, and
// the next launch only starts when the last block of the previous one is done. In one
// launch, the blocks of the next modulus move up as soon as there is room.
template <typename OutputOp, int kM, int kN, int kK, int kStages, int kSwizzle>
using Int8Gemms = cutlass::gemm::device::GemmUniversal<
    int8_t, cutlass::layout::RowMajor,                                  // A
    int8_t, cutlass::layout::ColumnMajor,                               // B
    typename OutputOp::ElementOutput, cutlass::layout::ColumnMajor,     // C
    int32_t,                                                            // sums
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<kM, kN, kK>, cutlass::gemm::GemmShape<64, 64, kK>,
    cutlass::gemm::GemmShape<16, 8, 32>,                                // one mma.sync
    OutputOp, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<kSwizzle>,
    kStages>;

using ProductGemms = Int8Gemms<StoreProduct, 128, 128, 64, 5, 8>;
using FusedGemms = Int8Gemms<ReduceProducts, 128, 128, 64, 5, 8>;

// Start `count` products. Product number q uses the matrices at a + q * a_stride,
// b + q * b_stride and c + q * c_stride. Otherwise like launch_gemm.
template <typename Gemm>
cutlass::Status launch_gemms(
    int count, int m, int n, int k, const int8_t* a, int lda, int64_t a_stride,
    const int8_t* b, int ldb, int64_t b_stride,
    typename Gemm::GemmKernel::ElementC* c, int ldc, int64_t c_stride,
    const typename Gemm::EpilogueOutputOp::Params& output) {
  // As above, the output stands in for the old C, which is never read.
  typename Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kBatched, {m, n, k},
                                count, output, a, b, c, c, a_stride, b_stride,
                                c_stride, c_stride, int64_t{lda}, int64_t{ldb},
                                int64_t{ldc}, int64_t{ldc});
  const cutlass::Status status = Gemm::can_implement(args);
  if (status != cutlass::Status::kSuccess) return status;
  return Gemm()(args);
}

}  // namespace ozgemm
