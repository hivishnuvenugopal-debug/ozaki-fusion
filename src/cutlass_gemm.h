// CUTLASS kernels for the INT8 products. For .cu files only.
//
//   StoreProduct    output operator that writes the INT32 sums, like cuBLAS. A second
//                   kernel reduces them afterwards.
//   ReduceProduct   output operator that reduces each sum modulo m inside the kernel
//                   and writes UINT8. This is the fused kernel.
//
// Both kernels of a variant have the same tiles, pipeline and block order, and differ
// only in what happens to a finished sum. Comparing them measures fusion alone. A
// comparison with cuBLAS would mix it with the speed of the multiply loop.
//
// Memory per output element and modulus:
//   StoreProduct + reduction   4 bytes written, 4 read, 1 written
//   ReduceProduct              1 byte written
#pragma once

#include <cstdint>

#include "cutlass/array.h"
#include "cutlass/epilogue/thread/linear_combination_clamp.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "kernels.h"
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

  // Constants of all moduli in a launch; see reduce_product() for their meaning.
  // Product number i of the launch is reduced with entry i. They are kernel
  // arguments, not template arguments, so one compiled kernel serves all moduli.
  // Reading them is as cheap as reading a register.
  struct Params {
    struct Constants {
      uint32_t modulus = 0;
      uint32_t mu = 0;
      uint32_t offset = 0;
    } of[kMaxModuli];

    Params() = default;
    // For moduli first to first + count - 1 of the table.
    Params(const CrtTable& table, int first, int count) {
      for (int i = 0; i < count; ++i) {
        const int q = first + i;
        of[i] = {table.modulus[q], table.barrett_mu[q], table.barrett_offset[q]};
      }
    }
  };

  CUTLASS_HOST_DEVICE explicit ReduceProduct(const Params& params)
      : constants_(params.of[product_number()]) {}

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
      out[i] = static_cast<uint8_t>(reduce_product(
          sums[i], constants_.modulus, constants_.mu, constants_.offset));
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
  // CUTLASS does not tell the output operator which product it works on. In a
  // batched launch this is the z index of the block.
  CUTLASS_HOST_DEVICE static int product_number() {
#ifdef __CUDA_ARCH__
    return blockIdx.z;
#else
    return 0;  // the CPU never runs the operator
#endif
  }

  Params::Constants constants_;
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
// One launch computes several products of equal shape, usually one per modulus. A
// launch per modulus wastes time on small matrices. At n = 1024 a product has 64
// tiles of 128 x 128, but the 108 processors (SMs) of an A100 have room for about 200
// such blocks, and the next launch only starts when the last block of the previous one
// is done. In one launch, the blocks of the next modulus move up as soon as there is
// room.
template <typename OutputOp, int kM, int kN, int kK, int kStages, int kSwizzle>
using Int8Gemm = cutlass::gemm::device::GemmUniversal<
    int8_t, cutlass::layout::RowMajor,                                  // A
    int8_t, cutlass::layout::ColumnMajor,                               // B
    typename OutputOp::ElementOutput, cutlass::layout::ColumnMajor,     // C
    int32_t,                                                            // sums
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<kM, kN, kK>, cutlass::gemm::GemmShape<64, 64, kK>,
    cutlass::gemm::GemmShape<16, 8, 32>,                                // one mma.sync
    OutputOp, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<kSwizzle>,
    kStages>;

// Start the products and return at once. Pointers, leading dimensions and strides of
// the inputs must be multiples of 16, and those of the output of OutputOp::kCount.
template <typename Gemm>
cutlass::Status launch_gemm(const ProductBatch& p,
                            typename Gemm::GemmKernel::ElementC* out,
                            const typename Gemm::EpilogueOutputOp::Params& output) {
  // CUTLASS computes C = A * B + (old C). The old C is never read here, so the
  // output can stand in for it.
  typename Gemm::Arguments args(
      cutlass::gemm::GemmUniversalMode::kBatched, {p.m, p.n, p.k}, p.count, output, p.a,
      p.b, out, out, p.a_stride, p.b_stride, p.out_stride, p.out_stride,
      int64_t{p.ld_in}, int64_t{p.ld_in}, int64_t{p.ld_out}, int64_t{p.ld_out});
  const cutlass::Status status = Gemm::can_implement(args);
  if (status != cutlass::Status::kSuccess) return status;
  return Gemm()(args);
}

// ---- Variants ------------------------------------------------------------------------

// The two kernels of one variant, without their template types. The files written by
// tools/gen_kernel_variants.py each define one of these.
struct VariantKernels {
  bool (*unfused)(const ProductBatch& p, int32_t* out);
  bool (*fused)(const ProductBatch& p, uint8_t* out, const CrtTable& table, int first);
  cudaError_t (*attributes)(bool fused, cudaFuncAttributes* out);
};

// Compiles both kernels for one set of parameters and returns functions that start them.
template <int kM, int kN, int kK, int kStages, int kSwizzle>
constexpr VariantKernels variant_kernels() {
  using Unfused = Int8Gemm<StoreProduct, kM, kN, kK, kStages, kSwizzle>;
  using Fused = Int8Gemm<ReduceProduct, kM, kN, kK, kStages, kSwizzle>;
  return {
      [](const ProductBatch& p, int32_t* out) {
        // Factors 1 for the product and 0 for the old content of the output.
        return launch_gemm<Unfused>(p, out, {1, 0}) == cutlass::Status::kSuccess;
      },
      [](const ProductBatch& p, uint8_t* out, const CrtTable& table, int first) {
        return launch_gemm<Fused>(p, out, {table, first, p.count}) ==
               cutlass::Status::kSuccess;
      },
      [](bool fused, cudaFuncAttributes* out) {
        // "Kernel2" is the function through which CUTLASS starts these kernels.
        return fused ? cudaFuncGetAttributes(
                           out, cutlass::Kernel2<typename Fused::GemmKernel>)
                     : cudaFuncGetAttributes(
                           out, cutlass::Kernel2<typename Unfused::GemmKernel>);
      }};
}

}  // namespace ozgemm
