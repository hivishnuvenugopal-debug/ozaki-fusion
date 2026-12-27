// Passes each launch to the kernels of the requested variant. The kernels themselves are
// compiled in files written by tools/gen_kernel_variants.py, one per variant.

#include "cutlass_gemm.h"
#include "kernels.h"
#include "ozgemm/kernel_variants.h"

namespace ozgemm {

#define OZGEMM_DECLARE(number) extern const VariantKernels kVariantKernels##number;
OZGEMM_FOR_EACH_KERNEL_VARIANT(OZGEMM_DECLARE)
#undef OZGEMM_DECLARE

namespace {

// In the order of kKernelVariants.
const VariantKernels& kernels_of(int variant) {
#define OZGEMM_ADDRESS(number) &kVariantKernels##number,
  static const VariantKernels* const all[] = {
      OZGEMM_FOR_EACH_KERNEL_VARIANT(OZGEMM_ADDRESS)};
#undef OZGEMM_ADDRESS
  return *all[variant];
}

}  // namespace

// See kernels.h for these three functions.
bool launch_unfused(int variant, const ProductBatch& p, int32_t* out) {
  return kernels_of(variant).unfused(p, out);
}

bool launch_fused(int variant, const ProductBatch& p, uint8_t* out,
                  const CrtTable& table, int first) {
  return kernels_of(variant).fused(p, out, table, first);
}

cudaError_t kernel_attributes(int variant, bool fused, cudaFuncAttributes* out) {
  return kernels_of(variant).attributes(fused, out);
}

}  // namespace ozgemm
