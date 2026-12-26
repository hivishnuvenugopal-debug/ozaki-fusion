// Launches the CUTLASS kernels. They are compiled here, apart from the driver,
// because the CUTLASS templates take most of the build time.

#include "cutlass_gemm.h"
#include "kernels.h"

namespace ozgemm {

bool launch_unfused_product(int m, int n, int k, const int8_t* a, const int8_t* b,
                            int ld_in, int32_t* p, int ld_out) {
  // Factors 1 for the product and 0 for the old content of the output.
  return launch_gemm<ProductGemm>(m, n, k, a, ld_in, b, ld_in, p, ld_out, {1, 0}) ==
         cutlass::Status::kSuccess;
}

bool launch_fused_product(int m, int n, int k, const int8_t* a, const int8_t* b,
                          int ld_in, uint8_t* r, int ld_out, const CrtTable& table,
                          int q) {
  return launch_gemm<FusedGemm>(m, n, k, a, ld_in, b, ld_in, r, ld_out,
                                ReduceProduct::Params(table, q)) ==
         cutlass::Status::kSuccess;
}

}  // namespace ozgemm
