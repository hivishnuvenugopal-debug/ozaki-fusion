// C interface to the library for the Python tests, which load it with ctypes.
// All pointers are CPU memory.

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "error_measure.h"
#include "ozgemm/dgemm.h"
#include "ozgemm/kernel_variants.h"
#include "ozgemm/numerics.h"
#include "whole_matrix.h"

namespace {

// Copy one matrix from the GPU, dropping the padding between columns.
template <typename T>
cudaError_t fetch(T* dst, int rows, int columns, const T* src, int ld) {
  return cudaMemcpy2D(dst, rows * sizeof(T), src, ld * sizeof(T), rows * sizeof(T),
                      columns, cudaMemcpyDeviceToHost);
}

// The documented defaults. The tests name every option, so they would not notice a
// change.
static_assert(ozgemm::Options{}.backend == ozgemm::Backend::kFused &&
                  ozgemm::Options{}.num_moduli == 16 && ozgemm::Options{}.single_launch,
              "the defaults differ from the documentation");

}  // namespace

extern "C" {

// Run the emulated DGEMM and return all intermediate results:
//   s[m], t[n]          shifts
//   a_res[N][m][k]      INT8 residues of A, each row contiguous
//   b_res[N][n][k]      INT8 residues of B, each column contiguous
//   p32, r8 [N][n][m]   products, each column contiguous
// `backend` is the number of an ozgemm::Backend. The fused one has no INT32
// products and leaves p32 unchanged.
// `single_launch` and `kernel_variant` are the options of the same names.
// Returns the ozgemm::Status, or 100 if a transfer failed.
int oz_run(int backend, int single_launch, int kernel_variant, int m, int n, int k,
           int num_moduli, double alpha, const double* a, int lda, const double* b,
           int ldb, double beta, double* c, int ldc, int* used_native, int32_t* s,
           int32_t* t, int8_t* a_res, int8_t* b_res, int32_t* p32, uint8_t* r8) {
  // Reusing one object also tests that a workspace left over from a larger or
  // smaller call, or from another backend, does no harm.
  static ozgemm::Dgemm gemm;
  double *da = nullptr, *db = nullptr, *dc = nullptr;
  const size_t na = size_t(lda) * k, nb = size_t(ldb) * n, nc = size_t(ldc) * n;
  bool ok = cudaMalloc(&da, na * 8 + 8) == cudaSuccess &&
            cudaMalloc(&db, nb * 8 + 8) == cudaSuccess &&
            cudaMalloc(&dc, nc * 8 + 8) == cudaSuccess &&
            cudaMemcpy(da, a, na * 8, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(db, b, nb * 8, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(dc, c, nc * 8, cudaMemcpyHostToDevice) == cudaSuccess;
  ozgemm::Options options;
  options.backend = static_cast<ozgemm::Backend>(backend);
  options.single_launch = single_launch;
  options.kernel_variant = kernel_variant;
  options.num_moduli = num_moduli;
  options.keep_products = true;
  ozgemm::Status status = ozgemm::Status::kSuccess;
  if (ok) {
    status = gemm.run(m, n, k, alpha, da, lda, db, ldb, beta, dc, ldc, options);
    *used_native = gemm.used_native();
    ok = cudaDeviceSynchronize() == cudaSuccess &&
         cudaMemcpy(c, dc, nc * 8, cudaMemcpyDeviceToHost) == cudaSuccess;
  }
  if (ok && status == ozgemm::Status::kSuccess && !gemm.used_native() &&
      m > 0 && n > 0) {
    const auto& w = gemm.layout();
    const bool has_products = options.backend != ozgemm::Backend::kFused;
    ok = fetch(s, m, 1, gemm.shifts_a(), m) == cudaSuccess &&
         fetch(t, n, 1, gemm.shifts_b(), n) == cudaSuccess;
    for (int q = 0; ok && q < num_moduli; ++q) {
      const size_t mk = size_t(m) * k, nk = size_t(n) * k, mn = size_t(m) * n;
      ok = fetch(a_res + q * mk, k, m, gemm.residues_a() + q * w.a_stride,
                 w.residue_ld) == cudaSuccess &&
           fetch(b_res + q * nk, k, n, gemm.residues_b() + q * w.b_stride,
                 w.residue_ld) == cudaSuccess &&
           (!has_products ||
            fetch(p32 + q * mn, m, n, gemm.products() + q * w.product_stride,
                  w.product_ld) == cudaSuccess) &&
           fetch(r8 + q * mn, m, n, gemm.reduced() + q * w.product_stride,
                 w.product_ld) == cudaSuccess;
    }
  }
  cudaFree(da);
  cudaFree(db);
  cudaFree(dc);
  return ok ? static_cast<int>(status) : 100;
}

// The check for badly scaled inputs. `c` gets the result with the check and `c_without`
// the one without it. Returns the ozgemm::Status, or 100 if something else failed.
int oz_scaling_check(int m, int n, int k, int num_moduli, const double* a, int lda,
                     const double* b, int ldb, double* c, double* c_without,
                     int32_t* s, int32_t* t, int* checked, double* error, int* warning) {
  static ozgemm::Dgemm gemm;  // reused, so an old answer would be noticed
  const ozbench::Buffer<double> da(size_t(lda) * k + 1), db(size_t(ldb) * n + 1),
      dc(size_t(m) * n + 1);
  OZGEMM_CHECK_CUDA(
      cudaMemcpy(da.get(), a, size_t(lda) * k * 8, cudaMemcpyHostToDevice));
  OZGEMM_CHECK_CUDA(
      cudaMemcpy(db.get(), b, size_t(ldb) * n * 8, cudaMemcpyHostToDevice));
  ozgemm::Options options;
  options.num_moduli = num_moduli;
  for (double* out : {c_without, c}) {
    options.check_scaling = out == c;
    const ozgemm::Status status = gemm.run(m, n, k, 1.0, da.get(), lda, db.get(), ldb, 0.0,
                                           dc.get(), m, options);
    if (status != ozgemm::Status::kSuccess) return static_cast<int>(status);
    ozgemm::ScalingCheck check;
    if (gemm.scaling_check(&check) != ozgemm::Status::kSuccess) return 100;
    if (!options.check_scaling && check.checked) return 100;
    *checked = check.checked;
    *error = check.error;
    *warning = check.warning;
    if (fetch(out, m, n, dc.get(), m) != cudaSuccess) return 100;
  }
  if (*checked && (fetch(s, m, 1, gemm.shifts_a(), m) != cudaSuccess ||
                   fetch(t, n, 1, gemm.shifts_b(), n) != cudaSuccess)) {
    return 100;
  }
  return 0;
}

// An n x n x n call after a failure. Returns its ozgemm::Status, or 100 if the failure
// that was to come first did not happen.
//   own_failure = 0   the caller's own cudaMalloc fails
//   own_failure = 1   a call of the library that needs far too much memory fails
int oz_run_after_failure(int backend, int own_failure) {
  constexpr int n = 64, huge = 200000;
  const ozbench::Buffer<double> x(3 * n * n);
  ozbench::fill_random(x, 1);
  ozgemm::Dgemm gemm;
  ozgemm::Options options;
  options.backend = static_cast<ozgemm::Backend>(backend);
  auto call = [&](int m, int k) {
    return gemm.run(m, m, k, 1.0, x.get(), m, x.get() + n * n, k, 0.0,
                    x.get() + 2 * n * n, m, options);
  };
  if (own_failure) {
    // Fails before any kernel starts, so the small matrices are not read outside.
    if (call(huge, 16) != ozgemm::Status::kOutOfMemory) return 100;
  } else {
    void* memory = nullptr;
    if (cudaMalloc(&memory, size_t{1} << 44) == cudaSuccess) return 100;
  }
  const int status = static_cast<int>(call(n, n));
  cudaDeviceSynchronize();
  return status;
}

// All backends on one large shape, every entry of C compared on the GPU.
//   different[0], [1]   entries in which `cublas` and `unfused` differ from `fused`
//   largest             largest difference of `fused` from native DGEMM, relative to the
//                       largest entry
// Returns the first ozgemm::Status that is not success.
int oz_compare_large(int m, int n, int k, double* different, double* largest) {
  using ozgemm::Backend;
  const size_t count = size_t(m) * n;
  const ozbench::Buffer<double> a(size_t(m) * k), b(size_t(k) * n), c(count), fused(count);
  ozbench::fill_random(a, 1);
  ozbench::fill_random(b, 2);
  ozgemm::Dgemm gemm;
  auto run = [&](Backend backend, double* out) {
    ozgemm::Options options;
    options.backend = backend;
    return static_cast<int>(gemm.run(m, n, k, 1.0, a.get(), m, b.get(), k, 0.0, out, m,
                                     options));
  };
  if (const int status = run(Backend::kFused, fused.get())) return status;
  int i = 0;
  for (Backend backend : {Backend::kCublas, Backend::kUnfused}) {
    if (const int status = run(backend, c.get())) return status;
    different[i++] = double(ozbench::compare_all(c.get(), fused.get(), count).different);
  }
  cublasHandle_t handle;
  OZGEMM_CHECK_CUBLAS(cublasCreate(&handle));
  const double one = 1.0, zero = 0.0;
  OZGEMM_CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one,
                                  a.get(), m, b.get(), k, &zero, c.get(), m));
  *largest = ozbench::compare_all(fused.get(), c.get(), count).largest;
  OZGEMM_CHECK_CUBLAS(cublasDestroy(handle));
  return 0;
}

int oz_num_kernel_variants() { return ozgemm::kNumKernelVariants; }

// Phase times of a profiled n x n x n call, in the order of ozgemm::PhaseTimes.
// The matrices are zero, which does not change the amount of work.
int oz_phases(int backend, int single_launch, int n, int num_moduli, double* times) {
  double* x = nullptr;
  const size_t bytes = size_t(n) * n * sizeof(double);
  if (cudaMalloc(&x, 2 * bytes) != cudaSuccess) return 100;
  bool ok = cudaMemset(x, 0, 2 * bytes) == cudaSuccess;
  ozgemm::Dgemm gemm;
  ozgemm::Options options;
  options.backend = static_cast<ozgemm::Backend>(backend);
  options.single_launch = single_launch;
  options.num_moduli = num_moduli;
  options.profile = true;
  ozgemm::PhaseTimes t;
  ozgemm::Status status =
      gemm.run(n, n, n, 1.0, x, n, x, n, 0.0, x + size_t(n) * n, n, options);
  if (status == ozgemm::Status::kSuccess) status = gemm.phase_times(&t);
  const double all[] = {t.scale, t.residues, t.gemm, t.reduce, t.crt, t.total};
  for (int i = 0; i < 6; ++i) times[i] = all[i];
  ok = cudaFree(x) == cudaSuccess && ok;
  return ok ? static_cast<int>(status) : 100;
}

// The error measure of the benchmarks for a product c of a (m x k) and b (k x n), all
// without padding. Returns relative, componentwise and normwise error.
void oz_errors(int m, int n, int k, const double* a, const double* b, const double* c,
               double* errors) {
  const ozbench::Buffer<double> da(size_t(m) * k), db(size_t(k) * n), dc(size_t(m) * n);
  OZGEMM_CHECK_CUDA(cudaMemcpy(da.get(), a, da.size() * 8, cudaMemcpyHostToDevice));
  OZGEMM_CHECK_CUDA(cudaMemcpy(db.get(), b, db.size() * 8, cudaMemcpyHostToDevice));
  OZGEMM_CHECK_CUDA(cudaMemcpy(dc.get(), c, dc.size() * 8, cudaMemcpyHostToDevice));
  const ozbench::Errors e =
      ozbench::ErrorMeasure(da.get(), db.get(), m, n, k).errors(dc.get());
  errors[0] = e.relative;
  errors[1] = e.componentwise;
  errors[2] = e.normwise;
}

// The arithmetic of numerics.h compiled for the CPU.
int oz_residue(double x, int m) {
  const ozgemm::ResidueModulus c =
      ozgemm::residue_modulus(m, static_cast<uint32_t>((uint64_t{1} << 32) / m));
  const ozgemm::EntryPieces pieces = ozgemm::split_entry(x);
  const auto r = static_cast<int8_t>(ozgemm::balanced_residue<4>(pieces, c));
  // The shorter version must agree wherever it may be used.
  if (pieces.piece[3] == 0 &&
      static_cast<int8_t>(ozgemm::balanced_residue<3>(pieces, c)) != r) {
    return 1000;  // not an INT8, so the test fails
  }
  return r;
}

double oz_crt(int num_moduli, const uint32_t* residues, int shift) {
  const ozgemm::CrtTable& t = *ozgemm::find_crt_table(num_moduli);
  double product = 0, result = 0;
  for (int l = ozgemm::kLimbs - 1; l >= 0; --l) product = product * 0x1p32 + t.product[l];
  ozgemm::with_num_moduli(num_moduli, [&](auto n) {
    result = ozgemm::crt_to_double<n()>(t, residues, shift, 1.0 / product);
  });
  return result;
}

}  // extern "C"
