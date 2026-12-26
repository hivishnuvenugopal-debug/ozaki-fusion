// Runs the phases of the emulated DGEMM in order and manages the workspace.

#include "ozgemm/dgemm.h"

#include "kernels.h"
#include "ozgemm/modular.h"

// Return from the calling function if a step fails.
#define OZGEMM_TRY(call)                        \
  do {                                          \
    const Status s_ = (call);                   \
    if (s_ != Status::kSuccess) return s_;      \
  } while (0)

namespace ozgemm {
namespace {

Status from(cudaError_t e) {
  if (e == cudaSuccess) return Status::kSuccess;
  return e == cudaErrorMemoryAllocation ? Status::kOutOfMemory : Status::kCudaError;
}

Status from(cublasStatus_t e) {
  if (e == CUBLAS_STATUS_SUCCESS) return Status::kSuccess;
  return e == CUBLAS_STATUS_ALLOC_FAILED ? Status::kOutOfMemory
                                         : Status::kCublasError;
}

int round_up(int x, int multiple) { return (x + multiple - 1) / multiple * multiple; }

}  // namespace

const char* status_text(Status s) {
  switch (s) {
    case Status::kSuccess: return "success";
    case Status::kInvalidArgument: return "invalid argument";
    case Status::kOutOfMemory: return "out of GPU memory";
    case Status::kCudaError: return "CUDA error";
    case Status::kCublasError: return "cuBLAS error";
  }
  return "unknown";
}

const char* backend_name(Backend b) {
  switch (b) {
    case Backend::kCublas: return "cublas";
    case Backend::kUnfused: return "unfused";
    case Backend::kFused: return "fused";
  }
  return "unknown";
}

Status DeviceBuffer::reserve(size_t bytes) {
  if (bytes <= bytes_) return Status::kSuccess;
  // Release first, so that old and new memory are not needed at the same time.
  OZGEMM_TRY(from(cudaFree(data_)));
  data_ = nullptr;
  bytes_ = 0;
  OZGEMM_TRY(from(cudaMalloc(&data_, bytes)));
  bytes_ = bytes;
  return Status::kSuccess;
}

Dgemm::~Dgemm() {
  if (handle_) cublasDestroy(handle_);
  for (cudaEvent_t e : events_) {
    if (e) cudaEventDestroy(e);
  }
  if (scaled_) {
    cudaEventSynchronize(scaled_);  // the kernels may still write the flags
    cudaEventDestroy(scaled_);
  }
  cudaFreeHost(flags_);
}

Status Dgemm::init() {
  if (!handle_) OZGEMM_TRY(from(cublasCreate(&handle_)));
  if (!flags_) {
    // CPU memory that kernels can write to directly. The CPU then only has to wait
    // for an event, without a separate copy.
    void* memory = nullptr;
    OZGEMM_TRY(from(cudaMallocHost(&memory, sizeof(ScalingFlags))));
    flags_ = static_cast<ScalingFlags*>(memory);
  }
  if (!scaled_) OZGEMM_TRY(from(cudaEventCreate(&scaled_)));
  return Status::kSuccess;
}

Status Dgemm::reserve(int m, int n, int k, const Options& options) {
  const size_t moduli = options.num_moduli;
  layout_.residue_ld = round_up(k, 64);
  // Room for the rows that are added to make m a multiple of 16; see run().
  layout_.a_stride = size_t(layout_.residue_ld) * round_up(m, 16);
  layout_.b_stride = size_t(layout_.residue_ld) * n;
  layout_.product_ld = round_up(m, 64);
  layout_.product_stride = size_t(layout_.product_ld) * n;

  // INT32 products: none, one that is reused, or one per modulus.
  const size_t kept = options.backend == Backend::kFused ? 0
                      : options.keep_products || options.single_launch ? moduli
                                                                       : 1;
  const size_t partial_a = scaling_workspace(m, k), partial_b = scaling_workspace(n, k);
  OZGEMM_TRY(partial_.reserve(partial_a > partial_b ? partial_a : partial_b));
  OZGEMM_TRY(shift_a_.reserve(m * sizeof(int32_t)));
  OZGEMM_TRY(shift_b_.reserve(n * sizeof(int32_t)));
  OZGEMM_TRY(res_a_.reserve(moduli * layout_.a_stride));
  OZGEMM_TRY(res_b_.reserve(moduli * layout_.b_stride));
  OZGEMM_TRY(p32_.reserve(kept * layout_.product_stride * sizeof(int32_t)));
  return r8_.reserve(moduli * layout_.product_stride);
}

Status Dgemm::mark(bool profile) {
  if (!profile) return Status::kSuccess;
  cudaEvent_t& e = events_[num_events_++];
  if (!e) OZGEMM_TRY(from(cudaEventCreate(&e)));
  return from(cudaEventRecord(e));
}

Status Dgemm::run(int m, int n, int k, double alpha, const double* a, int lda,
                  const double* b, int ldb, double beta, double* c, int ldc,
                  const Options& options) {
  used_native_ = false;
  num_events_ = 0;
  profiled_launches_ = 0;
  const CrtTable* table = find_crt_table(options.num_moduli);
  if (!table || m < 0 || n < 0 || k < 0 || k > kMaxInnerDim ||
      lda < (m > 1 ? m : 1) || ldb < (k > 1 ? k : 1) || ldc < (m > 1 ? m : 1)) {
    return Status::kInvalidArgument;
  }
  if (m == 0 || n == 0) return Status::kSuccess;
  if (!a || !b || !c) {
    // A and B are not needed if they do not take part in the result.
    if (!c || (k != 0 && alpha != 0.0)) return Status::kInvalidArgument;
  }
  OZGEMM_TRY(init());

  auto native = [&] {
    used_native_ = true;
    return from(cublasDgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, a,
                            lda, b, ldb, &beta, c, ldc));
  };
  // Without a product, only C = beta * C remains. Native DGEMM handles it.
  if (k == 0 || alpha == 0.0) return native();

  OZGEMM_TRY(reserve(m, n, k, options));
  const Vectors rows = rows_of(a, m, k, lda);
  const Vectors columns = columns_of(b, n, k, ldb);

  // Step 1. The kernels also report NaN, Inf and extreme magnitudes. Waiting here
  // for that report would leave the GPU idle, which matters for small matrices.
  // So start the next steps at once and look at the report before C is changed.
  // In the rare case that something was found, their results are thrown away.
  OZGEMM_TRY(mark(options.profile));
  // An earlier call that failed may not have waited for its kernels.
  OZGEMM_TRY(from(cudaEventSynchronize(scaled_)));
  *flags_ = ScalingFlags{};
  launch_norms(rows, table->norm2_limit, partial_.as<void>(), shift_a_.as<int32_t>(),
               flags_);
  launch_norms(columns, table->norm2_limit, partial_.as<void>(),
               shift_b_.as<int32_t>(), flags_);
  OZGEMM_TRY(from(cudaEventRecord(scaled_)));
  OZGEMM_TRY(mark(options.profile));
  OZGEMM_TRY(multiply(m, n, k, rows, columns, *table, options));

  OZGEMM_TRY(from(cudaEventSynchronize(scaled_)));
  OZGEMM_TRY(from(cudaGetLastError()));
  if (flags_->not_finite) {
    num_events_ = 0;
    return native();
  }
  if (flags_->extreme) {
    // Scale again in the way that works for all numbers. The time of the first
    // attempt is counted as scaling, because event 0 stays the start.
    if (options.profile) num_events_ = 1;
    OZGEMM_TRY(exponent_.reserve((m > n ? m : n) * sizeof(int32_t)));
    int32_t* exponent = exponent_.as<int32_t>();
    launch_exponents(rows, partial_.as<void>(), exponent);
    launch_shifts(rows, exponent, table->norm2_limit, partial_.as<void>(),
                  shift_a_.as<int32_t>());
    launch_exponents(columns, partial_.as<void>(), exponent);
    launch_shifts(columns, exponent, table->norm2_limit, partial_.as<void>(),
                  shift_b_.as<int32_t>());
    OZGEMM_TRY(mark(options.profile));
    OZGEMM_TRY(multiply(m, n, k, rows, columns, *table, options));
  }

  // Steps 5 and 6.
  launch_crt(r8_.as<uint8_t>(), layout_.product_ld, layout_.product_stride, m, n,
             shift_a_.as<int32_t>(), shift_b_.as<int32_t>(), *table, alpha, beta, c,
             ldc);
  OZGEMM_TRY(mark(options.profile));
  if (options.profile) {
    profiled_launches_ = options.single_launch ? 1 : table->num_moduli;
    profiled_fused_ = options.backend == Backend::kFused;
  }
  return from(cudaGetLastError());
}

Status Dgemm::multiply(int m, int n, int k, const Vectors& rows, const Vectors& columns,
                       const CrtTable& table, const Options& options) {
  // Step 2.
  launch_residues(rows, shift_a_.as<int32_t>(), table, res_a_.as<int8_t>(),
                  layout_.residue_ld, layout_.a_stride);
  launch_residues(columns, shift_b_.as<int32_t>(), table, res_b_.as<int8_t>(),
                  layout_.residue_ld, layout_.b_stride);
  OZGEMM_TRY(mark(options.profile));

  // Steps 3 and 4 for each modulus. Without fusion, the INT32 product is written to
  // memory and read again by the reduction. The fused kernel avoids this round trip.
  const int32_t one = 1, zero = 0;
  // cuBLAS 13.3 returns "not supported" for many INT8 shapes, even if all sizes
  // are multiples of 4 or 8. Tried on several thousand shapes, it accepted every
  // one with m and k multiples of 16 and any n, so round both up.
  //  k: the residues are followed by zeros up to residue_ld. The added products
  //     are 0 and cannot cause an overflow.
  //  m: the added rows of A hold arbitrary values. Their results land in the
  //     padding rows of the product, which are never used.
  // The CUTLASS kernels read and write 16 bytes at a time and need the same padding.
  const int padded_m = round_up(m, 16), padded_k = round_up(k, 16);
  if (options.single_launch) {
    const ProductBatch batch{padded_m, n, padded_k,
                             res_a_.as<int8_t>(), layout_.a_stride,
                             res_b_.as<int8_t>(), layout_.b_stride, layout_.residue_ld,
                             layout_.product_stride, layout_.product_ld};
    uint8_t* r = r8_.as<uint8_t>();
    if (options.backend == Backend::kFused) {
      if (!launch_fused_products(batch, r, table)) return Status::kCudaError;
      return mark(options.profile);
    }
    int32_t* p = p32_.as<int32_t>();
    if (options.backend == Backend::kUnfused) {
      if (!launch_unfused_products(batch, p, table)) return Status::kCudaError;
    } else {
      OZGEMM_TRY(from(cublasGemmStridedBatchedEx(
          handle_, CUBLAS_OP_T, CUBLAS_OP_N, padded_m, n, padded_k, &one, batch.a,
          CUDA_R_8I, layout_.residue_ld, batch.a_stride, batch.b, CUDA_R_8I,
          layout_.residue_ld, batch.b_stride, &zero, p, CUDA_R_32I, layout_.product_ld,
          batch.out_stride, table.num_moduli, CUBLAS_COMPUTE_32I,
          CUBLAS_GEMM_DEFAULT)));
    }
    OZGEMM_TRY(mark(options.profile));
    // The padding rows are reduced too. Their values are never used.
    launch_reduce_all(p, r, layout_.product_stride, table);
    return mark(options.profile);
  }

  for (int q = 0; q < table.num_moduli; ++q) {
    const int8_t* res_a = res_a_.as<int8_t>() + q * layout_.a_stride;
    const int8_t* res_b = res_b_.as<int8_t>() + q * layout_.b_stride;
    uint8_t* r = r8_.as<uint8_t>() + q * layout_.product_stride;
    if (options.backend == Backend::kFused) {
      if (!launch_fused_product(padded_m, n, padded_k, res_a, res_b,
                                layout_.residue_ld, r, layout_.product_ld, table,
                                q)) {
        return Status::kCudaError;
      }
      OZGEMM_TRY(mark(options.profile));
      continue;
    }

    const size_t kept = options.keep_products ? q : 0;
    int32_t* p = p32_.as<int32_t>() + kept * layout_.product_stride;
    if (options.backend == Backend::kUnfused) {
      if (!launch_unfused_product(padded_m, n, padded_k, res_a, res_b,
                                  layout_.residue_ld, p, layout_.product_ld)) {
        return Status::kCudaError;
      }
    } else {
      // The residues of A are stored transposed (k is contiguous).
      OZGEMM_TRY(from(cublasGemmEx(
          handle_, CUBLAS_OP_T, CUBLAS_OP_N, padded_m, n, padded_k, &one, res_a,
          CUDA_R_8I, layout_.residue_ld, res_b, CUDA_R_8I, layout_.residue_ld, &zero,
          p, CUDA_R_32I, layout_.product_ld, CUBLAS_COMPUTE_32I,
          CUBLAS_GEMM_DEFAULT)));
    }
    OZGEMM_TRY(mark(options.profile));
    // The padding rows are reduced too. Their values are never used.
    launch_reduce(p, r, layout_.product_stride, table.modulus[q],
                  table.barrett_mu[q], table.barrett_offset[q]);
    OZGEMM_TRY(mark(options.profile));
  }

  return Status::kSuccess;
}

Status Dgemm::phase_times(PhaseTimes* out) {
  if (profiled_launches_ == 0) return Status::kInvalidArgument;
  OZGEMM_TRY(from(cudaEventSynchronize(events_[num_events_ - 1])));
  Status status = Status::kSuccess;
  auto seconds = [&](int first, int last) {
    float ms = 0;
    const Status s = from(cudaEventElapsedTime(&ms, events_[first], events_[last]));
    if (s != Status::kSuccess) status = s;
    return ms * 1e-3;
  };
  *out = PhaseTimes{};
  out->scale = seconds(0, 1);
  out->residues = seconds(1, 2);
  int e = 2;
  for (int q = 0; q < profiled_launches_; ++q) {
    out->gemm += seconds(e, e + 1);
    ++e;
    if (!profiled_fused_) {
      out->reduce += seconds(e, e + 1);
      ++e;
    }
  }
  out->crt = seconds(e, e + 1);
  out->total = seconds(0, e + 1);
  return status;
}

}  // namespace ozgemm
