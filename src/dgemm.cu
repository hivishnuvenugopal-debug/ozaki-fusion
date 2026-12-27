// Runs the phases of the emulated DGEMM in order and manages the workspace.

#include "ozgemm/dgemm.h"

#include "kernels.h"
#include "ozgemm/kernel_variants.h"
#include "ozgemm/modular.h"

// Return from the calling function if a step fails.
#define OZGEMM_TRY(call)                        \
  do {                                          \
    const Status s_ = (call);                   \
    if (s_ != Status::kSuccess) return s_;      \
  } while (0)

namespace ozgemm {
namespace {

// Translate the error codes of CUDA and cuBLAS. Only a lack of memory is told apart,
// because the caller can do something about it.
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
  const Status status = from(cudaMalloc(&data_, bytes));
  if (status != Status::kSuccess) {
    // CUDA also stores the error. The caller gets it as the status, so remove it, or
    // the next function that asks for stored errors would report it again.
    data_ = nullptr;
    cudaGetLastError();
    return status;
  }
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
  if (loss_known_) {
    cudaEventSynchronize(loss_known_);  // the copy may still be running
    cudaEventDestroy(loss_known_);
  }
  cudaFreeHost(loss_);
}

// Create what every call needs, on the first call. The constructor cannot report errors.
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
  if (!loss_) {
    void* memory = nullptr;
    OZGEMM_TRY(from(cudaMallocHost(&memory, sizeof(double))));
    loss_ = static_cast<double*>(memory);
  }
  if (!loss_known_) OZGEMM_TRY(from(cudaEventCreate(&loss_known_)));
  return Status::kSuccess;
}

// Choose the memory layout for this shape and make the workspace large enough.
Status Dgemm::reserve(int m, int n, int k, const Options& options) {
  const size_t moduli = options.num_moduli;
  // Whole slices of the kernels. multiply() explains why that matters.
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
  size_t partial = scaling_workspace(m, k);
  if (scaling_workspace(n, k) > partial) partial = scaling_workspace(n, k);
  if (options.check_scaling) {
    if (loss_workspace(m, n, k) > partial) partial = loss_workspace(m, n, k);
    OZGEMM_TRY(loss_sums_.reserve(2 * k * sizeof(Loss) + sizeof(double)));
  }
  OZGEMM_TRY(partial_.reserve(partial));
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
  checked_ = false;
  num_events_ = 0;
  profiled_launches_ = 0;
  const CrtTable* table = find_crt_table(options.num_moduli);
  if (!table || m < 0 || n < 0 || k < 0 || k > kMaxInnerDim ||
      options.kernel_variant < Options::kAutomaticVariant ||
      options.kernel_variant >= kNumKernelVariants ||
      lda < (m > 1 ? m : 1) || ldb < (k > 1 ? k : 1) || ldc < (m > 1 ? m : 1)) {
    return Status::kInvalidArgument;
  }
  if (m == 0 || n == 0) return Status::kSuccess;
  if (!a || !b || !c) {
    // A and B are not needed if they do not take part in the result.
    if (!c || (k != 0 && alpha != 0.0)) return Status::kInvalidArgument;
  }
  // An error from before this call would look like one of its kernels having failed.
  cudaGetLastError();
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

  // Last, because the shifts are final now and nothing waits for the answer.
  if (options.check_scaling) {
    Loss* sums = loss_sums_.as<Loss>();
    double* worst = reinterpret_cast<double*>(sums + 2 * size_t(k));
    launch_loss(a, lda, b, ldb, m, n, k, shift_a_.as<int32_t>(), shift_b_.as<int32_t>(),
                partial_.as<void>(), sums, worst);
    OZGEMM_TRY(from(cudaMemcpyAsync(loss_, worst, sizeof(double),
                                    cudaMemcpyDeviceToHost)));
    OZGEMM_TRY(from(cudaEventRecord(loss_known_)));
  }
  const Status status = from(cudaGetLastError());
  checked_ = options.check_scaling && status == Status::kSuccess;
  return status;
}

Status Dgemm::multiply(int m, int n, int k, const Vectors& rows, const Vectors& columns,
                       const CrtTable& table, const Options& options) {
  // Step 2.
  launch_residues(rows, shift_a_.as<int32_t>(), table, res_a_.as<int8_t>(),
                  layout_.residue_ld, layout_.a_stride);
  launch_residues(columns, shift_b_.as<int32_t>(), table, res_b_.as<int8_t>(),
                  layout_.residue_ld, layout_.b_stride);
  OZGEMM_TRY(mark(options.profile));

  // Steps 3 and 4. Without fusion, the INT32 products are written to memory and read
  // again by the reduction. The fused kernel avoids this round trip.
  const int32_t one = 1, zero = 0;
  // cuBLAS 13.3 returns "not supported" for many INT8 shapes, even if all sizes
  // are multiples of 4 or 8. Tried on several thousand shapes, it accepted every
  // one with m and k multiples of 16 and any n, so round both up.
  //  k: up to residue_ld, a multiple of 64. The residues are followed by zeros up to
  //     there. The added products are 0 and cannot cause an overflow. Multiples of 16
  //     would do for correct results, but not for speed: the kernels work in slices of
  //     64 and take an incomplete one first. If it is 16 or 48 deep, all later slices
  //     start at an address that is not a multiple of 32 bytes, and the products take
  //     about 50% longer. cuBLAS shows the same slowdown.
  //  m: the added rows of A hold arbitrary values. Their results land in the
  //     padding rows of the product, which are never used.
  // The CUTLASS kernels read and write 16 bytes at a time and need the same padding.
  const int padded_m = round_up(m, 16), padded_k = layout_.residue_ld;
  const int variant = options.kernel_variant == Options::kAutomaticVariant
                          ? select_kernel_variant(m, n, k)
                          : options.kernel_variant;

  // Each launch computes the products for moduli q to q + count - 1.
  const int count = options.single_launch ? table.num_moduli : 1;
  for (int q = 0; q < table.num_moduli; q += count) {
    const ProductBatch batch{count, padded_m, n, padded_k,
                             res_a_.as<int8_t>() + q * layout_.a_stride,
                             int64_t(layout_.a_stride),
                             res_b_.as<int8_t>() + q * layout_.b_stride,
                             int64_t(layout_.b_stride), layout_.residue_ld,
                             int64_t(layout_.product_stride), layout_.product_ld};
    uint8_t* r = r8_.as<uint8_t>() + q * layout_.product_stride;
    if (options.backend == Backend::kFused) {
      if (!launch_fused(variant, batch, r, table, q)) return Status::kCudaError;
      OZGEMM_TRY(mark(options.profile));
      continue;
    }

    const size_t kept = options.keep_products ? q : 0;
    int32_t* p = p32_.as<int32_t>() + kept * layout_.product_stride;
    if (options.backend == Backend::kUnfused) {
      if (!launch_unfused(variant, batch, p)) return Status::kCudaError;
    } else {
      // The residues of A are stored transposed (k is contiguous).
      OZGEMM_TRY(from(cublasGemmStridedBatchedEx(
          handle_, CUBLAS_OP_T, CUBLAS_OP_N, batch.m, batch.n, batch.k, &one, batch.a,
          CUDA_R_8I, batch.ld_in, batch.a_stride, batch.b, CUDA_R_8I, batch.ld_in,
          batch.b_stride, &zero, p, CUDA_R_32I, batch.ld_out, batch.out_stride, count,
          CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT)));
    }
    OZGEMM_TRY(mark(options.profile));
    // The padding rows are reduced too. Their values are never used.
    launch_reduce(p, r, layout_.product_stride, count, table, q);
    OZGEMM_TRY(mark(options.profile));
  }
  return Status::kSuccess;
}

Status Dgemm::scaling_check(ScalingCheck* out) {
  *out = ScalingCheck{};
  if (!checked_) return Status::kSuccess;
  OZGEMM_TRY(from(cudaEventSynchronize(loss_known_)));
  out->checked = true;
  out->error = *loss_;
  // Written so that NaN, which should not occur, would give a warning.
  out->warning = !(out->error <= ScalingCheck::kLimit);
  return Status::kSuccess;
}

// The events were recorded by run() in the order in which the phases follow each other.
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
