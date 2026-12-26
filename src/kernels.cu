// GPU kernels for scaling, residues, modular reduction and reconstruction.
//
// Performance here is about memory access. A100 memory is read and written in
// sectors of 32 bytes, so the threads of a warp are arranged such that together
// they always use whole sectors.

#include "kernels.h"

#include <cuda_runtime.h>

#include <climits>

#include "ozgemm/numerics.h"

namespace ozgemm {
namespace {

constexpr int kThreads = 256;  // threads per block, 8 warps

constexpr int div_up(int a, int b) { return a / b + (a % b != 0); }

// ---- Step 1: exponents and norms ----------------------------------------------------
//
// Both are reductions along k for every vector: first the maximum, then a sum.
// Vectors are cut into chunks that are reduced independently, because one thread
// per vector would leave most of the GPU idle. A small second kernel joins the
// chunks.

constexpr int kRowChunk = 256;     // entries per thread for rows of A
constexpr int kColumnChunk = 4096;  // entries per block for columns of B

constexpr int kNoEntries = INT_MIN;  // exponent of a vector that is all zero

// Compare magnitudes as integers. For doubles without the sign bit, integer
// order equals numerical order, and Inf and NaN are above all finite numbers.
// One maximum therefore gives the exponent and finds NaN and Inf.
struct MaxMagnitude {
  using Value = uint64_t;
  __device__ static Value zero() { return 0; }
  __device__ static Value map(double x, int) {
    return to_bits(x) & 0x7FFFFFFFFFFFFFFFull;
  }
  __device__ static Value join(Value a, Value b) { return a > b ? a : b; }
};

// Sum of squares relative to the largest exponent, so that it cannot overflow.
// Every operation rounds up, which makes the result an upper bound of the true
// norm. The bound for the CRT range therefore holds in spite of rounding.
struct SquaredNorm {
  using Value = double;
  __device__ static Value zero() { return 0.0; }
  __device__ static Value map(double x, int exponent) {
    if (exponent == kNoEntries) return 0.0;
    const int e = -exponent, half = e >> 1;  // two factors, see times_pow2
    const double y =
        __dmul_ru(__dmul_ru(fabs(x), pow2(half)), pow2(e - half));
    return __dmul_ru(y, y);
  }
  __device__ static Value join(Value a, Value b) { return __dadd_ru(a, b); }
};

// Rows of A. Neighbouring threads take neighbouring rows, which are adjacent in
// memory, and each thread walks along k.
template <typename Op>
__global__ void reduce_rows(Vectors x, const int32_t* exponent,
                            typename Op::Value* partial) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= x.count) return;
  const int e = exponent ? exponent[v] : 0;
  const int begin = blockIdx.y * kRowChunk;
  const int end = min(x.k, begin + kRowChunk);
  auto acc = Op::zero();
  for (int l = begin; l < end; ++l) {
    acc = Op::join(acc, Op::map(x.data[v + l * x.entry_step], e));
  }
  partial[size_t(blockIdx.y) * x.count + v] = acc;
}

// Columns of B. All threads of a block share one column, whose entries are
// adjacent in memory. Their results are then joined in pairs.
template <typename Op>
__global__ void reduce_columns(Vectors x, const int32_t* exponent,
                               typename Op::Value* partial) {
  __shared__ typename Op::Value shared[kThreads];
  const int v = blockIdx.x;
  const int e = exponent ? exponent[v] : 0;
  const int begin = blockIdx.y * kColumnChunk;
  const int end = min(x.k, begin + kColumnChunk);
  const double* column = x.data + v * x.vector_step;
  auto acc = Op::zero();
  for (int l = begin + threadIdx.x; l < end; l += kThreads) {
    acc = Op::join(acc, Op::map(column[l], e));
  }
  shared[threadIdx.x] = acc;
  for (int half = kThreads / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half) {
      shared[threadIdx.x] =
          Op::join(shared[threadIdx.x], shared[threadIdx.x + half]);
    }
  }
  if (threadIdx.x == 0) partial[size_t(blockIdx.y) * x.count + v] = shared[0];
}

int num_chunks(const Vectors& x) {
  return div_up(x.k, x.vector_step == 1 ? kRowChunk : kColumnChunk);
}

template <typename Op>
void launch_partial(const Vectors& x, const int32_t* exponent,
                    typename Op::Value* partial) {
  if (x.vector_step == 1) {
    const dim3 grid(div_up(x.count, kThreads), num_chunks(x));
    reduce_rows<Op><<<grid, kThreads>>>(x, exponent, partial);
  } else {
    const dim3 grid(x.count, num_chunks(x));
    reduce_columns<Op><<<grid, kThreads>>>(x, exponent, partial);
  }
}

__global__ void join_exponents(const uint64_t* partial, int count, int chunks,
                               int32_t* exponent, int32_t* flag) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= count) return;
  uint64_t largest = 0;
  for (int c = 0; c < chunks; ++c) {
    largest = MaxMagnitude::join(largest, partial[size_t(c) * count + v]);
  }
  // All threads that write store the same value, so no atomic is needed.
  if (largest >= 0x7FF0000000000000ull) *flag = 1;
  exponent[v] = largest == 0 ? kNoEntries : exponent_of(largest);
}

__global__ void join_shifts(const double* partial, const int32_t* exponent,
                            int count, int chunks, double limit,
                            int32_t* shift) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= count) return;
  if (exponent[v] == kNoEntries) {
    shift[v] = 0;  // zero vector: any shift works, the reference uses 0
    return;
  }
  double norm2 = 0;
  for (int c = 0; c < chunks; ++c) {
    norm2 = SquaredNorm::join(norm2, partial[size_t(c) * count + v]);
  }
  shift[v] = shift_from_ratio(__ddiv_rd(limit, norm2), exponent[v]);
}

// ---- Step 2: residues -----------------------------------------------------------------

struct ResidueConstants {
  int num_moduli;
  double modulus[kMaxModuli];
  double inverse[kMaxModuli];
};

// Each thread converts 8 entries that follow each other along k and writes them
// as one 8-byte word per modulus. Groups of kWords threads cover 8 * kWords
// consecutive entries of one vector.
//   Rows of A:     kWords = 8. A warp covers 4 rows x 64 entries. It reads 4
//                  adjacent doubles from each column (one sector) and writes 64
//                  consecutive bytes per row (two sectors). This also transposes
//                  A, so that k is contiguous in the output.
//   Columns of B:  kWords = 32, one column per warp.
template <int kWords>
__global__ void residue_kernel(Vectors x, const int32_t* shift,
                               ResidueConstants constants, int8_t* out, int ld,
                               size_t stride) {
  const int v = blockIdx.x * (kThreads / kWords) + threadIdx.x / kWords;
  const int first = (blockIdx.y * kWords + threadIdx.x % kWords) * 8;
  if (v >= x.count || first >= ld) return;

  // The scaled entries stay in FP64. They can exceed the INT64 range.
  double entry[8];
  const int s = shift[v];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int l = first + i;
    // Entries added to fill the leading dimension are 0.
    entry[i] = l < x.k ? scale_entry(x.data[v * x.vector_step + l * x.entry_step], s)
                       : 0.0;
  }
  uint64_t* target = reinterpret_cast<uint64_t*>(out + size_t(v) * ld + first);
  for (int q = 0; q < constants.num_moduli; ++q) {
    const double m = constants.modulus[q], inverse = constants.inverse[q];
    uint64_t word = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint8_t r =
          static_cast<uint8_t>(balanced_residue(entry[i], m, inverse));
      word |= uint64_t{r} << (8 * i);  // little endian: entry 0 comes first
    }
    target[q * (stride / 8)] = word;
  }
}

// ---- Step 4: modular reduction -----------------------------------------------------------

// A thread reduces 4 consecutive entries and stores them as one word. A warp
// reads 512 bytes and writes 128. Threads step through the data, so that one
// launch handles any size with a limited number of blocks.
__global__ void reduce_kernel(const int32_t* p, uint8_t* r, size_t words,
                              uint32_t m, uint32_t mu, uint32_t offset) {
  const int4* in = reinterpret_cast<const int4*>(p);
  uint32_t* out = reinterpret_cast<uint32_t*>(r);
  const size_t step = size_t(gridDim.x) * blockDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
       i += step) {
    const int4 v = in[i];
    out[i] = reduce_product(v.x, m, mu, offset) |
             reduce_product(v.y, m, mu, offset) << 8 |
             reduce_product(v.z, m, mu, offset) << 16 |
             reduce_product(v.w, m, mu, offset) << 24;
  }
}

// ---- Steps 5 and 6: reconstruction ----------------------------------------------------------

constexpr int kCrtColumns = 16;  // columns handled one after another by a block

template <int L>
__global__ void crt_kernel(const uint8_t* r, int ld, size_t stride, int m, int n,
                           const int32_t* shift_a, const int32_t* shift_b,
                           CrtTable table, double inverse_product, double alpha,
                           double beta, double* c, int ldc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  const int s = shift_a[i];
  const int begin = blockIdx.y * kCrtColumns;
  const int end = min(n, begin + kCrtColumns);
  for (int j = begin; j < end; ++j) {
    uint32_t residue[kMaxModuli];
    const uint8_t* in = r + size_t(j) * ld + i;
    for (int q = 0; q < table.num_moduli; ++q) residue[q] = in[q * stride];
    const double ab =
        crt_to_double<L>(table, residue, s + shift_b[j], inverse_product);
    double& out = c[size_t(j) * ldc + i];
    // beta = 0 must not read C, which may hold NaN.
    out = beta == 0.0 ? alpha * ab : fma(alpha, ab, beta * out);
  }
}

}  // namespace

// ---- Launch functions -------------------------------------------------------------------------

size_t scaling_workspace(int count, int k) {
  return size_t(count) * div_up(k, kRowChunk);  // the smaller chunk needs more
}

void launch_exponents(const Vectors& x, uint64_t* partial, int32_t* exponent,
                      int32_t* flag) {
  launch_partial<MaxMagnitude>(x, nullptr, partial);
  join_exponents<<<div_up(x.count, kThreads), kThreads>>>(
      partial, x.count, num_chunks(x), exponent, flag);
}

void launch_shifts(const Vectors& x, const int32_t* exponent, double norm2_limit,
                   double* partial, int32_t* shift) {
  launch_partial<SquaredNorm>(x, exponent, partial);
  join_shifts<<<div_up(x.count, kThreads), kThreads>>>(
      partial, exponent, x.count, num_chunks(x), norm2_limit, shift);
}

void launch_residues(const Vectors& x, const int32_t* shift, const CrtTable& table,
                     int8_t* out, int ld, size_t stride) {
  ResidueConstants constants{};
  constants.num_moduli = table.num_moduli;
  for (int q = 0; q < table.num_moduli; ++q) {
    constants.modulus[q] = table.modulus[q];
    constants.inverse[q] = 1.0 / table.modulus[q];
  }
  if (x.vector_step == 1) {
    const dim3 grid(div_up(x.count, kThreads / 8), div_up(ld, 64));
    residue_kernel<8><<<grid, kThreads>>>(x, shift, constants, out, ld, stride);
  } else {
    const dim3 grid(div_up(x.count, kThreads / 32), div_up(ld, 256));
    residue_kernel<32><<<grid, kThreads>>>(x, shift, constants, out, ld, stride);
  }
}

void launch_reduce(const int32_t* p, uint8_t* r, size_t count, uint32_t m,
                   uint32_t mu, uint32_t offset) {
  const size_t words = count / 4;
  const size_t blocks = (words + kThreads - 1) / kThreads;
  // At most 65536 blocks; larger inputs are covered by the loop in the kernel.
  reduce_kernel<<<static_cast<int>(blocks < 65536 ? blocks : 65536), kThreads>>>(
      p, r, words, m, mu, offset);
}

void launch_crt(const uint8_t* r, int ld, size_t stride, int m, int n,
                const int32_t* shift_a, const int32_t* shift_b,
                const CrtTable& table, double alpha, double beta, double* c,
                int ldc) {
  double product = 0;
  for (int l = kLimbs - 1; l >= 0; --l) product = product * 0x1p32 + table.product[l];
  const double inverse = 1.0 / product;
  const dim3 grid(div_up(m, kThreads), div_up(n, kCrtColumns));
  auto launch = [&](auto kernel) {
    kernel<<<grid, kThreads>>>(r, ld, stride, m, n, shift_a, shift_b, table,
                               inverse, alpha, beta, c, ldc);
  };
  // Fewer limbs are faster, so use only as many as the moduli need.
  switch (limbs_needed(table.num_moduli)) {
    case 4: launch(crt_kernel<4>); break;
    case 5: launch(crt_kernel<5>); break;
    default: launch(crt_kernel<6>); break;
  }
}

}  // namespace ozgemm
