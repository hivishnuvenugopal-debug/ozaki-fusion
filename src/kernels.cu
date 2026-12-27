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

// Entries that a thread loads before it uses the first one. The GPU continues after
// a load until its result is needed, so loads in a row wait for memory together.
constexpr int kBatch = 8;

constexpr int div_up(int a, int b) { return a / b + (a % b != 0); }

// ---- Step 1: exponents and norms ----------------------------------------------------
//
// The shift of a vector follows from its norm. Normally one pass over the matrix is
// enough: it finds the largest magnitude, which reveals NaN and Inf, and adds up
// the squares. For very large or very small entries the squares would overflow or
// vanish. Then a slower way is used, with one pass for the exponent and a second
// one for the squares relative to it.
//
// All of these are reductions along k for every vector. Vectors are cut into
// chunks that are reduced independently, because one thread per vector would leave
// most of the GPU idle. A small second kernel joins the chunks.

constexpr int kMaxRowChunk = 256;   // entries per thread for rows of A
constexpr int kMinRowChunk = 16;
constexpr int kColumnChunk = 4096;  // entries per block for columns of B

// Entries of a row that one thread adds up. Long chunks need fewer blocks and less
// work in the second kernel. But a small matrix would then be covered by a few
// blocks, on a few of the 108 processors (SMs) of the GPU. So shorten the chunks
// until there are about 512 blocks.
int row_chunk(int count, int k) {
  // Every chunk is a block in y, of which CUDA allows 65535. Only the check of the scaling
  // has vectors so long that this matters, because k is limited but m and n are not.
  const int least = max(kMinRowChunk, div_up(div_up(k, 65535), kBatch) * kBatch);
  const size_t entries = size_t(count) * k / (size_t(kThreads) * 512);
  if (entries >= kMaxRowChunk) return max(kMaxRowChunk, least);
  return max(static_cast<int>(entries) / kBatch * kBatch, least);
}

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

// Largest exponent for which the plain squares are safe. Sums stay below
// 2^17 * 2^802, and entries whose square vanishes are more than 2^100 times smaller
// than the largest one, so rounding up accounts for them.
constexpr int kMaxPlainExponent = 400;

// Maximum and plain sum of squares in one pass. Scaling by a power of two does not
// change any rounding, so the shifts are the same as with SquaredNorm.
struct MaxAndNorm {
  struct Value {
    uint64_t largest;
    double norm2;
  };
  __device__ static Value zero() { return {0, 0.0}; }
  __device__ static Value map(double x, int) {
    return {MaxMagnitude::map(x, 0), __dmul_ru(x, x)};
  }
  __device__ static Value join(Value a, Value b) {
    return {MaxMagnitude::join(a.largest, b.largest), __dadd_ru(a.norm2, b.norm2)};
  }
};

// Reduce the entries first, first + step, ... below `end` of a vector. Entries
// beyond the end count as 0, which changes neither a maximum nor a sum.
template <typename Op>
__device__ typename Op::Value reduce_entries(const double* vector, int64_t entry_step,
                                             int first, int end, int step, int e) {
  auto acc = Op::zero();
  for (int l = first; l < end; l += kBatch * step) {
    double x[kBatch];
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      const int at = l + i * step;
      x[i] = at < end ? vector[at * entry_step] : 0.0;
    }
#pragma unroll
    for (int i = 0; i < kBatch; ++i) acc = Op::join(acc, Op::map(x[i], e));
  }
  return acc;
}

// Rows of A. Neighbouring threads take neighbouring rows, which are adjacent in
// memory, and each thread walks along k.
template <typename Op>
__global__ void reduce_rows(Vectors x, int chunk, const int32_t* exponent,
                            typename Op::Value* partial) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= x.count) return;
  const int begin = blockIdx.y * chunk;
  partial[size_t(blockIdx.y) * x.count + v] =
      reduce_entries<Op>(x.data + v, x.entry_step, begin, min(x.k, begin + chunk), 1,
                         exponent ? exponent[v] : 0);
}

// Columns of B. All threads of a block share one column, whose entries are
// adjacent in memory. Their results are then joined in pairs.
template <typename Op>
__global__ void reduce_columns(Vectors x, int chunk, const int32_t* exponent,
                               typename Op::Value* partial) {
  __shared__ typename Op::Value shared[kThreads];
  const int v = blockIdx.x;
  const int begin = blockIdx.y * chunk;
  shared[threadIdx.x] = reduce_entries<Op>(
      x.data + v * x.vector_step, 1, begin + threadIdx.x, min(x.k, begin + chunk),
      kThreads, exponent ? exponent[v] : 0);
  for (int half = kThreads / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half) {
      shared[threadIdx.x] =
          Op::join(shared[threadIdx.x], shared[threadIdx.x + half]);
    }
  }
  if (threadIdx.x == 0) partial[size_t(blockIdx.y) * x.count + v] = shared[0];
}

// Entries along k that are reduced together, and the number of such chunks per vector.
int chunk_size(const Vectors& x) {
  return x.vector_step == 1 ? row_chunk(x.count, x.k) : kColumnChunk;
}
int num_chunks(const Vectors& x) { return div_up(x.k, chunk_size(x)); }

// First pass: reduce every chunk of every vector with Op, which is one of the three
// operations above. Chunk c of vector v goes to partial[c * x.count + v].
template <typename Op>
void launch_partial(const Vectors& x, const int32_t* exponent,
                    typename Op::Value* partial) {
  const int chunk = chunk_size(x);
  if (x.vector_step == 1) {
    const dim3 grid(div_up(x.count, kThreads), num_chunks(x));
    reduce_rows<Op><<<grid, kThreads>>>(x, chunk, exponent, partial);
  } else {
    const dim3 grid(x.count, num_chunks(x));
    reduce_columns<Op><<<grid, kThreads>>>(x, chunk, exponent, partial);
  }
}

// Second pass, one thread per vector: join its chunks. There is one kernel for each Op.
// This one turns maximum and norm into a shift and reports what makes it invalid.
__global__ void join_norms(const MaxAndNorm::Value* partial, int count, int chunks,
                           double limit, int32_t* shift, ScalingFlags* flags) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= count) return;
  auto total = MaxAndNorm::zero();
  for (int c = 0; c < chunks; ++c) {
    total = MaxAndNorm::join(total, partial[size_t(c) * count + v]);
  }
  if (total.largest == 0) {
    shift[v] = 0;  // zero vector: any shift works, the reference uses 0
    return;
  }
  // All threads that write a flag store the same value, so no atomic is needed.
  if (total.largest >= 0x7FF0000000000000ull) flags->not_finite = 1;
  if (abs(exponent_of(total.largest)) > kMaxPlainExponent) flags->extreme = 1;
  shift[v] = shift_from_ratio(__ddiv_rd(limit, total.norm2), 0);
}

// The slower way, first step: the largest exponent of each vector.
__global__ void join_exponents(const uint64_t* partial, int count, int chunks,
                               int32_t* exponent) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= count) return;
  uint64_t largest = 0;
  for (int c = 0; c < chunks; ++c) {
    largest = MaxMagnitude::join(largest, partial[size_t(c) * count + v]);
  }
  exponent[v] = largest == 0 ? kNoEntries : exponent_of(largest);
}

// The slower way, second step: the shift from the norm relative to that exponent.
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

// ---- Check of the scaling ---------------------------------------------------------------
//
// Two passes over each matrix, cut into the same chunks as above. The first adds up the
// scaled entries of A and of B for each l, over all rows or columns. The second weights
// the entries of each row of A with the sums of B, and the other way round.

// How to weight the entries of the vectors. The shift belongs to the vector if the vectors
// are rows of A or columns of B, and to the entry if they lie across. Without `weight`,
// the entries are only added up.
struct LossTerms {
  const int32_t* shift;
  bool shift_of_entry;
  const Loss* weight;
};

// Add up the entries first, first + step, ... below `end` of vector v.
__device__ Loss loss_of_entries(const Vectors& x, const LossTerms& terms, int v, int first,
                                int end, int step) {
  Loss sum{0.0, 0.0};
  const double* vector = x.data + v * x.vector_step;
  const int shift = terms.shift_of_entry ? 0 : terms.shift[v];
  for (int l = first; l < end; l += kBatch * step) {
    double value[kBatch];
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      const int at = l + i * step;
      value[i] = at < end ? vector[at * x.entry_step] : 0.0;
    }
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      const int at = l + i * step;
      if (at >= end) break;
      // An entry can be so small that scaling it gives 0. It must still count as cut off, so
      // use at least 2^-400. The product of two such numbers is not 0 in FP64, and next to
      // entries of ordinary size they do not matter.
      const double scaled = fabs(times_pow2(value[i], terms.shift_of_entry ? terms.shift[at]
                                                                           : shift));
      const double y = value[i] == 0 ? 0.0 : fmax(scaled, 0x1p-400);
      const double cut = y - trunc(y);  // exact
      if (terms.weight) {
        const Loss w = terms.weight[at];
        sum.size = fma(y, w.size, sum.size);
        sum.lost = fma(cut, w.size, fma(y, w.lost, sum.lost));
      } else {
        sum.size += y;
        sum.lost += cut;
      }
    }
  }
  return sum;
}

// Like reduce_rows and reduce_columns: one thread per chunk of a row, or one block per
// chunk of a column.
__global__ void loss_rows(Vectors x, LossTerms terms, int chunk, Loss* partial) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= x.count) return;
  const int begin = blockIdx.y * chunk;
  partial[size_t(blockIdx.y) * x.count + v] =
      loss_of_entries(x, terms, v, begin, min(x.k, begin + chunk), 1);
}
__global__ void loss_columns(Vectors x, LossTerms terms, int chunk, Loss* partial) {
  __shared__ Loss shared[kThreads];
  const int v = blockIdx.x, begin = blockIdx.y * chunk;
  shared[threadIdx.x] = loss_of_entries(x, terms, v, begin + threadIdx.x,
                                        min(x.k, begin + chunk), kThreads);
  for (int half = kThreads / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half) {
      shared[threadIdx.x].size += shared[threadIdx.x + half].size;
      shared[threadIdx.x].lost += shared[threadIdx.x + half].lost;
    }
  }
  if (threadIdx.x == 0) partial[size_t(blockIdx.y) * x.count + v] = shared[0];
}

// Join the chunks of each vector. Store the sums, or find the largest lost / size.
__global__ void join_loss(const Loss* partial, int count, int chunks, Loss* sums,
                          double* worst) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  Loss total{0.0, 0.0};
  if (v < count) {
    for (int c = 0; c < chunks; ++c) {
      total.size += partial[size_t(c) * count + v].size;
      total.lost += partial[size_t(c) * count + v].lost;
    }
    if (sums) sums[v] = total;
  }
  if (!worst || total.size == 0) return;  // without any product there is no error
  // For numbers >= 0, the order of the bit patterns is the order of the values.
  atomicMax(reinterpret_cast<unsigned long long*>(worst),
            static_cast<unsigned long long>(to_bits(total.lost / total.size)));
}

void launch_loss_pass(const Vectors& x, const LossTerms& terms, Loss* partial, Loss* sums,
                      double* worst) {
  const int chunk = chunk_size(x), chunks = num_chunks(x);
  if (x.vector_step == 1) {
    const dim3 grid(div_up(x.count, kThreads), chunks);
    loss_rows<<<grid, kThreads>>>(x, terms, chunk, partial);
  } else {
    const dim3 grid(x.count, chunks);
    loss_columns<<<grid, kThreads>>>(x, terms, chunk, partial);
  }
  join_loss<<<div_up(x.count, kThreads), kThreads>>>(partial, x.count, chunks, sums, worst);
}

// ---- Step 2: residues -----------------------------------------------------------------

struct ResidueConstants {
  int num_moduli;
  ResidueModulus modulus[kMaxModuli];
};

// Each thread converts 8 entries that follow each other along k and writes them
// as one 8-byte word per modulus. The threads of a warp cover kWarpVectors vectors,
// and the 8 warps of a block together kBlockVectors.
//   Rows of A:     a warp covers 4 rows x 64 entries, a block 16 rows x 128. A
//                  warp reads 4 adjacent doubles from each column, one sector.
//                  The block reads and writes whole cache lines of 128 bytes in
//                  both directions: 16 doubles per column, 128 residues per row.
//                  This also transposes A, so that k is contiguous in the output.
//   Columns of B:  one column x 256 entries per warp, 8 columns per block.
template <int kWarpVectors, int kBlockVectors, int kPieces>
__global__ void residue_kernel(Vectors x, const int32_t* shift,
                               ResidueConstants constants, int8_t* out, int ld,
                               size_t stride) {
  constexpr int kWarpWords = 32 / kWarpVectors;          // words along k
  constexpr int kBlockWords = kThreads / kBlockVectors;
  constexpr int kWarpsAcross = kBlockVectors / kWarpVectors;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int v = blockIdx.x * kBlockVectors + warp % kWarpsAcross * kWarpVectors +
                lane / kWarpWords;
  const int first = (blockIdx.y * kBlockWords + warp / kWarpsAcross * kWarpWords +
                     lane % kWarpWords) * 8;
  if (v >= x.count || first >= ld) return;

  // Load all entries before using the first one; see kBatch.
  double entry[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int l = first + i;
    // Entries added to fill the leading dimension are 0.
    entry[i] = l < x.k ? x.data[v * x.vector_step + l * x.entry_step] : 0.0;
  }
  const int s = shift[v];
  EntryPieces pieces[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) pieces[i] = split_entry(times_pow2(entry[i], s));

  uint64_t* target = reinterpret_cast<uint64_t*>(out + size_t(v) * ld + first);
  for (int q = 0; q < constants.num_moduli; ++q) {
    const ResidueModulus modulus = constants.modulus[q];
    uint32_t word[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      // Little endian: entry 0 comes first.
      word[i / 4] |= uint32_t{balanced_residue<kPieces>(pieces[i], modulus)}
                     << (8 * (i % 4));
    }
    target[q * (stride / 8)] = uint64_t{word[1]} << 32 | word[0];
  }
}

// ---- Step 4: modular reduction -----------------------------------------------------------

// Constants of the moduli that one launch covers.
struct ReduceConstants {
  uint32_t m[kMaxModuli], mu[kMaxModuli], offset[kMaxModuli];
};

// A thread reduces 4 consecutive entries and stores them as one word. A warp
// reads 512 bytes and writes 128. Threads step through the data, so that one
// launch handles any size with a limited number of blocks. The z index of a block
// is the number of the product, whose entries start at z * 4 * words.
__global__ void reduce_kernel(const int32_t* p, uint8_t* r, size_t words,
                              ReduceConstants constants) {
  const int q = blockIdx.z;
  const uint32_t m = constants.m[q], mu = constants.mu[q], offset = constants.offset[q];
  const int4* in = reinterpret_cast<const int4*>(p) + q * words;
  uint32_t* out = reinterpret_cast<uint32_t*>(r) + q * words;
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

// A thread computes 4 neighbouring entries of a column. Their residues for one
// modulus are 4 consecutive bytes, so one load fetches them together.
constexpr int kCrtRows = 4;

template <int kNumModuli>
__global__ void crt_kernel(const uint8_t* r, int ld, size_t stride, int m, int n,
                           int columns, const int32_t* shift_a,
                           const int32_t* shift_b, CrtTable table,
                           double inverse_product, double alpha, double beta,
                           double* c, int ldc) {
  const int first = (blockIdx.x * blockDim.x + threadIdx.x) * kCrtRows;
  if (first >= m) return;
  int s[kCrtRows];
#pragma unroll
  for (int i = 0; i < kCrtRows; ++i) s[i] = first + i < m ? shift_a[first + i] : 0;

  // A block handles several columns one after another.
  const int begin = blockIdx.y * columns;
  const int end = min(n, begin + columns);
  for (int j = begin; j < end; ++j) {
    // The leading dimension is a multiple of 64, so this never reads outside.
    const uint32_t* in =
        reinterpret_cast<const uint32_t*>(r + size_t(j) * ld + first);
    uint32_t word[kNumModuli];
#pragma unroll
    for (int q = 0; q < kNumModuli; ++q) word[q] = in[q * (stride / 4)];

#pragma unroll
    for (int i = 0; i < kCrtRows; ++i) {
      if (first + i >= m) break;
      uint32_t residue[kNumModuli];
#pragma unroll
      for (int q = 0; q < kNumModuli; ++q) residue[q] = (word[q] >> (8 * i)) & 0xFF;
      const double ab = crt_to_double<kNumModuli>(table, residue, s[i] + shift_b[j],
                                                  inverse_product);
      double& out = c[size_t(j) * ldc + first + i];
      // beta = 0 must not read C, which may hold NaN.
      out = beta == 0.0 ? alpha * ab : fma(alpha, ab, beta * out);
    }
  }
}

}  // namespace

// ---- Launch functions -------------------------------------------------------------------------

size_t scaling_workspace(int count, int k) {
  // Rows have the shortest chunks, and MaxAndNorm has the largest partial results.
  return size_t(count) * div_up(k, row_chunk(count, k)) * sizeof(MaxAndNorm::Value);
}

void launch_norms(const Vectors& x, double norm2_limit, void* partial, int32_t* shift,
                  ScalingFlags* flags) {
  auto* p = static_cast<MaxAndNorm::Value*>(partial);
  launch_partial<MaxAndNorm>(x, nullptr, p);
  join_norms<<<div_up(x.count, kThreads), kThreads>>>(p, x.count, num_chunks(x),
                                                       norm2_limit, shift, flags);
}

void launch_exponents(const Vectors& x, void* partial, int32_t* exponent) {
  auto* p = static_cast<uint64_t*>(partial);
  launch_partial<MaxMagnitude>(x, nullptr, p);
  join_exponents<<<div_up(x.count, kThreads), kThreads>>>(p, x.count, num_chunks(x),
                                                           exponent);
}

void launch_shifts(const Vectors& x, const int32_t* exponent, double norm2_limit,
                   void* partial, int32_t* shift) {
  auto* p = static_cast<double*>(partial);
  launch_partial<SquaredNorm>(x, exponent, p);
  join_shifts<<<div_up(x.count, kThreads), kThreads>>>(
      p, exponent, x.count, num_chunks(x), norm2_limit, shift);
}

size_t loss_workspace(int m, int n, int k) {
  // Rows have the shortest chunks. The vectors are the rows of A and B in one pass each,
  // and columns otherwise.
  const size_t rows_a = size_t(m) * div_up(k, row_chunk(m, k));
  const size_t rows_b = size_t(k) * div_up(n, row_chunk(k, n));
  const size_t columns_a = size_t(k) * div_up(m, kColumnChunk);
  const size_t columns_b = size_t(n) * div_up(k, kColumnChunk);
  return max(max(rows_a, rows_b), max(columns_a, columns_b)) * sizeof(Loss);
}

void launch_loss(const double* a, int lda, const double* b, int ldb, int m, int n, int k,
                 const int32_t* shift_a, const int32_t* shift_b, void* partial, Loss* sums,
                 double* worst) {
  auto* p = static_cast<Loss*>(partial);
  Loss *sums_a = sums, *sums_b = sums + k;
  cudaMemsetAsync(worst, 0, sizeof(double));
  // First pass: the vectors are the columns of A and the rows of B, one for each l.
  launch_loss_pass({a, k, m, lda, 1}, {shift_a, true, nullptr}, p, sums_a, nullptr);
  launch_loss_pass({b, k, n, 1, ldb}, {shift_b, true, nullptr}, p, sums_b, nullptr);
  // Second pass: the rows of A and the columns of B.
  launch_loss_pass(rows_of(a, m, k, lda), {shift_a, false, sums_b}, p, nullptr, worst);
  launch_loss_pass(columns_of(b, n, k, ldb), {shift_b, false, sums_a}, p, nullptr, worst);
}

void launch_residues(const Vectors& x, const int32_t* shift, const CrtTable& table,
                     int8_t* out, int ld, size_t stride) {
  ResidueConstants constants{};
  constants.num_moduli = table.num_moduli;
  for (int q = 0; q < table.num_moduli; ++q) {
    constants.modulus[q] = residue_modulus(table.modulus[q], table.barrett_mu[q]);
  }
  const bool short_entries = pieces_needed(table.num_moduli) == 3;
  if (x.vector_step == 1) {
    const dim3 grid(div_up(x.count, 16), div_up(ld, 128));
    const auto kernel =
        short_entries ? residue_kernel<4, 16, 3> : residue_kernel<4, 16, 4>;
    kernel<<<grid, kThreads>>>(x, shift, constants, out, ld, stride);
  } else {
    const dim3 grid(div_up(x.count, 8), div_up(ld, 256));
    const auto kernel =
        short_entries ? residue_kernel<1, 8, 3> : residue_kernel<1, 8, 4>;
    kernel<<<grid, kThreads>>>(x, shift, constants, out, ld, stride);
  }
}

void launch_reduce(const int32_t* p, uint8_t* r, size_t stride, int count,
                   const CrtTable& table, int first) {
  ReduceConstants constants{};
  for (int i = 0; i < count; ++i) {
    constants.m[i] = table.modulus[first + i];
    constants.mu[i] = table.barrett_mu[first + i];
    constants.offset[i] = table.barrett_offset[first + i];
  }
  const size_t words = stride / 4;
  const size_t blocks = (words + kThreads - 1) / kThreads;
  // At most 65535 blocks; larger inputs are covered by the loop in the kernel.
  const dim3 grid(static_cast<unsigned>(blocks < 65535 ? blocks : 65535), 1, count);
  reduce_kernel<<<grid, kThreads>>>(p, r, words, constants);
}

void launch_crt(const uint8_t* r, int ld, size_t stride, int m, int n,
                const int32_t* shift_a, const int32_t* shift_b,
                const CrtTable& table, double alpha, double beta, double* c,
                int ldc) {
  double product = 0;
  for (int l = kLimbs - 1; l >= 0; --l) product = product * 0x1p32 + table.product[l];
  const double inverse = 1.0 / product;
  // Up to 16 columns per block, but fewer for a small matrix, so that there are
  // enough blocks for all processors of the GPU. For a very wide matrix more, because
  // CUDA allows only 65535 blocks in y.
  const int row_blocks = div_up(m, kThreads * kCrtRows);
  const size_t wanted = size_t(row_blocks) * n / 1024;
  const int preferred = wanted < 1 ? 1 : wanted > 16 ? 16 : static_cast<int>(wanted);
  const int columns = max(preferred, div_up(n, 65535));
  const dim3 grid(row_blocks, div_up(n, columns));
  with_num_moduli(table.num_moduli, [&](auto num_moduli) {
    crt_kernel<num_moduli()><<<grid, kThreads>>>(r, ld, stride, m, n, columns, shift_a,
                                                 shift_b, table, inverse, alpha, beta,
                                                 c, ldc);
  });
}

}  // namespace ozgemm
