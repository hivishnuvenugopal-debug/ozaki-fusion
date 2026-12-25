// Checks the generated CRT constants. CPU only.
//
// The constants are produced by Python, so this test recomputes every property
// in C++ from the moduli alone. An error in the generator, in the limb order or
// in the header would therefore not go unnoticed.

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>

#include "ozgemm/crt_table.h"
#include "ozgemm/modular.h"

namespace {

using ozgemm::CrtTable;
using ozgemm::kLimbs;

int failures = 0;

// Report a failed condition and continue, so one run shows all problems.
#define EXPECT(cond, n)                                                  \
  do {                                                                   \
    if (!(cond)) {                                                       \
      ++failures;                                                        \
      std::printf("line %d, N = %d: %s\n", __LINE__, n, #cond);          \
    }                                                                    \
  } while (0)

// ---- Minimal large-integer arithmetic on 32-bit limbs -------------------------

using Big = std::array<uint32_t, kLimbs>;

Big load(const uint32_t* p) {
  Big x;
  for (int i = 0; i < kLimbs; ++i) x[i] = p[i];
  return x;
}

// x mod m, processing limbs from the top like long division by hand.
uint32_t mod_small(const Big& x, uint32_t m) {
  uint64_t r = 0;
  for (int i = kLimbs - 1; i >= 0; --i) r = ((r << 32) | x[i]) % m;
  return static_cast<uint32_t>(r);
}

// acc += x * f. Returns the carry out of the top limb, which must be 0.
uint32_t add_multiple(Big& acc, const Big& x, uint32_t f) {
  uint64_t carry = 0;
  for (int i = 0; i < kLimbs; ++i) {
    carry += uint64_t{x[i]} * f + acc[i];  // cannot overflow 64 bits
    acc[i] = static_cast<uint32_t>(carry);
    carry >>= 32;
  }
  return static_cast<uint32_t>(carry);
}

// -1, 0 or 1 for a < b, a == b, a > b.
int compare(const Big& a, const Big& b) {
  for (int i = kLimbs - 1; i >= 0; --i) {
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  }
  return 0;
}

// a -= b, for a >= b.
void subtract(Big& a, const Big& b) {
  int64_t borrow = 0;
  for (int i = 0; i < kLimbs; ++i) {
    const int64_t d = int64_t{a[i]} - b[i] + borrow;
    a[i] = static_cast<uint32_t>(d);
    borrow = d < 0 ? -1 : 0;
  }
}

Big shift_left(const Big& a, int bits) {
  Big r{};
  add_multiple(r, a, uint32_t{1} << bits);
  return r;
}

// Sum of limbs as long double, only for a coarse size comparison.
long double approx(const Big& x) {
  long double v = 0;
  for (int i = kLimbs - 1; i >= 0; --i) v = v * 4294967296.0L + x[i];
  return v;
}

// ---- Checks ---------------------------------------------------------------------

void check_moduli(const CrtTable& t, int n) {
  EXPECT(t.num_moduli == n, n);
  for (int q = 0; q < ozgemm::kMaxModuli; ++q) {
    if (q >= n) {
      EXPECT(t.modulus[q] == 0, n);
      continue;
    }
    // Balanced residues modulo m must fit INT8.
    EXPECT(t.modulus[q] >= 2 && t.modulus[q] <= 256, n);
    for (int p = 0; p < q; ++p) {
      EXPECT(std::gcd(t.modulus[p], t.modulus[q]) == 1, n);
    }
  }
}

void check_large_constants(const CrtTable& t, int n) {
  // M must equal the product of the moduli.
  Big m{};
  m[0] = 1;
  for (int q = 0; q < n; ++q) {
    Big next{};
    EXPECT(add_multiple(next, m, t.modulus[q]) == 0, n);
    m = next;
  }
  EXPECT(m == load(t.product), n);

  // H = floor((M - 1) / 2) means 2H + 1 = M for odd M and 2H + 2 = M for even M.
  // All sets contain 256, so M is even.
  Big twice{};
  twice[0] = 2;
  add_multiple(twice, load(t.max_abs_result), 2);
  EXPECT(twice == m, n);

  // Each weight is 1 modulo its own modulus, 0 modulo the others, and below M.
  for (int q = 0; q < n; ++q) {
    const Big w = load(t.weight[q]);
    EXPECT(compare(w, m) < 0, n);
    for (int p = 0; p < n; ++p) {
      EXPECT(mod_small(w, t.modulus[p]) == (p == q ? 1u : 0u), n);
    }
  }
}

// norm2_limit must be the largest double that does not exceed H.
void check_norm_limit(const CrtTable& t, int n) {
  const Big h = load(t.max_abs_result);
  // Convert an integral double exactly to limbs, by splitting off high digits.
  auto to_big = [](double v) {
    Big x{};
    for (int i = kLimbs - 1; i >= 0; --i) {
      const double limb = std::floor(std::ldexp(v, -32 * i));
      x[i] = static_cast<uint32_t>(limb);
      v -= std::ldexp(limb, 32 * i);  // exact: removes the leading bits
    }
    return x;
  };
  EXPECT(compare(to_big(std::floor(t.norm2_limit)), h) <= 0, n);
  const double next = std::nextafter(t.norm2_limit, INFINITY);
  // For small H the next double is not an integer, so compare rounded up.
  EXPECT(compare(to_big(std::ceil(next)), h) > 0, n);
  EXPECT(t.norm2_limit == std::floor(t.norm2_limit), n);
}

// Full CRT on random numbers and on the ends of the valid range.
void check_reconstruction(const CrtTable& t, int n, std::mt19937& rng) {
  const Big m = load(t.product);
  for (int trial = 0; trial < 200; ++trial) {
    // Expected value x in [0, M).
    Big x{};
    if (trial == 1) {
      x = load(t.max_abs_result);
    } else if (trial == 2) {
      x = m;
      Big one{};
      one[0] = 1;
      subtract(x, one);
    } else if (trial > 2) {
      for (int q = 0; q < n; ++q) {  // random mixed-radix number below M
        Big next{};
        next[0] = rng() % t.modulus[q];
        add_multiple(next, x, t.modulus[q]);
        x = next;
      }
    }
    EXPECT(compare(x, m) < 0, n);

    // Weighted sum. A carry out of the top limb would mean kLimbs is too small.
    Big sum{};
    for (int q = 0; q < n; ++q) {
      EXPECT(add_multiple(sum, load(t.weight[q]),
                          mod_small(x, t.modulus[q])) == 0, n);
    }
    // Reduce modulo M by subtracting M * 2^b. The sum is below 2^13 * M.
    EXPECT(approx(sum) < 8192.0L * approx(m), n);
    for (int b = 13; b >= 0; --b) {
      const Big mb = shift_left(m, b);
      if (compare(sum, mb) >= 0) subtract(sum, mb);
    }
    EXPECT(sum == x, n);
  }
}

// Barrett constants, tested with the function the GPU will use. This covers
// every allowed input, although it does not visit each one.
//
// reduce_product is right exactly when its quotient q is floor(x / m) or one
// less. q never decreases as x grows, and floor(x / m) is constant from one
// multiple of m to the next. If both ends of such a block give the right result,
// so does everything in between.
void check_barrett(const CrtTable& t, int n) {
  const int64_t limit = ozgemm::kMaxAbsProduct;
  for (int q = 0; q < n; ++q) {
    const int64_t m = t.modulus[q];
    const int64_t offset = t.barrett_offset[q];
    EXPECT(offset % m == 0 && offset >= limit && offset < limit + m, n);
    int64_t wrong = 0;
    auto check = [&](int64_t x, int64_t expected) {
      wrong += ozgemm::reduce_product(static_cast<int32_t>(x - offset),
                                      t.modulus[q], t.barrett_mu[q],
                                      t.barrett_offset[q]) != expected;
    };
    // x = c + offset for c in [-limit, limit].
    const int64_t first = offset - limit, last = offset + limit;
    check(first, first % m);
    check(last, last % m);
    for (int64_t start = 0; start <= last; start += m) {
      if (start >= first) check(start, 0);
      if (start + m - 1 >= first && start + m - 1 <= last) {
        check(start + m - 1, m - 1);
      }
    }
    EXPECT(wrong == 0, n);
  }
}

}  // namespace

int main() {
  std::mt19937 rng(2025);  // fixed seed: failures are reproducible
  for (int n = ozgemm::kMinModuli; n <= ozgemm::kMaxModuli; ++n) {
    const CrtTable* t = ozgemm::find_crt_table(n);
    if (t == nullptr) {
      std::printf("no table for N = %d\n", n);
      return 1;
    }
    check_moduli(*t, n);
    check_large_constants(*t, n);
    check_norm_limit(*t, n);
    check_reconstruction(*t, n, rng);

    // The full Barrett check takes a moment, so it runs once, for the table with
    // all moduli. The other tables must contain the same constants.
    const CrtTable* all = ozgemm::find_crt_table(ozgemm::kMaxModuli);
    if (n == ozgemm::kMaxModuli) check_barrett(*t, n);
    for (int q = 0; q < n; ++q) {
      EXPECT(t->modulus[q] == all->modulus[q], n);
      EXPECT(t->barrett_mu[q] == all->barrett_mu[q], n);
      EXPECT(t->barrett_offset[q] == all->barrett_offset[q], n);
    }
  }
  EXPECT(ozgemm::find_crt_table(ozgemm::kMinModuli - 1) == nullptr, -1);
  EXPECT(ozgemm::find_crt_table(ozgemm::kMaxModuli + 1) == nullptr, -1);
  std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
