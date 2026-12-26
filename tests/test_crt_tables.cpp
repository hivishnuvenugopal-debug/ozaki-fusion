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
#include "ozgemm/numerics.h"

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

  // The groups must cover all moduli once, and M_g and M / M_g must match them.
  const int groups = ozgemm::num_groups(n);
  EXPECT(groups <= ozgemm::kMaxGroups && ozgemm::group_begin(n, 0) == 0 &&
         ozgemm::group_begin(n, groups) == n, n);
  for (int g = 0; g < groups; ++g) {
    uint64_t product = 1;
    const int begin = ozgemm::group_begin(n, g), end = ozgemm::group_begin(n, g + 1);
    EXPECT(end - begin >= 2 && end - begin <= 4, n);
    for (int q = begin; q < end; ++q) product *= t.modulus[q];
    EXPECT(product + 3072 < (uint64_t{1} << 32), n);
    EXPECT(product == t.group_product[g], n);
    Big whole{};
    EXPECT(add_multiple(whole, load(t.group_cofactor[g]), t.group_product[g]) == 0, n);
    EXPECT(whole == m, n);

    // unit[q] * M / M_g is 1 modulo m_q and 0 modulo every other modulus.
    for (int q = begin; q < end; ++q) {
      EXPECT(t.unit[q] < product, n);
      Big w{};
      EXPECT(add_multiple(w, load(t.group_cofactor[g]), t.unit[q]) == 0, n);
      for (int p = 0; p < n; ++p) {
        EXPECT(mod_small(w, t.modulus[p]) == (p == q ? 1u : 0u), n);
      }
    }
  }
}

// The reduction of a group: right residue and below the promised limit, for the
// ends of the input range, around multiples of M_g, and for random sums.
void check_group_reduction(const CrtTable& t, int n, std::mt19937_64& rng) {
  for (int g = 0; g < ozgemm::num_groups(n); ++g) {
    const uint64_t product = t.group_product[g], limit = uint64_t{1} << 42;
    auto check = [&](uint64_t sum) {
      if (sum >= limit) return;
      const uint64_t r = ozgemm::reduce_group(sum, t.group_product[g], t.group_mu[g],
                                              t.group_shift[g]);
      EXPECT(r < product + 3072 && r % product == sum % product, n);
    };
    check(0);
    check(limit - 1);
    for (int trial = 0; trial < 20000; ++trial) {
      // Small groups see smaller sums than 2^42, so vary the size as well.
      const uint64_t sum = (rng() % limit) >> (rng() % 30);
      check(sum);
      const uint64_t multiple = sum / product * product;
      check(multiple);
      check(multiple + product - 1);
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

    // Sum over the groups, as in crt_to_double. A carry out of the top limb would
    // mean kLimbs is too small.
    Big sum{};
    for (int g = 0; g < ozgemm::num_groups(n); ++g) {
      uint64_t group = 0;
      for (int q = ozgemm::group_begin(n, g); q < ozgemm::group_begin(n, g + 1); ++q) {
        group += uint64_t{mod_small(x, t.modulus[q])} * t.unit[q];
      }
      EXPECT(group < (uint64_t{1} << 42), n);
      const uint32_t c = ozgemm::reduce_group(group, t.group_product[g],
                                              t.group_mu[g], t.group_shift[g]);
      EXPECT(add_multiple(sum, load(t.group_cofactor[g]), c) == 0, n);
    }
    // Reduce modulo M by subtracting M * 2^b.
    EXPECT(approx(sum) < 8.0L * approx(m), n);
    for (int b = 2; b >= 0; --b) {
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
  std::mt19937 rng(2025);  // fixed seeds: failures are reproducible
  std::mt19937_64 rng64(2026);
  for (int n = ozgemm::kMinModuli; n <= ozgemm::kMaxModuli; ++n) {
    const CrtTable* t = ozgemm::find_crt_table(n);
    if (t == nullptr) {
      std::printf("no table for N = %d\n", n);
      return 1;
    }
    check_moduli(*t, n);
    check_large_constants(*t, n);
    check_group_reduction(*t, n, rng64);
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
