// Tests for the parts of the benchmark harness that need no GPU.

#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>

#include "bench_util.h"

namespace {

int failures = 0;

#define EXPECT(cond)                                      \
  do {                                                    \
    if (!(cond)) {                                        \
      ++failures;                                         \
      std::printf("line %d: %s\n", __LINE__, #cond);      \
    }                                                     \
  } while (0)

bool near(double a, double b) { return std::fabs(a - b) < 1e-12; }

bool rejects(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void test_stats() {
  // Unsorted on purpose. Expected values follow numpy.quantile.
  const ozbench::Stats even = ozbench::summarize({4, 1, 3, 2});
  EXPECT(even.reps == 4 && even.min == 1 && even.max == 4);
  EXPECT(near(even.q25, 1.75) && near(even.median, 2.5) && near(even.q75, 3.25));
  EXPECT(near(even.spread(), 1.5 / 2.5));

  const ozbench::Stats odd = ozbench::summarize({5, 1, 100, 2, 3});
  EXPECT(near(odd.q25, 2) && near(odd.median, 3) && near(odd.q75, 5));

  const ozbench::Stats one = ozbench::summarize({7});
  EXPECT(one.min == 7 && one.median == 7 && one.max == 7 && one.spread() == 0);
  EXPECT(rejects([] { ozbench::summarize({}); }));
}

void test_keep_largest() {
  double worst = 0;
  ozbench::keep_largest(worst, 2);
  ozbench::keep_largest(worst, 1);
  EXPECT(worst == 2);
  // NaN must stay, whatever follows.
  ozbench::keep_largest(worst, NAN);
  ozbench::keep_largest(worst, 3);
  EXPECT(std::isnan(worst));
}

void test_options() {
  const char* args[] = {"prog", "--reps", "2000", "--sizes", "1,2",
                        "--warmup", "0.5", "--min-time", "2", "--csv", "x.csv"};
  const ozbench::Options o = ozbench::parse_options(11, args);
  EXPECT(o.min_reps == 2000 && o.warmup_seconds == 0.5 && o.min_seconds == 2);
  EXPECT(o.max_reps == 2000);  // the maximum must not cut the requested minimum
  EXPECT(o.csv == "x.csv");
  EXPECT((o.rest == std::vector<std::string>{"--sizes", "1,2"}));

  for (const char* bad : {"0", "-3", "abc", "5x", "", "1.5", "nan", "inf"}) {
    const char* argv[] = {"prog", "--reps", bad};
    EXPECT(rejects([&] { ozbench::parse_options(3, argv); }));
  }
  const char* missing[] = {"prog", "--csv"};
  EXPECT(rejects([&] { ozbench::parse_options(2, missing); }));
}

void test_list() {
  EXPECT((ozbench::parse_int_list("x", "8,16,32") == std::vector<int>{8, 16, 32}));
  EXPECT((ozbench::parse_int_list("x", "8") == std::vector<int>{8}));
  for (const char* bad : {"", "8,", ",8", "8,,9", "8 9"}) {
    EXPECT(rejects([&] { ozbench::parse_int_list("x", bad); }));
  }
}

void test_csv() {
  EXPECT(ozbench::csv_row({"a", "b c", ""}) == "a,b c,\n");
  EXPECT(ozbench::csv_row({"a,b", "say \"hi\""}) == "\"a,b\",\"say \"\"hi\"\"\"\n");
}

}  // namespace

int main() {
  test_stats();
  test_keep_largest();
  test_options();
  test_list();
  test_csv();
  std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
