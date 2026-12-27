// Parts of the benchmark harness that need no GPU: options, statistics, CSV.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ozbench {

// ---- Statistics --------------------------------------------------------------

// Summary of the repeated measurements of one variant, in seconds.
struct Stats {
  size_t reps = 0;
  double min = 0, q25 = 0, median = 0, q75 = 0, max = 0;

  // Relative spread: interquartile range divided by the median. Unlike the
  // standard deviation, it is not dominated by a single disturbed run.
  double spread() const { return median > 0 ? (q75 - q25) / median : 0; }
};

// Value at fraction p of the sorted samples, with linear interpolation between
// neighbours (the default method of NumPy).
inline double quantile(const std::vector<double>& sorted, double p) {
  const double pos = p * static_cast<double>(sorted.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(lo + 1, sorted.size() - 1);
  return sorted[lo] + (pos - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
}

inline Stats summarize(std::vector<double> samples) {
  if (samples.empty()) throw std::invalid_argument("no samples");
  std::sort(samples.begin(), samples.end());
  return {samples.size(),          samples.front(),        quantile(samples, 0.25),
          quantile(samples, 0.5),  quantile(samples, 0.75), samples.back()};
}

// Replace `worst` by `value` if that is larger or NaN. Once `worst` is NaN it stays NaN,
// so a single invalid entry cannot be hidden by the ones after it.
inline void keep_largest(double& worst, double value) {
  if (value > worst || std::isnan(value)) worst = value;
}

// ---- Options -----------------------------------------------------------------

// Timing options shared by all benchmarks.
struct Options {
  // Untimed calls per variant for at least this long. An idle A100 runs at
  // 210 MHz and needs time under load to reach its full 1410 MHz.
  double warmup_seconds = 0.3;

  // Measure until both minima are reached. Short operations therefore get many
  // repetitions, long ones at least min_reps.
  int min_reps = 10;
  double min_seconds = 0.5;
  int max_reps = 1000;

  // Output file. Empty: use $OZGEMM_RESULT_DIR/<benchmark>.csv if the variable
  // is set (the batch job sets it), otherwise print to the terminal only.
  std::string csv;

  // Everything the harness does not know, for the benchmark to interpret.
  std::vector<std::string> rest;
};

inline double parse_positive(const std::string& name, const std::string& text) {
  size_t used = 0;
  double value = 0;
  try {
    value = std::stod(text, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used == 0 || used != text.size() || !std::isfinite(value) || value <= 0) {
    throw std::invalid_argument(name + " needs a positive number, got '" + text + "'");
  }
  return value;
}

inline int parse_positive_int(const std::string& name, const std::string& text) {
  const double value = parse_positive(name, text);
  if (value != std::floor(value) || value > 1e9) {
    throw std::invalid_argument(name + " needs a whole number, got '" + text + "'");
  }
  return static_cast<int>(value);
}

// "1024,2048" -> {1024, 2048}
inline std::vector<int> parse_int_list(const std::string& name,
                                       const std::string& text) {
  std::vector<int> out;
  size_t begin = 0;
  while (true) {
    const size_t comma = text.find(',', begin);
    out.push_back(parse_positive_int(name, text.substr(begin, comma - begin)));
    if (comma == std::string::npos) return out;
    begin = comma + 1;
  }
}

inline Options parse_options(int argc, const char* const* argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--warmup") {
      o.warmup_seconds = parse_positive(arg, value());
    } else if (arg == "--reps") {
      o.min_reps = parse_positive_int(arg, value());
    } else if (arg == "--min-time") {
      o.min_seconds = parse_positive(arg, value());
    } else if (arg == "--csv") {
      o.csv = value();
    } else {
      o.rest.push_back(arg);
    }
  }
  o.max_reps = std::max(o.max_reps, o.min_reps);
  return o;
}

// ---- CSV ---------------------------------------------------------------------

// Quote a field if it contains a character with a special meaning in CSV.
inline std::string csv_field(const std::string& s) {
  if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
  std::string out = "\"";
  for (char c : s) {
    if (c == '"') out += '"';
    out += c;
  }
  return out + "\"";
}

inline std::string csv_row(const std::vector<std::string>& fields) {
  std::string out;
  for (size_t i = 0; i < fields.size(); ++i) {
    if (i) out += ',';
    out += csv_field(fields[i]);
  }
  return out + "\n";
}

}  // namespace ozbench
