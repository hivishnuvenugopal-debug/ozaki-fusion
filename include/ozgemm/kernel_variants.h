// The compiled variants of the CUTLASS kernel, and which one to use for a shape.
// The lists are written by tools/gen_kernel_variants.py.
#pragma once

#include <cmath>

namespace ozgemm {

// The variants compute the same results and differ only in speed.
struct KernelVariant {
  const char* name;  // for example "128x128x64-p5-s8"
  int m, n, k;       // tile: n columns and m rows of the output, depth of a slice
  int stages;        // slices in flight
  int swizzle;       // width in tiles of the strip in which blocks run together
};

// The fastest variant that was measured for one shape.
struct TunedShape {
  int mn;       // m = n
  int k;
  int variant;  // index into kKernelVariants
};

}  // namespace ozgemm

#include "ozgemm/generated/kernel_variants.inc"

namespace ozgemm {

// The variant that was fastest for the closest measured shape. Distances are taken
// between logarithms, so 1024 is as far from 2048 as 2048 from 4096. A product with
// m != n counts as a square one with the same number of entries.
inline int select_kernel_variant(int m, int n, int k) {
  const double x = (std::log2(double(m)) + std::log2(double(n))) / 2;
  const double y = std::log2(double(k));
  int best = 0;
  double least = HUGE_VAL;
  for (const TunedShape& t : kTunedShapes) {
    const double dx = x - std::log2(double(t.mn)), dy = y - std::log2(double(t.k));
    const double distance = dx * dx + dy * dy;
    if (distance < least) {
      least = distance;
      best = t.variant;
    }
  }
  return best;
}

}  // namespace ozgemm
