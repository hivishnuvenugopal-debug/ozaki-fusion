"""Tests for the exact reference in reference/ozaki2.py.

Run from the project root: python3 -m unittest discover -s tests -v

The GPU code is checked against the reference, so the reference itself is
checked here against results obtained in a different way: the direct integer
product, the exact rational product, and a proven error bound.
"""

import sys
import unittest
from fractions import Fraction
from math import gcd
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
import ozaki2 as oz  # noqa: E402  (needs the path set above)

ALL_COUNTS = range(14, 19)  # the numbers of moduli studied in this project


def nearest_double(fractions):
    return np.array([[oz.round_to_double(v) for v in r] for r in fractions])


class ModuliTest(unittest.TestCase):
    def test_pairwise_coprime(self):
        for i, m in enumerate(oz.MODULI):
            self.assertLessEqual(m, 256)
            for other in oz.MODULI[:i]:
                self.assertEqual(gcd(m, other), 1, (m, other))

    def test_no_modulus_is_left_out(self):
        # Every number between the largest and the smallest modulus is in the list or
        # shares a factor with a larger one that is.
        for x in range(min(oz.MODULI), 257):
            free = all(gcd(x, m) == 1 for m in oz.MODULI if m > x)
            self.assertEqual(x in oz.MODULI, free, x)

    def test_crt_weights(self):
        for count in range(2, len(oz.MODULI) + 1):
            moduli = oz.select_moduli(count)
            _, weights = oz.crt_weights(moduli)
            for q, w in enumerate(weights):
                self.assertEqual([w % m for m in moduli],
                                 [int(p == q) for p in range(count)])

    def test_crt_covers_whole_range(self):
        # The ends of the valid range are where an off-by-one would show.
        for count in (2, 3, 16, 20):
            moduli = oz.select_moduli(count)
            h = oz.product_limit(moduli)
            x = np.array([[-h, -h + 1, -1, 0, 1, h - 1, h]], dtype=object)
            residues = [(x % m).astype(np.uint8) for m in moduli]
            self.assertTrue((oz.crt_reconstruct(residues, moduli) == x).all())


class ResidueTest(unittest.TestCase):
    def test_balanced_residues(self):
        x = np.array([list(range(-1000, 1001))], dtype=object)
        for m in oz.MODULI:
            r = oz.balanced_residue(x, m)
            self.assertEqual(r.dtype, np.int8)
            self.assertTrue(((r.astype(object) - x) % m == 0).all())
            low, high = (-128, 127) if m == 256 else (-(m // 2), m // 2)
            self.assertEqual((r.min(), r.max()), (low, high))

    def test_accumulator_limit(self):
        # Worst case: every factor is -128. The largest allowed k must fit
        # INT32, and one more must not.
        worst = np.full((1, oz.MAX_K + 1), -128, dtype=np.int8)
        ok = worst[:, :-1]
        self.assertEqual(oz.residue_gemm(ok, ok.T)[0, 0], oz.MAX_K * 2**14)
        with self.assertRaises(OverflowError):
            oz.residue_gemm(worst, worst.T)


class SchemeTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2025)

    def inputs(self, m, n, k, phi):
        return (oz.test_matrix(m, k, phi, self.rng),
                oz.test_matrix(k, n, phi, self.rng))

    def check_integer_product(self, r):
        """The CRT result must equal the directly computed A' * B'."""
        mismatches = int((r["x"] != r["a_int"] @ r["b_int"]).sum())
        self.assertEqual(mismatches, 0)

    def test_integer_product_is_exact(self):
        for count in ALL_COUNTS:
            for m, n, k in ((17, 13, 29), (1, 1, 1), (1, 9, 40), (31, 2, 5)):
                for phi in (0.0, 0.5, 4.0):
                    with self.subTest(N=count, shape=(m, n, k), phi=phi):
                        a, b = self.inputs(m, n, k, phi)
                        self.check_integer_product(oz.ozaki2_gemm(a, b, count))

    def test_largest_possible_products(self):
        # Columns of B equal to +/- rows of A turn Cauchy-Schwarz into an
        # equality. This gives the largest products the scaling allows, where
        # a CRT range that is too small would wrap around.
        for count in (2, 3, *ALL_COUNTS):
            with self.subTest(N=count):
                a = oz.test_matrix(20, 64, 0.0, self.rng)
                r = oz.ozaki2_gemm(a, np.hstack([a.T, -a.T]), count)
                self.check_integer_product(r)
                # Each norm is within a factor 2 of its limit, so at least a
                # quarter of the range is used; allow another factor 2 for
                # truncation.
                largest = max(abs(v) for v in r["x"].flat)
                self.assertGreater(8 * largest, oz.product_limit(r["moduli"]))

    def test_truncation_is_toward_zero(self):
        # Rounding down would give an equally accurate result, so only a direct
        # check can tell whether the GPU's trunc() follows the same convention.
        a = np.array([[2.75, -2.75, 0.5, -0.5, -3.0]])
        a_int, b_int = oz.scale(a, a.T, [0], [1])
        self.assertEqual(list(a_int[0]), [2, -2, 0, 0, -3])
        self.assertEqual(list(b_int[:, 0]), [5, -5, 1, -1, -6])

    def test_scaled_entries_are_exact_doubles(self):
        # The GPU keeps A' and B' in FP64, which requires that no entry needs
        # more than 53 significant bits. INT64 would be too small here.
        a, b = self.inputs(10, 10, 20, 4.0)
        r = oz.ozaki2_gemm(a, b, 18)
        entries = list(r["a_int"].flat) + list(r["b_int"].flat)
        self.assertTrue(all(int(float(v)) == v for v in entries))
        self.assertGreater(max(abs(v) for v in entries), 2**63)

    def test_error_within_proven_bound(self):
        # Truncation changes each scaled entry by less than 1, so
        #   |A'B' - (DA)(BE)|_ij < sum_l (|a'_il| + |b'_lj| + 1).
        # This is checked exactly, before the final rounding.
        for count in ALL_COUNTS:
            for phi in (0.0, 0.5, 4.0):
                with self.subTest(N=count, phi=phi):
                    a, b = self.inputs(11, 12, 33, phi)
                    r = oz.ozaki2_gemm(a, b, count)
                    error = oz.unscale_exact(r["x"], r["s"], r["t"]) \
                        - oz.exact_product(a, b)
                    row = [sum(map(abs, v)) for v in r["a_int"]]
                    col = [sum(map(abs, v)) for v in r["b_int"].T]
                    bound = np.array([[p + q + 33 for q in col] for p in row],
                                     dtype=object)
                    bound = oz.unscale_exact(bound, r["s"], r["t"])
                    self.assertTrue((np.abs(error) < bound).all())

    def test_scaling_loss_bounds_the_average_error(self):
        # Compared with the exact errors, on ordinary and on badly scaled inputs. The last
        # few digits of the bound are rounded, hence the factor.
        for count in (4, 10, 16):
            for spread in (0, 30):
                with self.subTest(N=count, spread=spread):
                    a, b = self.inputs(7, 9, 40, 0.5)
                    g = self.rng.integers(-spread // 2, spread // 2 + 1, 40)
                    a, b = np.ldexp(a, g), np.ldexp(b, -g[:, None])
                    r = oz.ozaki2_gemm(a, b, count)
                    error = np.abs(oz.unscale_exact(r["x"], r["s"], r["t"])
                                   - oz.exact_product(a, b))
                    size = oz.exact_product(np.abs(a), np.abs(b))
                    # Columns of C weighted with 2^t, and rows with 2^s.
                    t = [Fraction(2) ** int(v) for v in r["t"]]
                    s = [Fraction(2) ** int(v) for v in r["s"]]
                    worst = max(max((error @ t) / (size @ t)),
                                max((s @ error) / (s @ size)))
                    loss = oz.scaling_loss(a, b, r["s"], r["t"])
                    self.assertGreater(worst, 0)
                    self.assertLessEqual(float(worst), loss * (1 + 1e-12))
                    self.assertLess(loss, 100 * float(worst))  # not far too large

    def test_scaling_loss_with_entries_that_vanish(self):
        # The exact product is 2, but the emulation loses all of it. From about 2^567 on, the
        # small entries are 0 even in FP64 after scaling.
        for e in (30, 100, 550, 600, 1000):
            a, b = np.array([[2.0**e, 2.0**-e]]), np.array([[2.0**-e], [2.0**e]])
            r = oz.ozaki2_gemm(a, b, 16)
            self.assertEqual(r["c"][0, 0], 2.0 if e == 30 else 0.0)
            loss = oz.scaling_loss(a, b, r["s"], r["t"])
            self.assertAlmostEqual(loss, 0.0 if e == 30 else 1.0)

    def test_scaling_loss_is_zero_if_nothing_is_cut_off(self):
        a = self.rng.integers(-9, 9, (5, 30)) * 1.0
        b = self.rng.integers(-9, 9, (30, 6)) * 1.0
        a[2] = 0  # a row without any product must not give 0 / 0
        s, t = oz.compute_shifts(a, b, oz.select_moduli(16))
        self.assertEqual(oz.scaling_loss(a, b, s, t), 0.0)

    def test_integer_input_gives_exact_result(self):
        # Small integers lose nothing in the truncation, so the result must be
        # the correctly rounded product.
        a = self.rng.integers(-1000, 1000, (15, 20)).astype(float)
        b = self.rng.integers(-1000, 1000, (20, 10)).astype(float)
        np.testing.assert_array_equal(oz.ozaki2_gemm(a, b, 16)["c"], a @ b)

    def test_sixteen_moduli_match_native_accuracy(self):
        a, b = self.inputs(48, 48, 256, 0.5)
        ours = oz.max_errors(oz.ozaki2_gemm(a, b, 16)["c"], a, b)
        native = oz.max_errors(a @ b, a, b)
        self.assertLessEqual(ours[0], native[0])
        self.assertLessEqual(ours[1], native[1])

    def test_shifts_are_the_largest_safe_ones(self):
        a, b = self.inputs(12, 12, 30, 1.0)
        for count in ALL_COUNTS:
            moduli = oz.select_moduli(count)
            s, t = oz.compute_shifts(a, b, moduli)
            # One more bit in any row or column must break the norm bound.
            for shifts in (s, t):
                for i in range(len(shifts)):
                    shifts[i] += 1
                    a_int, b_int = oz.scale(a, b, s, t)
                    with self.assertRaises(ValueError):
                        oz.check_scaled(a_int, b_int, moduli)
                    shifts[i] -= 1

    def test_smaller_shifts_are_accepted(self):
        # A GPU may choose a shift one smaller than the exact optimum.
        a, b = self.inputs(8, 8, 16, 0.5)
        s, t = oz.compute_shifts(a, b, oz.select_moduli(16))
        r = oz.ozaki2_gemm(a, b, 16, shifts=([v - 1 for v in s], t))
        self.check_integer_product(r)

    def test_zeros_subnormals_and_extreme_scales(self):
        a, b = self.inputs(6, 6, 8, 0.5)
        a[0, :] = 0.0
        b[:, 1] = 0.0
        a[1, :] = 5e-324            # smallest subnormal
        a[2, :] *= 1e-300
        a[3, :] *= 1e300
        b[:, 2] *= 1e-300
        b[:, 3] *= 1e300
        with np.errstate(over="ignore"):
            r = oz.ozaki2_gemm(a, b, 16)
        self.check_integer_product(r)
        self.assertTrue((r["c"][0, :] == 0).all())
        self.assertTrue((r["c"][:, 1] == 0).all())
        # Same overflow and underflow as the correctly rounded product.
        expected = nearest_double(oz.exact_product(a, b))
        np.testing.assert_array_equal(np.isinf(r["c"]), np.isinf(expected))
        self.assertTrue(np.isinf(expected[3, 3]))
        self.assertEqual(r["c"][2, 2], 0.0)

    def test_alpha_beta(self):
        a = self.rng.integers(-50, 50, (4, 6)).astype(float)
        b = self.rng.integers(-50, 50, (6, 5)).astype(float)
        c = self.rng.integers(-50, 50, (4, 5)).astype(float)
        got = oz.ozaki2_gemm(a, b, 16, alpha=-0.5, beta=3.0, c=c)["c"]
        np.testing.assert_array_equal(got, -0.5 * (a @ b) + 3.0 * c)
        # beta = 0 must ignore C completely, even if it holds NaN.
        got = oz.ozaki2_gemm(a, b, 16, beta=0.0, c=c * np.nan)["c"]
        np.testing.assert_array_equal(got, a @ b)

    def test_bad_input_is_rejected(self):
        a, b = self.inputs(3, 3, 3, 0.0)
        for bad in (np.nan, np.inf, -np.inf):
            broken = a.copy()
            broken[1, 1] = bad
            with self.assertRaises(ValueError):
                oz.ozaki2_gemm(broken, b)
        with self.assertRaises(ValueError):
            oz.ozaki2_gemm(a, b[:2])


class RoundingTest(unittest.TestCase):
    def test_single_rounding(self):
        # Halfway cases go to even, and one unit beyond goes up.
        self.assertEqual(oz.round_to_double(Fraction(2**53 + 1)), 2.0**53)
        self.assertEqual(oz.round_to_double(Fraction(2**53 + 3)), 2.0**53 + 4)
        # Half of the smallest subnormal rounds to zero, more rounds up.
        tiny = Fraction(1, 2**1075)
        self.assertEqual(oz.round_to_double(tiny), 0.0)
        self.assertEqual(oz.round_to_double(tiny * 3 / 2), 5e-324)
        self.assertEqual(oz.round_to_double(Fraction(-2)**1024), np.inf)
        self.assertEqual(oz.round_to_double(-Fraction(2)**1024), -np.inf)


if __name__ == "__main__":
    unittest.main()
