"""Tests of the GPU library against the exact Python reference.

Usage: test_dgemm.py PATH_TO_LIBRARY [unittest options]

Every stage is compared bit for bit: shifts, residues, INT32 products, UINT8
residues and the final FP64 result. All backends run on the same inputs, with one
launch for all moduli and with one launch each. The fused one has no INT32 products
to compare. The GPU may choose a shift one smaller than the reference (its norms are
rounded up), so the reference is run with the shifts of the GPU.
"""

import ctypes
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reference"))
import ozaki2 as oz  # noqa: E402  (needs the path set above)

lib = None  # loaded in main

SUCCESS, INVALID_ARGUMENT = 0, 1  # values of ozgemm::Status
# The names of ozgemm::Backend in its order, which compute all moduli in a single
# launch. "-each" stands for one launch per modulus.
BACKENDS = ("cublas", "unfused", "fused", "cublas-each", "unfused-each", "fused-each")


def backend_arguments(name):
    """The number of the ozgemm::Backend and the option single_launch."""
    return BACKENDS.index(name.removesuffix("-each")), int(not name.endswith("-each"))


def pointer(x):
    return x.ctypes.data_as(ctypes.c_void_p)


def bits(x):
    """Bit patterns, so that -0.0 differs from 0.0."""
    return np.asarray(x, dtype=np.float64).view(np.uint64)


def gpu_gemm(a, b, num_moduli=16, alpha=1.0, beta=0.0, c=None, pad=0,
             backend="cublas", variant=-1):
    """Call the library. `pad` is added to every leading dimension. `variant` is the
    number of a kernel variant, or -1 for the automatic choice."""
    m, k = a.shape
    n = b.shape[1]

    def padded(x):
        # NaN in the padding would show up if a kernel read outside the matrix.
        full = np.full((x.shape[0] + pad, x.shape[1]), np.nan, order="F")
        full[:x.shape[0]] = x
        return full

    pa, pb = padded(a), padded(b)
    # Without C the output starts as NaN, so it must neither be read nor skipped.
    pc = padded(np.full((m, n), np.nan) if c is None else c)
    native = ctypes.c_int(-1)
    s, t = np.zeros(m, np.int32), np.zeros(n, np.int32)
    a_res = np.zeros((num_moduli, m, k), np.int8)
    b_res = np.zeros((num_moduli, n, k), np.int8)
    p32 = np.zeros((num_moduli, n, m), np.int32)
    r8 = np.zeros((num_moduli, n, m), np.uint8)
    status = lib.oz_run(
        *backend_arguments(backend), variant, m, n, k, num_moduli,
        ctypes.c_double(alpha), pointer(pa), m + pad, pointer(pb), k + pad,
        ctypes.c_double(beta), pointer(pc), m + pad, ctypes.byref(native), pointer(s), pointer(t), pointer(a_res),
        pointer(b_res), pointer(p32), pointer(r8))
    if pad and status == SUCCESS and not np.isnan(pc[m:]).all():
        raise AssertionError("wrote outside of C")
    return dict(status=status, native=native.value, s=s, t=t, a_res=a_res,
                b_res=b_res.transpose(0, 2, 1), p32=p32.transpose(0, 2, 1),
                r8=r8.transpose(0, 2, 1), c=pc[:m].copy())


class DgemmTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)

    def inputs(self, m, n, k, phi):
        return (oz.test_matrix(m, k, phi, self.rng),
                oz.test_matrix(k, n, phi, self.rng))

    def check_all_stages(self, a, b, num_moduli, pad=0):
        got = gpu_gemm(a, b, num_moduli, pad=pad)
        best = oz.compute_shifts(a, b, oz.select_moduli(num_moduli))
        for name, exact in zip("st", best):
            loss = np.array(exact) - got[name]
            self.assertTrue(((loss == 0) | (loss == 1)).all(), (name, loss))
        want = oz.ozaki2_gemm(a, b, num_moduli, shifts=(got["s"], got["t"]))
        for backend in BACKENDS:
            out = got if backend == "cublas" else gpu_gemm(
                a, b, num_moduli, pad=pad, backend=backend)
            self.assertEqual((out["status"], out["native"]), (SUCCESS, 0), backend)
            np.testing.assert_array_equal(out["s"], want["s"], backend)
            np.testing.assert_array_equal(out["t"], want["t"], backend)
            for stage in ("a_res", "b_res", "p32", "r8"):
                if backend.startswith("fused") and stage == "p32":
                    continue
                for q, w in enumerate(want[stage]):
                    np.testing.assert_array_equal(out[stage][q], w,
                                                  f"{backend} {stage} {q}")
            np.testing.assert_array_equal(bits(out["c"]), bits(want["c"]), backend)
        return got, want  # of the cuBLAS backend, which has all stages

    def test_all_stages_bit_exact(self):
        # Sizes around the tiles of the kernels (8, 32, 64, 256) and very
        # rectangular shapes. cuBLAS rejects many shapes whose m or k is
        # not a multiple of 16, so the library has to pad them. Different m, n and
        # k reveal swapped dimensions.
        for m, n, k in ((1, 1, 1), (17, 13, 29), (33, 65, 63), (64, 32, 64),
                        (5, 70, 257), (257, 9, 65), (3, 300, 7), (2, 3, 4097),
                        (130, 131, 66), (131, 129, 65)):
            for num_moduli in (2, 14, 15, 16, 18, 19, 20):
                for phi in (0.5, 4.0):
                    with self.subTest(shape=(m, n, k), N=num_moduli, phi=phi):
                        a, b = self.inputs(m, n, k, phi)
                        self.check_all_stages(a, b, num_moduli, pad=m % 4)

    def test_many_shapes(self):
        # Every remainder of m and k modulo 16, because of the padding, with
        # sizes for which cuBLAS uses different kernels.
        for base in (16, 48, 128):
            for i in range(64):
                m, n, k = base + i % 16, base + i // 3, base + (i * 7) % 16
                with self.subTest(shape=(m, n, k)):
                    a, b = self.inputs(m, n, k, 0.5)
                    self.check_all_stages(a, b, 2)

    def test_every_kernel_variant(self):
        # Sizes below, at and just above the tiles of all variants (64 to 256).
        for m, n, k in ((1, 1, 1), (64, 128, 32), (257, 129, 65), (129, 257, 200),
                        (300, 520, 31)):
            for num_moduli in (14, 16, 20):
                a, b = self.inputs(m, n, k, 0.5)
                want = oz.ozaki2_gemm(a, b, num_moduli)
                for variant in range(lib.oz_num_kernel_variants()):
                    for backend in BACKENDS:
                        if backend.startswith("cublas"):
                            continue
                        with self.subTest(shape=(m, n, k), N=num_moduli,
                                          variant=variant, backend=backend):
                            got = gpu_gemm(a, b, num_moduli, pad=1, backend=backend,
                                           variant=variant)
                            self.assertEqual((got["status"], got["native"]),
                                             (SUCCESS, 0))
                            np.testing.assert_array_equal(got["r8"], want["r8"])
                            np.testing.assert_array_equal(bits(got["c"]),
                                                          bits(want["c"]))

    def test_backends_agree_on_large_matrices(self):
        # Many tiles in every direction, too large for the exact reference. The
        # cuBLAS backend, which the other tests compare with it, takes its place.
        for m, n, k in ((2100, 1500, 900), (700, 2300, 3000)):
            a, b = self.rng.random((m, k)) - 0.5, self.rng.random((k, n)) - 0.5
            want = gpu_gemm(a, b)
            self.assertEqual((want["status"], want["native"]), (SUCCESS, 0))
            for backend in BACKENDS[1:]:
                with self.subTest(shape=(m, n, k), backend=backend):
                    got = gpu_gemm(a, b, backend=backend)
                    self.assertEqual((got["status"], got["native"]), (SUCCESS, 0))
                    self.assertTrue((got["r8"] == want["r8"]).all())
                    self.assertTrue((bits(got["c"]) == bits(want["c"])).all())

    def test_every_entry_of_large_matrices(self):
        # Sizes at which parts of the code run that small ones do not reach: the reduction
        # needs more than 65535 blocks, and the products of all moduli together have more
        # than 2^32 entries. A wrong residue would change an entry by orders of magnitude.
        for m, n, k in ((8192, 8192, 8192), (16384, 16384, 64)):
            with self.subTest(shape=(m, n, k)):
                different = np.full(2, np.nan)
                largest = ctypes.c_double(np.nan)
                self.assertEqual(lib.oz_compare_large(m, n, k, pointer(different),
                                                      ctypes.byref(largest)), SUCCESS)
                self.assertEqual(different.tolist(), [0, 0])
                self.assertLess(largest.value, 1e-12)

    def test_very_wide_matrix(self):
        # More columns than the reconstruction could handle with 16 per block. One product
        # per entry of C has at most 106 bits and is rounded once, as in FP64.
        n = 1_100_000
        a, b = np.array([[0.7]]), self.rng.random((1, n)) - 0.5
        got = gpu_gemm(a, b, num_moduli=20, backend="fused")
        self.assertEqual((got["status"], got["native"]), (SUCCESS, 0))
        np.testing.assert_array_equal(bits(got["c"]), bits(a * b))

    def scaling_check(self, a, b, num_moduli=16, pad=0):
        """(checked, error, warning) of the library and the error of the reference."""
        (m, k), n = a.shape, b.shape[1]
        padded = [np.full((x.shape[0] + pad, x.shape[1]), np.nan, order="F")
                  for x in (a, b)]
        for full, x in zip(padded, (a, b)):
            full[:x.shape[0]] = x
        c = np.zeros((2, n, m))
        s, t = np.zeros(m, np.int32), np.zeros(n, np.int32)
        checked, warning = ctypes.c_int(-1), ctypes.c_int(-1)
        error = ctypes.c_double(-1)
        self.assertEqual(lib.oz_scaling_check(
            m, n, k, num_moduli, pointer(padded[0]), m + pad, pointer(padded[1]), k + pad,
            pointer(c[0]), pointer(c[1]), pointer(s), pointer(t), ctypes.byref(checked),
            ctypes.byref(error), ctypes.byref(warning)), SUCCESS)
        np.testing.assert_array_equal(bits(c[0]), bits(c[1]))  # the check changes nothing
        want = oz.scaling_loss(a, b, s, t) if checked.value else None
        return checked.value, error.value, warning.value, want

    def graded(self, m, n, k, spread):
        """Columns of A times 2^g and rows of B times 2^-g: the product stays the same."""
        a, b = self.inputs(m, n, k, 0.5)
        g = self.rng.integers(-spread // 2, spread // 2 + 1, k)
        return np.ldexp(a, g), np.ldexp(b, -g[:, None])

    def test_scaling_check_matches_reference(self):
        # Shapes with one and with many chunks in every direction, several numbers of
        # moduli, and one matrix so small that the shifts need the slower way.
        for m, n, k in ((1, 1, 1), (3, 700, 5), (700, 3, 300), (40, 30, 9000),
                        (5000, 20, 33), (20, 9000, 17)):
            for num_moduli, spread, scale in ((16, 0, 0), (10, 20, 0), (16, 40, -900)):
                with self.subTest(shape=(m, n, k), N=num_moduli, spread=spread):
                    a, b = self.graded(m, n, k, spread)
                    checked, error, _, want = self.scaling_check(
                        np.ldexp(a, scale), b, num_moduli, pad=3)
                    self.assertEqual(checked, 1)
                    np.testing.assert_allclose(error, want, rtol=1e-10)

    def test_scaling_check_warns_only_when_it_should(self):
        ordinary, bad = self.inputs(200, 150, 1024, 0.5), self.graded(200, 150, 1024, 30)
        self.assertEqual(self.scaling_check(*ordinary)[2], 0)
        self.assertEqual(self.scaling_check(*bad)[2], 1)
        # One bad row or column among good ones must be enough.
        for part in (0, 1):
            mixed = [x.copy() for x in ordinary]
            g = self.rng.integers(-20, 21, 1024)
            if part == 0:
                mixed[0][7] = np.ldexp(1.0, g)       # one row of A ...
                mixed[1] = np.ldexp(mixed[1], -g[:, None])
            else:
                mixed[1][:, 7] = np.ldexp(1.0, g)    # ... or one column of B
                mixed[0] = np.ldexp(mixed[0], -g)
            self.assertEqual(self.scaling_check(*mixed)[2], 1, part)
        # Entries so small that scaling makes them 0: the product is 2, the emulation gives 0.
        for e in (100, 550, 600, 1000):
            checked, error, warning, _ = self.scaling_check(
                np.array([[2.0**e, 2.0**-e]]), np.array([[2.0**-e], [2.0**e]]))
            self.assertEqual((checked, warning), (1, 1), e)
            self.assertAlmostEqual(error, 1.0)
        # Nothing is cut off from integers, however different their sizes are.
        g = self.rng.integers(0, 20, 1024)
        a = np.ldexp(self.rng.integers(-9, 10, (200, 1024)) * 1.0, g)
        b = np.ldexp(self.rng.integers(-9, 10, (1024, 150)) * 1.0, 20 - g[:, None])
        a[3] = 0
        self.assertEqual(self.scaling_check(a, b)[:3], (1, 0.0, 0))
        # Native DGEMM is not affected, so there is nothing to warn about.
        bad[0][5, 5] = np.nan
        self.assertEqual(self.scaling_check(*bad)[:3], (0, 0.0, 0))

    def test_works_after_a_failure(self):
        for backend in range(3):
            for own_failure in (0, 1):
                with self.subTest(backend=BACKENDS[backend], own_failure=own_failure):
                    self.assertEqual(lib.oz_run_after_failure(backend, own_failure),
                                     SUCCESS)

    def test_phase_times(self):
        # Every phase must be measured once: the phases follow each other without
        # gaps, so they add up to the total. 1 microsecond per event covers the
        # resolution of the timer.
        for backend in BACKENDS:
            times = np.zeros(6)
            self.assertEqual(lib.oz_phases(*backend_arguments(backend), 512, 16,
                                           pointer(times)), SUCCESS)
            scale, residues, gemm, reduce, crt, total = times
            with self.subTest(backend=backend, times=times):
                self.assertTrue(min(scale, residues, gemm, crt) > 0)
                self.assertEqual(reduce == 0, backend.startswith("fused"))
                self.assertAlmostEqual(times[:5].sum(), total, delta=36e-6)

    def test_shifts_usually_optimal(self):
        # A shift that is one too small everywhere would pass the test above but
        # waste a bit of accuracy.
        a, b = self.inputs(203, 201, 50, 0.5)
        got = gpu_gemm(a, b)
        s, t = oz.compute_shifts(a, b, oz.select_moduli(16))
        self.assertEqual(int((np.array(s) != got["s"]).sum()), 0)
        self.assertEqual(int((np.array(t) != got["t"]).sum()), 0)

    def test_largest_products(self):
        # Columns of B equal to +/- rows of A give the largest products that the
        # scaling allows, close to the ends of the CRT range.
        for num_moduli in (2, 14, 16, 18, 20):
            a = oz.test_matrix(20, 64, 0.0, self.rng)
            with self.subTest(N=num_moduli):
                self.check_all_stages(a, np.hstack([a.T, -a.T]), num_moduli)

    def test_no_overflow_at_largest_k(self):
        # All residues modulo 256 are -128 and k has its largest value, so every
        # INT32 sum is as large as it can get. The entries are integers whose
        # shift is 0, so the scaling keeps them as they are.
        k = oz.MAX_K
        h = oz.product_limit(oz.select_moduli(14))
        v = 256
        while 4 * v * v * k <= h:
            v *= 2
        v -= 128
        a, b = np.full((3, k), float(v)), np.full((k, 2), float(v))
        got, _ = self.check_all_stages(a, b, 14)
        self.assertTrue((got["s"] == 0).all() and (got["t"] == 0).all())
        self.assertTrue((got["a_res"][0] == -128).all())
        self.assertTrue((got["p32"][0] == k * 2**14).all())

    def test_zeros_subnormals_and_extreme_scales(self):
        a, b = self.inputs(8, 8, 20, 0.5)
        a[0, :] = 0.0
        b[:, 1] = 0.0
        a[1, :] = 5e-324
        a[2, :] *= 1e-300
        a[3, :] *= 1e300
        a[4, :10] *= 1e300       # large and tiny entries in one row
        a[4, 10:] = 5e-324
        b[:, 2] *= 1e-300
        b[:, 3] *= 1e300
        b[:, 4] *= 1e-12         # with row 2: products in the subnormal range
        with np.errstate(over="ignore"):
            got, _ = self.check_all_stages(a, b, 16)
        self.assertTrue(np.isinf(got["c"][3, 3]))
        self.assertTrue((got["c"][0] == 0).all())
        sub = np.abs(got["c"][2, 4])
        self.assertTrue(0 < sub < 2.3e-308, sub)

    def test_scaling_routes_agree(self):
        # The scaling uses plain squares unless an exponent is beyond +-400. The
        # extra row 2^450 forces the other route, which must give the other rows the
        # same shifts. Tiny entries next to ordinary ones have squares that vanish.
        for spread in (0.5, 4.0):
            a, b = self.inputs(300, 270, 700, spread)
            a[3, ::2] = 5e-324
            b[1::3, 5] = 1e-200
            a[4] *= 2.0**390     # just inside the limit
            b[:, 6] *= 2.0**-390
            large = np.vstack([a, np.full((1, a.shape[1]), 2.0**450)])
            plain, careful = gpu_gemm(a, b), gpu_gemm(large, b)
            for got in (plain, careful):
                self.assertEqual((got["status"], got["native"]), (SUCCESS, 0))
            np.testing.assert_array_equal(plain["s"], careful["s"][:-1])
            np.testing.assert_array_equal(plain["t"], careful["t"])
            np.testing.assert_array_equal(bits(plain["c"]), bits(careful["c"][:-1]))

    def test_accuracy_no_worse_than_native(self):
        a, b = self.inputs(48, 48, 2048, 0.5)
        ours = oz.max_errors(gpu_gemm(a, b, 16)["c"], a, b)
        native = oz.max_errors(gpu_native(a, b), a, b)
        print(f"\nN=16, phi=0.5: relative error {ours[0]:.1e}, native {native[0]:.1e};"
              f" componentwise {ours[1]:.1e}, native {native[1]:.1e}")
        self.assertLessEqual(ours[0], native[0])
        self.assertLessEqual(ours[1], native[1])

    def test_error_measure(self):
        # The benchmarks measure errors with twice the working precision on the GPU.
        # Here they must agree with exact rational arithmetic, from errors far below
        # the precision of FP64 up to useless results, and where sums cancel.
        for phi, noise in ((0.0, 0.0), (0.5, 1e-15), (4.0, 1e-3)):
            a, b = self.inputs(300, 7, 90, phi)
            a[:, 45:], b[45:] = a[:, :45], -b[:45]  # the exact product is 0 ...
            a[:, 50] *= 1 + 1e-9                    # ... and now almost
            exact = oz.exact_product(a, b)
            c = np.array([[oz.round_to_double(x) for x in row] for row in exact])
            c *= 1 + noise * self.rng.random(c.shape)
            error = np.array([[abs(float(Fraction(float(c[i, j])) - exact[i, j]))
                               for j in range(7)] for i in range(300)])
            norms = np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=0))
            want = [*oz.max_errors(c, a, b), (error / norms).max()]
            got = np.zeros(3)
            lib.oz_errors(300, 7, 90, pointer(np.asfortranarray(a)),
                          pointer(np.asfortranarray(b)), pointer(np.asfortranarray(c)),
                          pointer(got))
            with self.subTest(phi=phi, noise=noise):
                self.assertGreater(min(want), 0)
                # Without noise the errors are near 1e-27 in the last two measures. There
                # the reference's own error of about 1e-32 is just visible.
                np.testing.assert_allclose(got, want, rtol=1e-4)
                # One invalid entry in the middle must not go unnoticed.
                c[150, 3] = np.nan
                lib.oz_errors(300, 7, 90, pointer(np.asfortranarray(a)),
                              pointer(np.asfortranarray(b)),
                              pointer(np.asfortranarray(c)), pointer(got))
                self.assertTrue(np.isnan(got).all())

    def test_alpha_beta(self):
        # Integer values keep the FP64 operations exact.
        a = self.rng.integers(-50, 50, (9, 6)).astype(float)
        b = self.rng.integers(-50, 50, (6, 5)).astype(float)
        c = self.rng.integers(-50, 50, (9, 5)).astype(float)
        for backend in BACKENDS:
            for alpha, beta in ((-0.5, 3.0), (1.0, 1.0), (2.0, 0.0), (0.0, 2.0)):
                got = gpu_gemm(a, b, alpha=alpha, beta=beta, c=c, pad=3,
                               backend=backend)
                self.assertEqual(got["status"], SUCCESS)
                np.testing.assert_array_equal(got["c"], alpha * (a @ b) + beta * c)

    def test_nan_and_inf_use_native(self):
        for value in (np.nan, np.inf, -np.inf):
            for where in ("a", "b"):
                a, b = self.inputs(40, 30, 5000, 0.5)
                target = a if where == "a" else b
                target[-1, -1] = value  # last entry: every chunk must be checked
                got = gpu_gemm(a, b)
                self.assertEqual((got["status"], got["native"]), (SUCCESS, 1))
                hit = got["c"][-1] if where == "a" else got["c"][:, -1]
                self.assertFalse(np.isfinite(hit).any())
                rest = got["c"][:-1] if where == "a" else got["c"][:, :-1]
                self.assertTrue(np.isfinite(rest).all())

    def test_empty_and_invalid(self):
        c = np.ones((3, 4))
        got = gpu_gemm(np.zeros((3, 0)), np.zeros((0, 4)), beta=2.0, c=c, pad=1)
        self.assertEqual(got["status"], SUCCESS)
        np.testing.assert_array_equal(got["c"], 2 * c)
        self.assertEqual(gpu_gemm(np.zeros((0, 3)), np.zeros((3, 4)), pad=1)["status"],
                         SUCCESS)
        one = np.ones((2, 2))
        for num_moduli in (1, 21):
            self.assertEqual(gpu_gemm(one, one, num_moduli)["status"], INVALID_ARGUMENT)
        for variant in (-2, lib.oz_num_kernel_variants()):
            self.assertEqual(gpu_gemm(one, one, variant=variant)["status"],
                             INVALID_ARGUMENT)
        k = oz.MAX_K + 1
        self.assertEqual(gpu_gemm(np.ones((1, k)), np.ones((k, 1)), 2)["status"],
                         INVALID_ARGUMENT)


def gpu_native(a, b):
    """Native cuBLAS DGEMM: alpha * A * B through the NaN path.

    An extra row of A that holds NaN sends the whole call to native DGEMM. The
    other rows are not affected by it.
    """
    got = gpu_gemm(np.vstack([a, np.full((1, a.shape[1]), np.nan)]), b)
    assert got["native"] == 1
    return got["c"][:-1]


class NumericsTest(unittest.TestCase):
    """CPU build of numerics.h, for values that a matrix product rarely gives."""

    def setUp(self):
        self.random = random.Random(7)

    def test_residues(self):
        for m in oz.MODULI:
            xs = list(range(-2 * m, 2 * m + 1))
            for e in (30, 53, 54, 62, 63, 70, 77):
                for _ in range(200):
                    x = int(float(self.random.getrandbits(e)))
                    # Around multiples of m/2, where rounding could go wrong.
                    near = int(float(x // m * m + m // 2))
                    xs += [x, -x, near, -near]
            want = oz.balanced_residue(np.array([xs], dtype=object), m)[0]
            got = [lib.oz_residue(float(x), m) for x in xs]
            self.assertEqual(got, want.tolist(), m)

    def test_crt_and_rounding(self):
        for num_moduli in range(2, 21):
            moduli = oz.select_moduli(num_moduli)
            h = oz.product_limit(moduli)
            xs = [0, 1, h, h - 1, h - 2, h // 2, h // 2 + 1]
            for _ in range(100):
                xs.append(self.random.randrange(h + 1))
                xs.append(self.random.randrange(h + 1) >> self.random.randrange(150))
                # Ties and near ties when rounding to 53 bits.
                tie = (2 * self.random.getrandbits(53) + 1) << self.random.randrange(100)
                xs += [x for x in (tie - 1, tie, tie + 1) if x <= h]
            for x in xs:
                for sign in (1, -1):
                    v = sign * x
                    r = np.array([v % m for m in moduli], np.uint32)
                    size = x.bit_length()
                    # Ordinary, near overflow, near and inside the subnormals,
                    # and below half of the smallest subnormal.
                    for shift in (0, 60, size - 1024, size - 1025, size + 1021,
                                  size + 1022, size + 1050, size + 1073,
                                  size + 1074, size + 1075):
                        if abs(shift) > 1900:
                            continue
                        want = oz.round_to_double(
                            Fraction(v, 1 << shift) if shift >= 0
                            else Fraction(v << -shift))
                        got = lib.oz_crt(num_moduli, pointer(r), shift)
                        if bits([got])[0] != bits([want])[0]:
                            self.fail((num_moduli, v, shift, got, want))


if __name__ == "__main__":
    lib = ctypes.CDLL(sys.argv.pop(1))
    lib.oz_crt.restype = ctypes.c_double
    lib.oz_residue.argtypes = [ctypes.c_double, ctypes.c_int]
    lib.oz_crt.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    unittest.main()
