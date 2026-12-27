"""Tests of scripts/perf_model.py with made-up times."""

import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import perf_model as model  # noqa: E402  (needs the path set above)

# Invented costs, of the size of the real ones.
TRUTH = {"product_start": 1e-5, "product_entry": 1e-12, "product_multiply": 4e-15,
         "product_int32": 3e-13, "reduction_entry": 3e-12}


def made_up_samples(noise=0.0):
    """Exact times of the fused and unfused products, or with alternating errors."""
    samples, sign = {}, 1
    for n in (512, 1024, 4096, 16384):
        for k in (256, 1024, 4096):
            for backend in ("fused", "unfused"):
                terms = model.reduced_products(backend, n, k, 16)
                time = model.seconds(TRUTH, terms) * (1 + sign * noise)
                samples[backend, n, k] = terms, time
                sign = -sign
    return samples


class PerfModelTest(unittest.TestCase):
    def test_fit_finds_the_true_costs(self):
        fitted = model.fit(list(made_up_samples().values()))
        self.assertEqual(set(fitted), set(TRUTH))
        for name, value in TRUTH.items():
            self.assertAlmostEqual(fitted[name] / value, 1, places=6, msg=name)

    def test_large_times_do_not_dominate(self):
        # With relative errors, times of microseconds count as much as those of
        # seconds. A plain fit would leave errors far above the noise at small n.
        samples = made_up_samples(noise=0.01)
        errors = model.errors_of(model.fit(list(samples.values())), samples)
        self.assertLess(max(abs(e) for e in errors.values()), 0.02)

    def test_undetermined_cost_is_refused(self):
        # One shape cannot separate the fixed cost from the cost of an entry.
        terms = model.scaling(1024, 1024, 16)
        with self.assertRaises(ValueError):
            model.fit([(terms, 1.0), (terms, 1.0)])

    def test_negative_cost_is_refused(self):
        # Time that falls with the amount of work.
        with self.assertRaises(ValueError):
            model.fit([(model.scaling(1024, 1024, 16), 2.0),
                       (model.scaling(4096, 4096, 16), 1.0)])

    def test_left_out_shape_is_not_seen(self):
        # Make both times of one shape 1% longer. Its own prediction must not follow. A
        # larger change would also upset the fits that leave out the other shapes.
        samples = made_up_samples()
        for backend in ("fused", "unfused"):
            terms, time = samples[backend, 4096, 1024]
            samples[backend, 4096, 1024] = terms, 1.01 * time
        errors = model.left_out_errors(samples)
        self.assertAlmostEqual(errors["fused", 4096, 1024], 1 / 1.01 - 1, places=9)
        self.assertAlmostEqual(errors["unfused", 4096, 1024], 1 / 1.01 - 1, places=9)

    def test_blocks_are_rounded_up_to_full_rounds(self):
        # n = 512: 16 tiles of 128x128 for each of 16 moduli are 256 blocks, which need
        # three rounds of 108. One modulus still needs a whole round.
        self.assertEqual(model.selected_variant(512, 512), "128x128x64-p5-s8")
        self.assertEqual(model.rounded_entries(512, 512, 16), 324 * 128 * 128)
        self.assertEqual(model.rounded_entries(512, 512, 1), 108 * 128 * 128)

    def test_backends_differ_only_where_they_should(self):
        # Fused and unfused share the cost of everything except the INT32 output.
        fused = model.dgemm("fused", 4096, 1024, 16)
        unfused = model.dgemm("unfused", 4096, 1024, 16)
        self.assertEqual(set(unfused) - set(fused), {"product_int32", "reduction_entry"})
        self.assertEqual(fused, {name: unfused[name] for name in fused})

    def test_picks_the_faster_backend(self):
        # The model is right about the sign at the first shape and wrong at the second.
        # At the third the measured times are too close to have a winner.
        samples = {}
        for n, fused, unfused in ((1024, 1.0, 2.0), (2048, 2.0, 1.0), (4096, 1.0, 1.02)):
            for backend, time in (("fused", fused), ("unfused", unfused)):
                samples[backend, n, 512] = (model.reduced_products(backend, n, 512, 16),
                                            time)
        expected = {(1024, 512): True, (2048, 512): False, (4096, 512): None}
        self.assertEqual(model.picks(TRUTH, samples, "fused", "unfused"), expected)
        self.assertEqual(model.picks(TRUTH, samples, "unfused", "fused"), expected)

    def test_check_refuses_jobs_of_the_fit(self):
        # A check on data that the model has seen would prove nothing.
        root = Path(model.__file__).resolve().parent.parent
        result = subprocess.run(
            [sys.executable, model.__file__, "check", root / "tools/a100_model.json",
             "--dgemm", root / "results/30253384"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"used in the fit", result.stderr)

    def test_step_amounts(self):
        # 2 x 3 x 5 entries of A and B, 8 bytes read and 16 written for each.
        self.assertEqual(model.residues(3, 5, 16)["residues_byte"], 30 * 24)
        self.assertEqual(model.scaling(3, 5, 16)["scaling_entry"], 30)
        self.assertEqual(model.reconstruction(3, 5, 16)["crt_byte"], 9 * 24)
        self.assertEqual(model.reduction(3, 5, 16)["reduction_entry"], 9 * 16)


if __name__ == "__main__":
    unittest.main()
