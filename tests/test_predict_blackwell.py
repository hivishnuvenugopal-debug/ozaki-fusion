"""Tests of scripts/predict_blackwell.py with invented GPUs."""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import perf_model  # noqa: E402  (needs the path set above)
import predict_blackwell as blackwell  # noqa: E402

PARAMETERS = json.loads((ROOT / "tools" / "a100_model.json").read_text())["parameters"]
RULES = ("efficiency", "supply")
SHAPES = [(n, k, 16) for n in (1024, 16384) for k in (256, 16384)]


class PredictTest(unittest.TestCase):
    def test_a100_predicts_itself(self):
        for rule in RULES:
            same = blackwell.scale(PARAMETERS, blackwell.A100, rule)
            for name, value in PARAMETERS.items():
                self.assertAlmostEqual(same[name] / value, 1, places=12, msg=name)

    def test_twice_the_hardware_halves_all_but_the_fixed_cost(self):
        twice = {name: 2 * value for name, value in blackwell.A100.items()}
        for rule in RULES:
            scaled = blackwell.scale(PARAMETERS, twice, rule)
            for name, value in PARAMETERS.items():
                factor = 1 if name.endswith("_start") else 0.5
                self.assertAlmostEqual(scaled[name] / value, factor, places=12, msg=name)

    def test_each_figure_changes_the_costs_that_it_limits(self):
        # Double one figure at a time and see which costs react.
        expected = {
            "fp64": {"native_entry", "native_multiply"},
            "int8": {"product_multiply", "cublas_multiply", "cublas_slowdown"},
            "memory": {"scaling_entry", "residues_byte", "crt_byte", "reduction_entry",
                       "product_entry", "product_int32", "cublas_entry"}}
        for figure, names in expected.items():
            gpu = {**blackwell.A100, figure: 2 * blackwell.A100[figure]}
            scaled = blackwell.scale(PARAMETERS, gpu, "efficiency")
            self.assertEqual({n for n in scaled
                              if abs(scaled[n] / PARAMETERS[n] - 1) > 1e-9}, names)

    def test_rules_differ_only_in_the_multiply_loop(self):
        a, b = (blackwell.scale(PARAMETERS, blackwell.GPUS["B200"], r) for r in RULES)
        self.assertEqual({name for name in a if abs(a[name] / b[name] - 1) > 1e-9},
                         {"product_multiply", "cublas_multiply", "cublas_slowdown"})

    def test_supply_rule_keeps_the_time_lost_beyond_the_peak(self):
        # Without memory limits getting better, only the time at the peak rate shrinks.
        gpu = {**blackwell.A100, "int8": 10 * blackwell.A100["int8"]}
        ideal = 2 / blackwell.A100["int8"]
        scaled = blackwell.scale(PARAMETERS, gpu, "supply")["product_multiply"]
        self.assertAlmostEqual(scaled / (PARAMETERS["product_multiply"] - 0.9 * ideal), 1,
                               places=12)

    def test_published_values_can_be_compared(self):
        # Every published row gets a line, below two lines of table header.
        path = ROOT / "docs" / "published_b200.csv"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            blackwell.compare(PARAMETERS, path)
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines) - 2, len(path.read_text().splitlines()) - 1)
        # 137.1 published, 139 predicted for the same shape and number of moduli.
        self.assertIn("| GEMMul8 | 16384 | 16384 | 16 | 137.1 | 139 (115 to 171) | +2% "
                      "| yes | 1.09 ms |", lines)

    def test_range_contains_the_central_value_and_respects_the_peak(self):
        for gpu in blackwell.GPUS.values():
            for shape in SHAPES:
                n, k, moduli = shape
                work = 2 * n * n * k * moduli
                low, middle, high = blackwell.predict(
                    PARAMETERS, gpu, perf_model.dgemm("cublas", *shape), work)
                self.assertLess(low, middle)
                self.assertLess(middle, high)
                peak = gpu.get("int8_limits", (gpu["int8"],))[-1]
                self.assertGreaterEqual(low * peak, work * (1 - 1e-12))


if __name__ == "__main__":
    unittest.main()
