"""Tests of scripts/summarize_accuracy.py with made-up errors."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import summarize_accuracy as summary  # noqa: E402  (needs the path set above)


class SummaryTest(unittest.TestCase):
    def limit(self, rows):
        """Answer for the relative error. rows: (seed, num_moduli, relative error)."""
        text = "input,spread,k,seed,num_moduli,relative,componentwise,normwise\n"
        text += "".join(f"phi,0.5,64,{s},{n},{e},0,0\n" for s, n, e in rows)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sweep.csv"
            path.write_text(text)
            return summary.smallest_sufficient(summary.read(path)["phi", 0.5, 64],
                                               "relative")

    def test_smallest_number_as_good_as_native(self):
        self.assertEqual(self.limit([(1, 0, 2.0), (1, 14, 3.0), (1, 15, 2.0),
                                     (1, 16, 1.0)]), 15)

    def test_none_is_sufficient(self):
        self.assertIsNone(self.limit([(1, 0, 1.0), (1, 14, 3.0), (1, 15, 2.0)]))

    def test_worst_seed_counts(self):
        self.assertEqual(self.limit([(1, 0, 1.0), (2, 0, 1.0), (1, 14, 0.5),
                                     (2, 14, 1.5), (1, 15, 0.5), (2, 15, 0.5)]), 15)

    def test_lucky_small_number_does_not_count(self):
        # 14 moduli look sufficient, but 15 are not: chance, not a safe choice.
        self.assertEqual(self.limit([(1, 0, 1.0), (1, 14, 0.9), (1, 15, 1.1),
                                     (1, 16, 0.1)]), 16)

    def test_nan_is_never_sufficient(self):
        self.assertIsNone(self.limit([(1, 0, 1.0), (1, 14, "nan"), (2, 14, 0.5)]))


if __name__ == "__main__":
    unittest.main()
