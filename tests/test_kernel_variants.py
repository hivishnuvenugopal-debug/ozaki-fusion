"""Tests of the kernel variant generator and the tuning script. They need no GPU."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import gen_kernel_variants as gen  # noqa: E402  (needs the path set above)
import tune_kernels as tune  # noqa: E402


class GeneratorTest(unittest.TestCase):
    def test_variant_list_is_valid(self):
        gen.check(gen.VARIANTS)

    def test_bad_lists_are_rejected(self):
        good = gen.Variant(128, 128, 64, 5, 8)
        for bad in ([], [good, good],
                    [good._replace(swizzle=s) for s in range(1, 8)],  # too many
                    [good._replace(m=96)], [good._replace(k=32)],
                    [good._replace(stages=1)],
                    [good._replace(stages=11)]):  # too much shared memory
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gen.check(bad)

    def test_unknown_tuned_variant_is_rejected(self):
        # Happens if the list is changed without tuning again.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tuned.csv"
            path.write_text("mn,k,variant\n1024,1024,1x2x3-p4-s5\n")
            with self.assertRaises(ValueError):
                gen.read_tuned(path, gen.VARIANTS)
            path.write_text("mn,k,variant\n")
            self.assertEqual(gen.read_tuned(path, gen.VARIANTS), [(1, 1, 0)])

    def test_unchanged_files_are_not_written(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "file"
            gen.write_if_changed(path, "a")
            path.chmod(0o444)  # a second write would fail
            gen.write_if_changed(path, "a")
            self.assertEqual(path.read_text(), "a")


class TuningTest(unittest.TestCase):
    def test_default_wins_unless_clearly_slower(self):
        same = {"first": 1.0, "other": 1.0}
        for fused, want in ((0.995, "first"), (0.98, "other"), (1.1, "first")):
            times = {"first": 1.0, "other": fused}
            self.assertEqual(tune.choose(times, same, "first"), want, fused)

    def test_variant_that_slows_unfused_is_rejected(self):
        fused = {"first": 1.0, "best": 0.90, "second": 0.95}
        unfused = {"first": 2.0, "best": 2.1, "second": 2.0}
        self.assertEqual(tune.choose(fused, unfused, "first"), "second")

    def test_closest_shape_in_logarithms(self):
        tuned = [(1024, 1024, "small"), (4096, 4096, "large"), (4096, 256, "flat")]
        for mn, k, want in ((1024, 1024, "small"), (100, 100, "small"),
                            (3000, 3000, "large"), (16384, 16384, "large"),
                            (8192, 300, "flat")):
            self.assertEqual(tune.select(tuned, mn, k), want, (mn, k))

    def test_loss(self):
        self.assertAlmostEqual(tune.loss({"a": 1.0, "b": 1.1}, "b"), 10.0)


if __name__ == "__main__":
    unittest.main()
