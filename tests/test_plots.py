"""Test that one command draws all figures, and draws them the same way every time."""

import re
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "plot_all.py"


class PlotTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("matplotlib"), "needs matplotlib")
    def test_same_files_every_time(self):
        with tempfile.TemporaryDirectory() as first, \
                tempfile.TemporaryDirectory() as second:
            for folder in (first, second):
                subprocess.run([sys.executable, SCRIPT, folder], check=True,
                               stdout=subprocess.DEVNULL)
            names = sorted(p.name for p in Path(first).iterdir())
            # Every stored figure can be drawn again, and none is missing.
            self.assertEqual(names, sorted(
                p.name for p in (ROOT / "docs" / "figures").iterdir()))
            for name in names:
                self.assertEqual((Path(first) / name).read_bytes(),
                                 (Path(second) / name).read_bytes(), name)

    def test_figures_in_the_documents_exist(self):
        for page in (ROOT / "README.md", ROOT / "results" / "README.md"):
            for target in re.findall(r"!\[[^]]*\]\(([^)]+)\)", page.read_text()):
                self.assertTrue((page.parent / target).is_file(), (page, target))


if __name__ == "__main__":
    unittest.main()
