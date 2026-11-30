"""The paths report names the build it came from, and its rows still read the same.

The first line is a banner: which build of the plugin, on which torch.  A bug
report then starts with that line instead of a guess.  Everything under it is
what the node printed before the banner existed, unchanged.

The version is read from version.py rather than written out here: a release
bumps one string, not this file.

    python tests/test_utilities_report.py
"""

import importlib
import importlib.util
import re
import sys
import unittest
from pathlib import Path

import comfy_stub
import torch

ROOT = Path(__file__).resolve().parents[1]

comfy_stub.install(ROOT)
if "ysc_flowhmr" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)

utilities = importlib.import_module("ysc_flowhmr.nodes.utilities")
paths = importlib.import_module("ysc_flowhmr.flowhmr_core.paths")
version = importlib.import_module("ysc_flowhmr.version")


class Report(unittest.TestCase):
    def setUp(self):
        self.report, self.missing = utilities.FlowHMRModelPaths.execute(show_found=False).args
        self.lines = self.report.split("\n")

    def test_the_version_is_semantic(self):
        self.assertRegex(version.__version__, r"^\d+\.\d+\.\d+$")

    def test_the_registry_entry_names_the_same_version(self):
        """A release bumps version.py; pyproject.toml is the copy that drifts."""
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        found = re.search(r'^version = "([^"]+)"$', text, re.MULTILINE)
        self.assertIsNotNone(found, "pyproject.toml has no [project] version")
        self.assertEqual(found.group(1), version.__version__)

    def test_first_line_names_the_build(self):
        self.assertEqual(self.lines[0], f"ysc-flowhmr {version.__version__} | torch {torch.__version__}")

    def test_the_old_header_lines_are_untouched(self):
        self.assertTrue(self.lines[1].startswith("model root: "), self.lines[1])
        self.assertTrue(self.lines[2].startswith("bodies: "), self.lines[2])
        self.assertEqual(self.lines[3], "source trees (empty input resolves to):")

    def test_one_row_per_file_and_they_still_read_the_same(self):
        rows = paths.optional_report()
        self.assertEqual(len(self.lines[-len(rows):]), len(rows))
        for row, line in zip(rows, self.lines[-len(rows):]):
            self.assertTrue(line.startswith("["), line)
            self.assertIn(f"{row['name']:<24} models/{row['relative']}", line)

    def test_the_missing_output_carries_no_banner(self):
        self.assertNotIn("ysc-flowhmr", self.missing)


if __name__ == "__main__":
    unittest.main()
