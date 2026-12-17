import unittest
from statistics import fmean

from csc.archive import archived_run, markdown, results
from csc.config import LEGACY_DEFAULTS, normalize_config
from csc.dependencies import ROOT
from csc.verify import CONFIG, TARGETS, matches


class TestArchive(unittest.TestCase):
    def test_report_matches_checked_in_docs(self):
        rows = results()
        self.assertEqual(len(rows), 12)
        self.assertIn(markdown(rows), (ROOT / "docs/reproduction.md").read_text())
        readme = (ROOT / "README.md").read_text()
        for label, i in (("Paper", 2), ("Archived runs", 3)):
            clean = fmean(row[i] for row in rows)
            robust = fmean(row[i + 2] for row in rows)
            self.assertIn(f"| {label} | {clean:.2f}% | {robust:.2f}% |", readme)
        exact = [n for n, _, pc, c, pr, r in rows if matches([c, r], [pc, pr])]
        self.assertEqual(exact, ["cifar10"])

    def test_archive_coverage(self):
        folders = [archived_run(name).parent.name for name in TARGETS]
        self.assertEqual(folders.count("rtx3090"), 3)
        self.assertEqual(folders.count("h20"), 9)

    def test_legacy_configuration(self):
        legacy = {k: v for k, v in CONFIG.items() if k not in LEGACY_DEFAULTS}
        self.assertEqual(normalize_config(legacy), CONFIG)
        with self.assertRaisesRegex(ValueError, "Missing settings"):
            normalize_config({**legacy, "warmup_steps": 5})
