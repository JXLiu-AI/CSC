import json
import tempfile
import unittest
from pathlib import Path

from csc import verify as v


class TestVerification(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.name = "dtd"
        self.n = v.SPLITS[self.name]["count"]
        self.meta = dict(
            dataset=self.name,
            config=v.CONFIG,
            limit_batches=None,
            expected=self.n,
            checkpoint_sha256=v.CLIP_SHA,
            ttc=v.REVISION,
            prompts_sha256=v.SPLITS[self.name]["prompts_sha256"],
        )
        self.rows = [
            dict(
                batch=i,
                size=min(256, self.n - start),
                correct=dict.fromkeys(v.METRICS, 1),
            )
            for i, start in enumerate(range(0, self.n, 256))
        ]
        k = len(self.rows)
        self.result = dict(
            inputs_sha256="0" * 64,
            seen=self.n,
            correct=dict.fromkeys(v.METRICS, k),
            accuracy=dict.fromkeys(v.METRICS, 100 * k / self.n),
        )

    def run_check(self):
        (self.folder / "manifest.json").write_text(json.dumps(self.meta))
        (self.folder / "result.json").write_text(json.dumps(self.result))
        (self.folder / "batches.jsonl").write_text(
            "\n".join(map(json.dumps, self.rows))
        )
        return v.verify_run(self.folder, self.name)

    def test_complete_but_mismatched(self):
        self.assertFalse(v.matches(self.run_check(), v.TARGETS[self.name]))

    def test_archive_rejects_different_inputs(self):
        import shutil

        from csc.compare import compare

        self.run_check()
        archive = self.folder / "archive"
        archive.mkdir()
        for filename in ("manifest.json", "result.json", "batches.jsonl"):
            shutil.copy(self.folder / filename, archive)
        self.assertEqual(compare(self.folder, archive, self.name), self.run_check())
        self.result["inputs_sha256"] = "1" * 64
        self.run_check()
        with self.assertRaisesRegex(ValueError, "inputs_sha256"):
            compare(self.folder, archive, self.name)

    def test_rounded_comparison(self):
        self.assertTrue(v.matches([80.6, 66.09], [80.60, 66.09]))
        self.assertFalse(v.matches([80.6, 66.08], [80.60, 66.09]))

    def test_incomplete(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.run_check()

    def test_duplicate(self):
        self.rows[1] = self.rows[0]
        with self.assertRaises(ValueError):
            self.run_check()

    def test_edited_accuracy(self):
        self.result["accuracy"]["robust"] = 99.99
        with self.assertRaises(ValueError):
            self.run_check()

    def test_smoke(self):
        self.meta["limit_batches"] = 1
        with self.assertRaises(ValueError):
            self.run_check()

    def test_continuous(self):
        self.meta["sequence"] = ["cifar10", "dtd"]
        with self.assertRaises(ValueError):
            self.run_check()

    def test_other_protocol(self):
        self.meta["config"] = {**v.CONFIG, "shuffle": True}
        with self.assertRaises(ValueError):
            self.run_check()

    def test_modified_objective(self):
        for key in ("warmup_steps", "sacu_temperature", "sharpen_temperature"):
            with self.subTest(key=key):
                self.meta["config"] = {**v.CONFIG, key: 1}
                with self.assertRaisesRegex(ValueError, "non-reference"):
                    self.run_check()

    def test_targets(self):
        self.assertEqual(set(v.TARGETS), set(v.SPLITS))
        self.assertEqual(len(v.TARGETS), 12)
        self.assertTrue(
            v.matches(
                [sum(col) / 12 for col in zip(*v.TARGETS.values(), strict=True)],
                [61.88, 57.08],
            )
        )
