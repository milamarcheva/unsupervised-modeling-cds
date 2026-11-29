"""Regression checks using saved predictions and temporary run directories."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import eval_outputs as evaluator
import rerun_missing_mlucompliant as rerunner


ROOT = Path(__file__).resolve().parents[1]


class PairedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.groups = ["compliant", "noncompliant"]
        self.gold = ["N V", "N P"]
        for group in self.groups:
            (self.root / group).mkdir()

    def run_dir(self, group, order=0, prediction="0 1\n0 2\n", prefix="model"):
        name = f"{prefix}_0_1_2_3_4_5_{group}Stages_order{order}.out"
        path = self.root / group / name
        path.mkdir()
        if prediction is not None:
            (path / "stage2.current.test.pred.0").write_text(prediction)
        return path

    def evaluate(self, strict=False):
        with contextlib.redirect_stderr(io.StringIO()):
            return evaluator.evaluate_group_runs(
                self.root, self.groups, self.gold, strict=strict
            )

    def test_complete_pair_scores_both_conditions(self):
        for group in self.groups:
            self.run_dir(group)
        rows, skipped = self.evaluate()
        self.assertEqual(skipped, 0)
        self.assertEqual({row["group"] for row in rows}, set(self.groups))
        self.assertTrue(all(row["acc_one2one"] == 1 for row in rows))

    def test_missing_counterpart_drops_only_its_pair(self):
        for group in self.groups:
            self.run_dir(group)
        self.run_dir("compliant", order=1)
        rows, skipped = self.evaluate()
        self.assertEqual((len(rows), skipped), (2, 2))
        self.assertTrue(all(row["order"] == "0" for row in rows))
        with self.assertRaises(FileNotFoundError):
            self.evaluate(strict=True)

    def test_bad_prediction_drops_both_conditions(self):
        self.run_dir("compliant")
        bad = self.run_dir("noncompliant", prediction="0\n0 2\n")
        self.assertEqual(self.evaluate(), ([], 2))
        with self.assertRaises(evaluator.AlignmentError):
            self.evaluate(strict=True)
        (bad / "stage2.current.test.pred.0").unlink()
        self.assertEqual(self.evaluate(), ([], 2))
        with self.assertRaises(FileNotFoundError):
            self.evaluate(strict=True)

    def test_duplicate_pair_keys_are_rejected(self):
        self.run_dir("compliant")
        self.run_dir("compliant", prefix="another_model")
        with self.assertRaisesRegex(ValueError, "Duplicate paired run key"):
            self.evaluate()

    def test_aligned_fallback_after_bad_preferred_prediction(self):
        path = self.run_dir("compliant")
        (path / "test.current.test.pred.test_all").write_text("0\n")
        chosen, _ = evaluator.choose_prediction_file(path, self.gold)
        self.assertEqual(chosen.name, "stage2.current.test.pred.0")


class RerunDetectionTests(unittest.TestCase):
    def test_missing_empty_and_unfinished_runs_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["missing", "empty", "no_status", "running", "done"]
            expected = {"combo": {i: {"dir_name": name}
                                  for i, name in enumerate(names)}}
            for name in names[1:]:
                (root / name).mkdir()
            (root / "no_status" / "log").write_text("started\n")
            for name in ["running", "done"]:
                (root / name / "output.map").write_text(f"exec.status\t{name}\n")
            with patch.object(rerunner, "OUTPUTS_DIR", root):
                problems = rerunner.list_problem_runs(expected)
            self.assertEqual({r["dir_name"] for r in problems}, set(names[:-1]))
            self.assertTrue(all("reason" not in row for row in expected["combo"].values()))


class SavedBaselineTests(unittest.TestCase):
    def test_all_eight_published_baselines_keep_their_scores(self):
        base = ROOT / "experiments" / "baseline-experiments"
        recorded = json.loads((base / "results_with_logz.json").read_text())
        for language, checkpoints in recorded.items():
            gold = evaluator.read_lines(
                ROOT / "sample-data" / f"{language}_categoryinduction_gold" / "all_tags.txt"
            )
            for passes, expected in checkpoints.items():
                with self.subTest(language=language, passes=passes):
                    path = (base / "provenance" / f"{language}_original_stage2.current.test.pred.0"
                            if passes == "1" else base / expected["source"])
                    predicted = evaluator.read_lines(path)
                    evaluator.validate_alignment(predicted, gold, path)
                    vi, vi_norm = evaluator.variation_of_information(
                        evaluator.flatten(gold), evaluator.flatten(predicted)
                    )
                    actual = {
                        "vi": vi, "vi_norm": vi_norm,
                        "many_to_one": evaluator.mapping_accuracy(predicted, gold, "many2one"),
                        "one_to_one": evaluator.mapping_accuracy(predicted, gold, "one2one"),
                    }
                    for metric, value in actual.items():
                        self.assertAlmostEqual(value, expected[metric], places=12, msg=metric)


if __name__ == "__main__":
    unittest.main()
