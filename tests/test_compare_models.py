from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import compare_models


class CompareModelsAvailabilityTests(unittest.TestCase):
    def make_model(self, root: Path, model: str, *, complete: bool = True) -> Path:
        model_dir = root / "results" / model
        reports = (
            model_dir / f"hls4ml_project_{model}_unified" / "final_reports"
        )
        reports.mkdir(parents=True)
        if complete:
            (reports / "impl_1_full_util_routed.rpt").write_text(
                "utilization fixture\n", encoding="utf-8"
            )
            (reports / "impl_1_test_timing_summary_routed.rpt").write_text(
                "timing fixture\n", encoding="utf-8"
            )
        return model_dir

    def run_compare(self, root: Path) -> tuple[int, list[dict]]:
        previous = Path.cwd()
        os.chdir(root)
        try:
            with mock.patch.object(
                compare_models, "parse_utilization", return_value={"impl_lut": "1"}
            ), mock.patch.object(
                compare_models, "parse_timing_summary", return_value={"wns_ns": "0.1"}
            ):
                status = compare_models.main()
            rows = json.loads(
                (root / "ci_artifacts/model_comparison.json").read_text(
                    encoding="utf-8"
                )
            )
            return status, rows
        finally:
            os.chdir(previous)

    def test_two_complete_models_and_one_missing_produce_two_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_model(root, "model_a")
            self.make_model(root, "model_b")

            status, rows = self.run_compare(root)

        self.assertEqual(status, 0)
        self.assertEqual([row["model"] for row in rows], ["model_a", "model_b"])

    def test_incomplete_model_does_not_block_complete_models(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_model(root, "complete")
            self.make_model(root, "incomplete", complete=False)

            status, rows = self.run_compare(root)

        self.assertEqual(status, 0)
        self.assertEqual([row["model"] for row in rows], ["complete"])

    def test_no_complete_models_writes_empty_result_and_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_model(root, "incomplete", complete=False)

            status, rows = self.run_compare(root)

        self.assertEqual(status, 1)
        self.assertEqual(rows, [])

    def test_no_model_artifacts_writes_empty_result_and_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            status, rows = self.run_compare(Path(directory))

        self.assertEqual(status, 1)
        self.assertEqual(rows, [])


if __name__ == "__main__":
    unittest.main()
