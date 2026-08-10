from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import hil_run
from ci.hil_run import write_per_model_result
from ci.render_dashboard import merge_hil_results


class HilResultTests(unittest.TestCase):
    def test_board_credentials_require_only_host_user_and_key(self) -> None:
        configured = {
            "ZCU102_HOST": "zcu102.example",
            "ZCU102_USER": "hls4ml-ci",
            "ZCU102_SSH_KEY": "private-key",
        }
        with mock.patch.dict(os.environ, configured, clear=True):
            self.assertTrue(hil_run.board_credentials_configured())
        for missing in configured:
            with self.subTest(missing=missing), mock.patch.dict(
                os.environ,
                {name: value for name, value in configured.items() if name != missing},
                clear=True,
            ):
                self.assertFalse(hil_run.board_credentials_configured())

    def test_per_model_result_is_written_atomically_and_can_be_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            hil_dir = Path(directory) / "hil"
            path = write_per_model_result(hil_dir, "demo", {"model": "demo", "hil_status": "skipped"})
            self.assertEqual(path.name, "hil_results_demo.json")
            self.assertFalse(path.with_suffix(".json.tmp").exists())
            write_per_model_result(hil_dir, "demo", {"model": "demo", "hil_status": "pass"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["hil_status"], "pass")

    def test_hil_results_merge_by_model_without_mutating_source_rows(self) -> None:
        rows = [{"model": "one", "impl_lut": "10"}, {"model": "two", "impl_lut": "20"}]
        hil = [
            {
                "model": "two",
                "hil_status": "pass",
                "correctness": {"mae": 0.1, "mse": 0.2},
                "latency": {"unit": "us", "mean": 12.5, "p95": 15.0},
                "throughput": {
                    "inferences_per_second": 100.0,
                    "pixels_per_second": 78400.0,
                    "pixels_per_image": 784,
                },
                "power": {
                    "status": "measured",
                    "coverage": "total",
                    "idle_mean_w": 2.0,
                    "active_mean_w": 2.5,
                    "active_peak_w": 2.8,
                    "dynamic_mean_w": 0.5,
                },
                "energy_efficiency": {
                    "pixels_per_second_per_watt": 31360.0,
                    "pixels_per_second_per_dynamic_watt": 156800.0,
                },
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            hil_path = Path(directory) / "hil_results.json"
            hil_path.write_text(json.dumps(hil), encoding="utf-8")
            merged = merge_hil_results(rows, hil_path)
        self.assertNotIn("hil_status", rows[1])
        self.assertNotIn("hil_status", merged[0])
        self.assertEqual(merged[1]["hil_status"], "pass")
        self.assertEqual(merged[1]["hil_inferences_per_second"], 100.0)
        self.assertEqual(merged[1]["hil_pixels_per_second"], 78400.0)
        self.assertEqual(merged[1]["hil_latency_mean_us"], 12.5)
        self.assertEqual(merged[1]["hil_latency_p95_us"], 15.0)
        self.assertEqual(merged[1]["hil_measured_active_power_w"], 2.5)
        self.assertEqual(
            merged[1]["hil_measured_pixels_per_second_per_watt"], 31360.0
        )

    def test_stage5_surfaces_model_failure_reason(self) -> None:
        rows = [{"model": "demo"}]
        hil = [{"model": "demo", "hil_status": "skipped", "hil_reason": "missing_stage3_artifact"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hil_results.json"
            path.write_text(json.dumps(hil), encoding="utf-8")
            merged = merge_hil_results(rows, path)
        self.assertEqual(merged[0]["hil_status"], "skipped")
        self.assertEqual(merged[0]["hil_reason"], "missing_stage3_artifact")

    def test_hil_power_does_not_replace_synthesis_power(self) -> None:
        rows = [{"model": "demo", "power_total_w": "4.2", "power_dynamic_w": "3.1"}]
        hil = [{
            "model": "demo",
            "hil_status": "pass",
            "power": {"status": "measured", "coverage": "subset", "active_mean_w": 2.5},
            "energy_efficiency": {"pixels_per_second_per_watt": None},
        }]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hil_results.json"
            path.write_text(json.dumps(hil), encoding="utf-8")
            merged = merge_hil_results(rows, path)

        self.assertEqual(merged[0]["power_total_w"], "4.2")
        self.assertEqual(merged[0]["power_dynamic_w"], "3.1")
        self.assertEqual(merged[0]["hil_measured_active_power_w"], 2.5)
        self.assertIsNone(merged[0]["hil_measured_pixels_per_second_per_watt"])

    def test_dashboard_never_derives_hil_efficiency_from_synthesis_power(self) -> None:
        template = Path("ci/dashboard_template.html").read_text(encoding="utf-8")
        self.assertIn(
            "safeFloat(d.hil_measured_pixels_per_second_per_watt)", template
        )
        self.assertNotIn("(pixelThr && pwr) ? (pixelThr / pwr)", template)

    def test_unconfigured_board_persists_per_model_and_merged_skip_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "ci_artifacts"
            artifacts.mkdir()
            (artifacts / "model_comparison.json").write_text(
                json.dumps([{"model": "one"}, {"model": "two"}]),
                encoding="utf-8",
            )
            cleared = {
                name: ""
                for name in (
                    "ZCU102_HOST",
                    "ZCU102_USER",
                    "ZCU102_SSH_KEY",
                )
            }
            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                with mock.patch.dict(os.environ, cleared, clear=False):
                    self.assertEqual(hil_run.main(), 1)
            finally:
                os.chdir(old_cwd)

            merged = json.loads(
                (artifacts / "hil/hil_results.json").read_text(encoding="utf-8")
            )
            self.assertEqual([entry["model"] for entry in merged], ["one", "two"])
            self.assertTrue(all(entry["hil_status"] == "skipped" for entry in merged))
            self.assertTrue(
                all(entry["skip_reason"] == "board_not_configured" for entry in merged)
            )
            self.assertTrue((artifacts / "hil/hil_results_one.json").exists())
            self.assertTrue((artifacts / "hil/hil_results_two.json").exists())


if __name__ == "__main__":
    unittest.main()
