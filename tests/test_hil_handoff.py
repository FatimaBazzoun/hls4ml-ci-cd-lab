from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import compare_models
from ci.hil_handoff import REQUIRED_FILES, validate_handoff


VALID_SHA = "a" * 40


class HilHandoffTests(unittest.TestCase):
    def make_handoff(self, root: Path, model: str = "demo") -> Path:
        for name in REQUIRED_FILES:
            (root / name).write_text("placeholder\n", encoding="utf-8")
        (root / "tb_input_features.dat").write_text("1 2\n3 4\n", encoding="utf-8")
        (root / "tb_output_predictions.dat").write_text("0.1 0.9\n0.8 0.2\n", encoding="utf-8")
        manifest = {
            "model_name": model,
            "x_shape": [2, 2],
            "y_shape": [2, 2],
            "pixels_per_image": 2,
            "pixel_semantics": "input_elements_per_inference",
            "dtype": "float32",
            "ip_instance_name": "demo_project_axi_stream_1",
            "bindto": "xilinx.com:hls:demo_project_axi_stream:1.0",
            "batch_size_register_offset": "0x10",
            "hls4ml_commit": VALID_SHA,
        }
        (root / "hil_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return root

    def make_stage3_export(self, root: Path, model: str = "demo") -> Path:
        project = root / "results" / model / f"hls4ml_project_{model}_unified"
        export = project / "export"
        reports = project / "final_reports"
        export.mkdir(parents=True)
        reports.mkdir(parents=True)
        (reports / "impl_1_full_util_routed.rpt").write_text("fixture\n", encoding="utf-8")
        (reports / "impl_1_test_timing_summary_routed.rpt").write_text(
            "fixture\n", encoding="utf-8"
        )
        self.make_handoff(export, model)
        return export

    def run_compare_models(self, root: Path) -> None:
        old_cwd = Path.cwd()
        try:
            os.chdir(root)
            with mock.patch.object(
                compare_models, "parse_utilization", return_value={"impl_lut": "1"}
            ), mock.patch.object(
                compare_models, "parse_timing_summary", return_value={"wns_ns": "0.1"}
            ):
                compare_models.main()
        finally:
            os.chdir(old_cwd)

    def test_stage3_export_is_staged_as_complete_valid_hil_handoff(self) -> None:
        required = set(REQUIRED_FILES)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_stage3_export(root)
            self.run_compare_models(root)
            staged = root / "ci_artifacts" / "demo"
            self.assertEqual(required, {path.name for path in staged.iterdir()} & required)
            self.assertTrue(validate_handoff(staged, "demo").ok)

        for missing_name in sorted(required):
            with self.subTest(missing=missing_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                export = self.make_stage3_export(root)
                (export / missing_name).unlink()
                self.run_compare_models(root)
                validation = validate_handoff(root / "ci_artifacts" / "demo", "demo")
                self.assertFalse(validation.ok)
                self.assertIn(missing_name, validation.missing_files)

    def test_complete_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = validate_handoff(self.make_handoff(Path(directory)), "demo")
        self.assertTrue(result.ok)
        self.assertIsNotNone(result.manifest)

    def test_each_required_file_can_be_reported_missing(self) -> None:
        for missing_name in REQUIRED_FILES:
            with self.subTest(missing_name=missing_name), tempfile.TemporaryDirectory() as directory:
                root = self.make_handoff(Path(directory))
                (root / missing_name).unlink()
                result = validate_handoff(root, "demo")
                self.assertFalse(result.ok)
                self.assertEqual(result.reason, "missing_stage3_artifact")
                self.assertEqual(result.missing_files, [missing_name])

    def test_model_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = validate_handoff(self.make_handoff(Path(directory), "other"), "demo")
        self.assertFalse(result.ok)
        self.assertIn("manifest_model_mismatch", result.reason or "")

    def test_sha_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_handoff(Path(directory))
            manifest = json.loads((root / "hil_manifest.json").read_text(encoding="utf-8"))
            manifest["hls4ml_commit"] = "moving-branch"
            (root / "hil_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = validate_handoff(root, "demo")
        self.assertFalse(result.ok)
        self.assertIn("invalid_hls4ml_commit", result.reason or "")

    def test_input_shape_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_handoff(Path(directory))
            manifest = json.loads((root / "hil_manifest.json").read_text(encoding="utf-8"))
            manifest["x_shape"] = [99, 2]
            (root / "hil_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = validate_handoff(root, "demo")
        self.assertFalse(result.ok)
        self.assertIn("manifest_x_shape_mismatch", result.reason or "")

    def test_output_shape_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_handoff(Path(directory))
            manifest = json.loads((root / "hil_manifest.json").read_text(encoding="utf-8"))
            manifest["y_shape"] = [2, 99]
            (root / "hil_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = validate_handoff(root, "demo")
        self.assertFalse(result.ok)
        self.assertIn("manifest_y_shape_mismatch", result.reason or "")

    def test_vector_row_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_handoff(Path(directory))
            (root / "tb_output_predictions.dat").write_text("0.1 0.9\n", encoding="utf-8")
            manifest = json.loads((root / "hil_manifest.json").read_text(encoding="utf-8"))
            manifest["y_shape"] = [1, 2]
            (root / "hil_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = validate_handoff(root, "demo")
        self.assertFalse(result.ok)
        self.assertIn("test_vector_row_count_mismatch", result.reason or "")

    def test_malformed_manifest_shapes_are_structured_validation_failures(self) -> None:
        for bad_shape in (None, 3, "2,2", {}, [], [2], [2, 0], [True, 2]):
            with self.subTest(bad_shape=bad_shape), tempfile.TemporaryDirectory() as directory:
                root = self.make_handoff(Path(directory))
                manifest_path = root / "hil_manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["x_shape"] = bad_shape
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                result = validate_handoff(root, "demo")
                self.assertFalse(result.ok)
                self.assertIn("invalid_manifest", result.reason or "")

    def test_malformed_manifest_scalar_fields_are_rejected(self) -> None:
        for field, value in (("model_name", None), ("dtype", 32), ("bindto", "")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = self.make_handoff(Path(directory))
                manifest_path = root / "hil_manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest[field] = value
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                result = validate_handoff(root, "demo")
                self.assertFalse(result.ok)
                self.assertIn("invalid_manifest", result.reason or "")

    def test_missing_or_invalid_pixel_metadata_is_rejected(self) -> None:
        for field, value in (
            ("pixels_per_image", None),
            ("pixels_per_image", 0),
            ("pixels_per_image", True),
            ("pixel_semantics", "spatial_only"),
        ):
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as directory:
                root = self.make_handoff(Path(directory))
                manifest_path = root / "hil_manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if value is None:
                    manifest.pop(field)
                else:
                    manifest[field] = value
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                result = validate_handoff(root, "demo")
                self.assertFalse(result.ok)
                self.assertIn("invalid_manifest", result.reason or "")

    def test_every_vector_row_and_token_is_validated(self) -> None:
        for payload in ("1 2\n3\n", "1 2\nthree 4\n", "\n \n", "1 inf\n3 4\n"):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as directory:
                root = self.make_handoff(Path(directory))
                (root / "tb_input_features.dat").write_text(payload, encoding="utf-8")
                result = validate_handoff(root, "demo")
                self.assertFalse(result.ok)
                self.assertIn("unreadable_test_vectors", result.reason or "")


if __name__ == "__main__":
    unittest.main()
