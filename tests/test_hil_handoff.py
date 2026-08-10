from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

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
            "dtype": "float32",
            "ip_instance_name": "demo_project_axi_stream_1",
            "bindto": "xilinx.com:hls:demo_project_axi_stream:1.0",
            "batch_size_register_offset": "0x10",
            "hls4ml_commit": VALID_SHA,
        }
        (root / "hil_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return root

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
