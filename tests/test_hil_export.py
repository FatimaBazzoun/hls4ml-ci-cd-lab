from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import hil_export
from ci.hil_handoff import REQUIRED_FILES, validate_handoff


VALID_SHA = "a" * 40


class HilExportTests(unittest.TestCase):
    def make_project(self, root: Path) -> Path:
        output = root / "hls4ml_project_demo_unified"
        export = output / "export"
        tb_data = output / "tb_data"
        export.mkdir(parents=True)
        tb_data.mkdir()
        (export / "system.bit").write_bytes(b"bitstream")
        (export / "system.hwh").write_text("hwh fixture\n", encoding="utf-8")
        (export / "axi_stream_driver.py").write_text(
            "# driver fixture\n", encoding="utf-8"
        )
        (tb_data / "tb_input_features.dat").write_text(
            "1 2\n3 4\n", encoding="utf-8"
        )
        (tb_data / "tb_output_predictions.dat").write_text(
            "0.1 0.9\n0.8 0.2\n", encoding="utf-8"
        )
        (tb_data / "rtl_cosim_results.log").write_text(
            "0.1 0.9\n0.8 0.2\n", encoding="utf-8"
        )
        return output

    def finalize(self, output: Path) -> None:
        with mock.patch.object(
            hil_export, "pinned_hls4ml_commit", return_value=VALID_SHA
        ):
            hil_export.finalize_hil_export(
                output, "demo", "demo_project_axi_stream"
            )

    def test_successful_export_preserves_six_file_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.make_project(Path(directory))
            original_bit = (output / "export/system.bit").read_bytes()
            original_hwh = (output / "export/system.hwh").read_text(encoding="utf-8")
            original_driver = (output / "export/axi_stream_driver.py").read_text(
                encoding="utf-8"
            )
            self.finalize(output)

            export = output / "export"
            self.assertEqual(
                set(REQUIRED_FILES),
                {path.name for path in export.iterdir()} & set(REQUIRED_FILES),
            )
            self.assertEqual((export / "system.bit").read_bytes(), original_bit)
            self.assertEqual(
                (export / "system.hwh").read_text(encoding="utf-8"), original_hwh
            )
            self.assertEqual(
                (export / "axi_stream_driver.py").read_text(encoding="utf-8"),
                original_driver,
            )
            self.assertTrue(validate_handoff(export, "demo").ok)

    def test_manifest_schema_and_current_top_naming_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.make_project(Path(directory))
            self.finalize(output)
            manifest = json.loads(
                (output / "export/hil_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest,
                {
                    "model_name": "demo",
                    "x_shape": [2, 2],
                    "y_shape": [2, 2],
                    "pixels_per_image": 2,
                    "pixel_semantics": "input_elements_per_inference",
                    "dtype": "float32",
                    "ip_instance_name": "demo_project_axi_stream_1",
                    "bindto": "xilinx.com:hls:demo_project_axi_stream:1.0",
                    "batch_size_register_offset": "0x10",
                    "hls4ml_commit": VALID_SHA,
                },
            )

    def test_input_and_prediction_vectors_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.make_project(Path(directory))
            self.finalize(output)
            for name in ("tb_input_features.dat", "tb_output_predictions.dat"):
                self.assertEqual(
                    (output / "export" / name).read_bytes(),
                    (output / "tb_data" / name).read_bytes(),
                )

    def test_missing_hardware_file_fails_finalization(self) -> None:
        for name in ("system.bit", "system.hwh"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                output = self.make_project(Path(directory))
                (output / "export" / name).unlink()
                with self.assertRaisesRegex(RuntimeError, f"not found:.*{name}"):
                    self.finalize(output)

    def test_empty_hardware_file_fails_finalization(self) -> None:
        for name in ("system.bit", "system.hwh"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                output = self.make_project(Path(directory))
                (output / "export" / name).write_bytes(b"")
                with self.assertRaisesRegex(RuntimeError, f"empty:.*{name}"):
                    self.finalize(output)

    def test_missing_driver_remains_detected_by_handoff_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.make_project(Path(directory))
            (output / "export/axi_stream_driver.py").unlink()
            self.finalize(output)
            validation = validate_handoff(output / "export", "demo")
            self.assertFalse(validation.ok)
            self.assertEqual(validation.missing_files, ["axi_stream_driver.py"])

    def test_missing_testbench_vector_fails_finalization(self) -> None:
        for name in (
            "tb_input_features.dat",
            "tb_output_predictions.dat",
            "rtl_cosim_results.log",
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                output = self.make_project(Path(directory))
                missing = output / "tb_data" / name
                missing.unlink()
                with self.assertRaisesRegex(FileNotFoundError, str(missing)):
                    self.finalize(output)

    def test_export_directory_must_already_exist(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.make_project(Path(directory))
            for path in (output / "export").iterdir():
                path.unlink()
            (output / "export").rmdir()
            with self.assertRaisesRegex(RuntimeError, "system.bit"):
                self.finalize(output)


if __name__ == "__main__":
    unittest.main()
