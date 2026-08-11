from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ci import build_metadata


class BuildMetadataTests(unittest.TestCase):
    def test_write_and_load_build_metadata_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "current_top_csynth.xml"
            report.write_text("<profile/>\n", encoding="utf-8")
            metadata_path = root / "build_metadata.json"

            build_metadata.write_build_metadata(
                metadata_path,
                model="demo",
                output_dir=Path("/build/output"),
                workspace=Path("/build/output/vitis_workspace"),
                project_name="demo_project",
                csynth_report=report,
            )
            loaded = build_metadata.load_build_metadata(metadata_path)

            self.assertEqual(loaded["model"], "demo")
            self.assertEqual(loaded["output_dir"], "/build/output")
            self.assertEqual(loaded["workspace"], "/build/output/vitis_workspace")
            self.assertEqual(loaded["project_name"], "demo_project")
            self.assertEqual(loaded["operations"], ["csim", "csynth"])
            self.assertEqual(loaded["csynth_report"], str(report))
            self.assertEqual(
                loaded["csynth_report_sha256"], build_metadata.sha256_file(report)
            )
            self.assertEqual(
                loaded["csynth_report_mtime_ns"], report.stat().st_mtime_ns
            )
            self.assertNotIn("top", loaded)

    def test_write_and_load_csim_metadata_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            comparison = root / "csim_comparison.json"
            comparison.write_text(
                json.dumps({"model": "demo", "passed": True}) + "\n",
                encoding="utf-8",
            )
            metadata_path = root / "csim_metadata.json"

            build_metadata.write_csim_metadata(
                metadata_path,
                model="demo",
                output_dir=Path("relative/output"),
                workspace=Path("relative/output/vitis_workspace"),
                project_name="demo_project",
                comparison=comparison,
            )
            loaded = build_metadata.load_csim_metadata(metadata_path)

            self.assertEqual(loaded["output_dir"], "relative/output")
            self.assertEqual(loaded["workspace"], "relative/output/vitis_workspace")
            self.assertEqual(loaded["operations"], ["csim"])
            self.assertIs(loaded["csim_passed"], True)
            self.assertEqual(loaded["csim_comparison"], str(comparison))
            self.assertNotIn("top", loaded)

    def test_write_csim_metadata_rejects_failed_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            comparison = root / "csim_comparison.json"
            comparison.write_text('{"passed": false}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "failed comparison"):
                build_metadata.write_csim_metadata(
                    root / "csim_metadata.json",
                    model="demo",
                    output_dir=root / "output",
                    workspace=root / "output/vitis_workspace",
                    project_name="demo_project",
                    comparison=comparison,
                )

    def test_sha256_file_matches_hashlib(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload.bin"
            payload = (b"metadata fingerprint\x00" * 100_000) + b"end"
            path.write_bytes(payload)
            self.assertEqual(
                build_metadata.sha256_file(path), hashlib.sha256(payload).hexdigest()
            )

    def test_report_fingerprint_success_and_timestamp_warning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.xml"
            report.write_text("<profile/>\n", encoding="utf-8")
            checksum = build_metadata.sha256_file(report)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                build_metadata.verify_report_fingerprint(
                    report, checksum, report.stat().st_mtime_ns, "CHECK"
                )
            self.assertIn("CHECK_CSYNTH_REPORT", output.getvalue())
            self.assertNotIn("WARNING", output.getvalue())

            with contextlib.redirect_stdout(output):
                build_metadata.verify_report_fingerprint(
                    report, checksum, report.stat().st_mtime_ns - 1, "CHECK"
                )
            self.assertIn("timestamp changed", output.getvalue())

    def test_report_fingerprint_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.xml"
            report.write_text("new report\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "report content changed"):
                build_metadata.verify_report_fingerprint(
                    report, "0" * 64, report.stat().st_mtime_ns, "PACKAGE"
                )

    def test_missing_metadata_files_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "build metadata not found"):
                build_metadata.load_build_metadata(root / "build.json")
            with self.assertRaisesRegex(FileNotFoundError, "CSIM metadata not found"):
                build_metadata.load_csim_metadata(root / "csim.json")

    def test_malformed_metadata_json_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_path = root / "build.json"
            csim_path = root / "csim.json"
            build_path.write_text("{not json", encoding="utf-8")
            csim_path.write_text("{not json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid Stage 1 build metadata"):
                build_metadata.load_build_metadata(build_path)
            with self.assertRaisesRegex(ValueError, "Invalid CSIM metadata"):
                build_metadata.load_csim_metadata(csim_path)

    def test_missing_required_fields_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_path = root / "build.json"
            csim_path = root / "csim.json"
            build_path.write_text('{"model": "demo"}\n', encoding="utf-8")
            csim_path.write_text('{"model": "demo"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required fields"):
                build_metadata.load_build_metadata(build_path)
            with self.assertRaisesRegex(ValueError, "missing required fields"):
                build_metadata.load_csim_metadata(csim_path)

    def test_csim_metadata_requires_successful_csim_only_state(self) -> None:
        metadata = {
            "model": "demo",
            "output_dir": "output",
            "workspace": "output/vitis_workspace",
            "project_name": "demo_project",
            "operations": ["csim", "csynth"],
            "csim_comparison": "comparison.json",
            "csim_comparison_sha256": "0" * 64,
            "csim_passed": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "csim.json"
            path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "successful CSIM-only job"):
                build_metadata.load_csim_metadata(path)


if __name__ == "__main__":
    unittest.main()
