from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ci.parse_csynth_report import parse_and_preserve
from ci.report_parsers import load_synthesis_report


FIXTURE = Path(__file__).parent / "fixtures/vitis_2023_2_top_csynth.xml"
TOP = "demo_project_axi_stream"


class CsynthReportTests(unittest.TestCase):
    def test_all_required_metrics_and_original_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "vitis_workspace"
            source = workspace / "project/vitis_unified_project/hls/syn/report"
            source.mkdir(parents=True)
            report = source / f"{TOP}_csynth.xml"
            original = FIXTURE.read_bytes()
            report.write_bytes(original)

            artifacts = root / "stage1_artifacts"
            result = parse_and_preserve(
                model="demo",
                output_dir=root / "output",
                report_path=report,
                artifact_dir=artifacts,
                job_root=root,
            )

            self.assertEqual(result["lut"], 11029)
            self.assertEqual(result["ff"], 5269)
            self.assertEqual(result["bram"], 3)
            self.assertEqual(result["dsp"], 19)
            self.assertEqual(result["latency_cycles_min"], 12)
            self.assertEqual(result["latency_cycles_max"], 18)
            self.assertEqual(result["initiation_interval_min"], 2)
            self.assertEqual(result["initiation_interval_max"], 4)
            self.assertEqual(
                result["source_report"],
                report.relative_to(root).as_posix(),
            )
            self.assertEqual(
                (artifacts / "reports" / report.name).read_bytes(),
                original,
            )
            normalized = json.loads(
                (artifacts / "csynth_report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(normalized, result)

    def test_missing_fields_are_null(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            report = workspace / f"{TOP}_csynth.xml"
            report.write_text(
                FIXTURE.read_text(encoding="utf-8").replace(
                    "<DSP>19</DSP>", ""
                ).replace("<Interval-max>4</Interval-max>", ""),
                encoding="utf-8",
            )
            artifacts = workspace / "artifacts"
            result = parse_and_preserve(
                model="demo",
                output_dir=workspace,
                report_path=report,
                artifact_dir=artifacts,
                job_root=workspace,
            )
            self.assertIsNone(result["dsp"])
            self.assertIsNone(result["initiation_interval_max"])

    def test_labeled_reports_do_not_overwrite_each_other(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            report = workspace / f"{TOP}_csynth.xml"
            artifacts = root / "artifacts"

            report.write_bytes(FIXTURE.read_bytes())
            parse_and_preserve(
                model="demo",
                output_dir=root,
                report_path=report,
                artifact_dir=artifacts,
                job_root=root,
                report_label="initial",
            )
            initial_xml = artifacts / "reports" / f"initial_{report.name}"
            initial_json = artifacts / "initial_csynth_report.json"
            initial_xml_bytes = initial_xml.read_bytes()
            initial_json_bytes = initial_json.read_bytes()

            updated = FIXTURE.read_text(encoding="utf-8").replace(
                "<LUT>11029</LUT>", "<LUT>9000</LUT>"
            )
            report.write_text(updated, encoding="utf-8")
            parse_and_preserve(
                model="demo",
                output_dir=root,
                report_path=report,
                artifact_dir=artifacts,
                job_root=root,
                report_label="post_fifo",
            )

            self.assertEqual(initial_xml.read_bytes(), initial_xml_bytes)
            self.assertEqual(initial_json.read_bytes(), initial_json_bytes)
            self.assertEqual(
                (artifacts / "reports" / f"post_fifo_{report.name}").read_text(),
                updated,
            )
            self.assertEqual(
                json.loads(
                    (artifacts / "post_fifo_csynth_report.json").read_text()
                )["lut"],
                9000,
            )

    def test_missing_explicit_report_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / f"{TOP}_csynth.xml"
            with self.assertRaisesRegex(FileNotFoundError, "report not found"):
                load_synthesis_report(report)

    def test_invalid_explicit_report_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / f"{TOP}_csynth.xml"
            report.write_text("<not-a-profile/>", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid C-synthesis"):
                load_synthesis_report(report)

    def test_explicit_top_report_is_used_with_realistic_report_tree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_dir = root / "workspace/project/vitis_unified_project/hls/syn/report"
            report_dir.mkdir(parents=True)
            top_report = report_dir / f"{TOP}_csynth.xml"
            top_report.write_bytes(FIXTURE.read_bytes())

            for name in ("compute_csynth.xml", "dense_module_csynth.xml"):
                (report_dir / name).write_bytes(FIXTURE.read_bytes())
            for relative in (
                "hls/impl/ip/hls_files/hls/syn/report/csynth.xml",
                "hls/impl/misc/hls_files/hls/syn/report/csynth.xml",
            ):
                copy = root / "workspace/project/vitis_unified_project" / relative
                copy.parent.mkdir(parents=True, exist_ok=True)
                copy.write_bytes(FIXTURE.read_bytes())

            artifacts = root / "artifacts"
            result = parse_and_preserve(
                model="demo",
                output_dir=root / "output",
                report_path=top_report,
                artifact_dir=artifacts,
                job_root=root,
            )

            self.assertEqual(
                result["source_report"], top_report.relative_to(root).as_posix()
            )
            self.assertEqual(
                (artifacts / "reports" / top_report.name).read_bytes(),
                FIXTURE.read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
