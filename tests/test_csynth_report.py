from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ci.parse_csynth_report import locate_report, parse_and_preserve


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
                workspace=workspace,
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
                workspace=workspace,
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
                workspace=workspace,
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
                workspace=workspace,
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

    def test_no_report_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No valid"):
                locate_report(Path(directory))

    def test_report_selection_does_not_validate_top_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            report = workspace / "synthesis.xml"
            report.write_text(
                FIXTURE.read_text(encoding="utf-8").replace(
                    "    <TopModelName>demo_project_axi_stream</TopModelName>\n", ""
                ),
                encoding="utf-8",
            )
            selected, _ = locate_report(workspace)
            self.assertEqual(selected, report)

    def test_ambiguous_reports_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            for subdir in ("one", "two"):
                target = workspace / subdir
                target.mkdir()
                (target / f"{TOP}_csynth.xml").write_bytes(FIXTURE.read_bytes())
            with self.assertRaisesRegex(ValueError, "Several valid"):
                locate_report(workspace)


if __name__ == "__main__":
    unittest.main()
