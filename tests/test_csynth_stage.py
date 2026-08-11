from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ci import build_metadata, csynth_stage


CSYNTH_XML = """<profile>
  <AreaEstimates><Resources>
    <LUT>101</LUT><FF>202</FF><BRAM_18K>3</BRAM_18K><DSP>4</DSP>
  </Resources></AreaEstimates>
  <PerformanceEstimates><SummaryOfOverallLatency>
    <Best-caseLatency>11</Best-caseLatency>
    <Worst-caseLatency>12</Worst-caseLatency>
    <Interval-min>5</Interval-min><Interval-max>6</Interval-max>
  </SummaryOfOverallLatency></PerformanceEstimates>
</profile>
"""


class CsynthStageTests(unittest.TestCase):
    def make_handoff(
        self, root: Path, *, passed: bool = True, include_report: bool = True
    ) -> tuple[Path, Path]:
        model = "demo"
        project = "demo_project"
        top = "demo_project_axi_stream"
        output = root / "hls4ml_project_demo_unified"
        old_output = Path("/old/gitlab/job/hls4ml_project_demo_unified")
        hls_work = output / f"vitis_workspace/{project}"
        hls_exec = hls_work / "vitis_unified_project"
        linker = output / "vitis_workspace/system_link"
        for directory in (
            output / "firmware/weights",
            output / "tb_data",
            output / "export",
            hls_exec,
            linker,
            output / "vitis_workspace/zcu102/tcl_scripts",
            root / "stage1_artifacts",
        ):
            directory.mkdir(parents=True, exist_ok=True)

        (output / "firmware/demo.cpp").write_text("// source\n", encoding="utf-8")
        (output / "myproject_test.cpp").write_text("// test\n", encoding="utf-8")
        (output / "export/axi_stream_driver.py").write_text(
            "# driver\n", encoding="utf-8"
        )
        (linker / "link_system.sh").write_text("#!/bin/bash\n", encoding="utf-8")
        (linker / "link_system.cfg").write_text("", encoding="utf-8")

        config = "\n".join(
            (
                f"syn.file={old_output}/firmware/demo.cpp",
                f"syn.top={top}",
                f"tb.file={old_output}/myproject_test.cpp",
                f"tb.file={old_output}/firmware/weights",
                f"tb.file={old_output}/tb_data",
                "cosim.enable_fifo_sizing=false",
                "",
            )
        )
        for name in (
            "hls_kernel_config.cfg",
            "hls_kernel_config_csim.cfg",
            "hls_kernel_config_cosim.cfg",
        ):
            (output / name).write_text(config, encoding="utf-8")
        (hls_work / "vitis-comp.json").write_text(
            json.dumps({"config": str(old_output / "hls_kernel_config.cfg")}),
            encoding="utf-8",
        )

        values = np.column_stack((np.arange(15), np.arange(15) + 1))
        np.save(root / "validation_inputs.npy", values)
        np.save(root / "keras_reference_predictions.npy", values)
        rows = "".join(f"{row[0]} {row[1]}\n" for row in values)
        (output / "tb_data/tb_input_features.dat").write_text(rows, encoding="utf-8")
        (output / "tb_data/tb_output_predictions.dat").write_text(
            rows, encoding="utf-8"
        )

        comparison = root / "stage1_artifacts/csim_comparison.json"
        comparison.write_text(
            json.dumps({"model": model, "passed": passed}) + "\n",
            encoding="utf-8",
        )
        metadata = {
            "model": model,
            "output_dir": str(old_output),
            "workspace": str(old_output / "vitis_workspace"),
            "project_name": project,
            "operations": ["csim"],
            "csim_comparison": str(comparison),
            "csim_comparison_sha256": build_metadata.sha256_file(comparison),
            "csim_passed": True,
        }
        (root / "stage1_artifacts/csim_metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )

        report = hls_exec / "hls/syn/report" / f"{top}_csynth.xml"
        report.parent.mkdir(parents=True)
        if include_report:
            report.write_text(CSYNTH_XML, encoding="utf-8")
        # Realistic extra reports must never influence current-top selection.
        (report.parent / "compute_csynth.xml").write_text(
            CSYNTH_XML.replace("101", "999"), encoding="utf-8"
        )
        impl_copy = hls_exec / "hls/impl/ip/hls_files/hls/syn/report/csynth.xml"
        impl_copy.parent.mkdir(parents=True)
        impl_copy.write_text(CSYNTH_XML.replace("101", "888"), encoding="utf-8")
        return output, report

    def run_in(self, root: Path) -> int:
        previous = Path.cwd()
        os.chdir(root)
        try:
            with mock.patch.object(csynth_stage, "require_tool"), mock.patch.object(
                csynth_stage, "run_command"
            ):
                return csynth_stage.synthesize_after_csim()
        finally:
            os.chdir(previous)

    def test_argument_parsing_accepts_no_stage_arguments(self) -> None:
        self.assertEqual(vars(csynth_stage.parse_args([])), {})
        with self.assertRaises(SystemExit):
            csynth_stage.parse_args(["--model", "unexpected.h5"])

    def test_runs_vpp_and_uses_only_canonical_current_top_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, report = self.make_handoff(root)
            calls: list[tuple[list[str], Path, str]] = []
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(csynth_stage, "require_tool") as require, mock.patch.object(
                    csynth_stage, "run_command", side_effect=lambda *args: calls.append(args)
                ):
                    self.assertEqual(csynth_stage.synthesize_after_csim(), 0)
            finally:
                os.chdir(previous)

            require.assert_called_once_with("v++")
            self.assertEqual(calls[0][0][0:4], ["v++", "-c", "--mode", "hls"])
            result = json.loads(
                (root / "stage1_artifacts/initial_csynth_report.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(result["source_report"], report.relative_to(root).as_posix())
            self.assertEqual(result["lut"], 101)
            self.assertEqual(result["stage"], "csynth")
            self.assertNotIn("impl_lut", result)
            self.assertEqual(
                (root / "stage1_artifacts/reports/initial_demo_project_axi_stream_csynth.xml").read_text(
                    encoding="utf-8"
                ),
                CSYNTH_XML,
            )
            metadata = build_metadata.load_build_metadata(
                root / "stage1_artifacts/build_metadata.json"
            )
            self.assertNotIn("top", metadata)
            self.assertEqual(
                len((output / "tb_data/tb_input_features.dat").read_text().splitlines()),
                5,
            )

    def test_restores_recorded_paths_before_synthesis(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _ = self.make_handoff(root)
            self.assertEqual(self.run_in(root), 0)
            self.assertNotIn(
                "/old/gitlab/job",
                (output / "hls_kernel_config.cfg").read_text(encoding="utf-8"),
            )

    def test_command_failure_propagates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_handoff(root)
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(csynth_stage, "require_tool"), mock.patch.object(
                    csynth_stage, "run_command", side_effect=RuntimeError("v++ failed")
                ), self.assertRaisesRegex(RuntimeError, r"v\+\+ failed"):
                    csynth_stage.synthesize_after_csim()
            finally:
                os.chdir(previous)

    def test_missing_canonical_report_does_not_fall_back_to_other_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_handoff(root, include_report=False)
            with self.assertRaisesRegex(FileNotFoundError, "demo_project_axi_stream_csynth.xml"):
                self.run_in(root)

    def test_failed_comparison_stops_before_vitis(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_handoff(root, passed=False)
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(csynth_stage, "require_tool") as require, mock.patch.object(
                    csynth_stage, "run_command"
                ) as run, self.assertRaisesRegex(RuntimeError, "did not pass"):
                    csynth_stage.synthesize_after_csim()
            finally:
                os.chdir(previous)
            require.assert_not_called()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
