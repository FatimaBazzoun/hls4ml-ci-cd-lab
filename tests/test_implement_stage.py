from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import build_metadata, implement_stage, parse_impl_report


class ImplementStageTests(unittest.TestCase):
    def make_project(self, root: Path) -> tuple[Path, Path, Path, Path]:
        model = "demo"
        project = "demo_project"
        top = "demo_project_axi_stream"
        output = root / "hls4ml_project_demo_unified"
        old_output = Path("/old/job/hls4ml_project_demo_unified")
        hls_work = output / f"vitis_workspace/{project}"
        hls_exec = hls_work / "vitis_unified_project"
        linker = output / "vitis_workspace/system_link"
        report = hls_exec / "hls/syn/report" / f"{top}_csynth.xml"

        for directory in (
            output / "firmware/weights",
            output / "tb_data",
            output / "export",
            report.parent,
            linker,
            output / "vitis_workspace/zcu102/tcl_scripts",
        ):
            directory.mkdir(parents=True, exist_ok=True)

        (output / "firmware/demo.cpp").write_text("// source\n", encoding="utf-8")
        (output / "myproject_test.cpp").write_text("// test\n", encoding="utf-8")
        (output / "export/axi_stream_driver.py").write_text(
            "# driver\n", encoding="utf-8"
        )
        for name in (
            "tb_input_features.dat",
            "tb_output_predictions.dat",
            "rtl_cosim_results.log",
        ):
            (output / "tb_data" / name).write_text(
                "0 1\n1 2\n2 3\n3 4\n4 5\n", encoding="utf-8"
            )

        report.write_text("<profile/>\n", encoding="utf-8")
        (hls_exec / f"{top}.xo").write_bytes(b"xo")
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
        hls_work.mkdir(parents=True, exist_ok=True)
        (hls_work / "vitis-comp.json").write_text(
            json.dumps(
                {"configuration": {"configFiles": [str(old_output / "hls_kernel_config.cfg")]}}
            ),
            encoding="utf-8",
        )
        (linker / "link_system.sh").write_text("#!/bin/bash\n", encoding="utf-8")
        (linker / "link_system.cfg").write_text("", encoding="utf-8")

        metadata_dir = root / "stage1_artifacts"
        metadata_dir.mkdir()
        (metadata_dir / "build_metadata.json").write_text(
            json.dumps(
                {
                    "model": model,
                    "output_dir": str(old_output),
                    "project_name": project,
                    "csynth_report": str(
                        old_output
                        / f"vitis_workspace/{project}/vitis_unified_project/"
                        f"hls/syn/report/{report.name}"
                    ),
                    "csynth_report_sha256": build_metadata.sha256_file(report),
                    "csynth_report_mtime_ns": report.stat().st_mtime_ns,
                }
            ),
            encoding="utf-8",
        )
        return output, report, hls_exec, linker

    def test_parse_args_accepts_no_stage_specific_options(self) -> None:
        self.assertEqual(vars(implement_stage.parse_args([])), {})

    def test_direct_script_help_imports_from_results_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(Path(implement_stage.__file__).resolve()), "--help"],
                cwd=directory,
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Implement a restored", result.stdout)

    def test_implementation_restores_and_exports_hil_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _, hls_exec, linker = self.make_project(root)
            calls = []
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(
                    implement_stage, "run_command", side_effect=lambda *args: calls.append(args)
                ), mock.patch.object(
                    implement_stage, "finalize_hil_export"
                ) as export:
                    self.assertEqual(implement_stage.implement_after_cosim(), 0)
            finally:
                os.chdir(previous)

            self.assertEqual(
                calls, [(["./link_system.sh"], linker, "implementation and bitstream")]
            )
            export.assert_called_once_with(output, "demo", "demo_project_axi_stream")
            self.assertTrue((hls_exec / "demo_project_axi_stream.xo").exists())
            self.assertNotIn(
                "/old/job", (output / "hls_kernel_config_csim.cfg").read_text()
            )
            command_text = " ".join(calls[0][0])
            for forbidden in ("--csim", "--cosim", "--compile", "v++"):
                self.assertNotIn(forbidden, command_text)

    def test_implementation_accepts_post_fifo_handoff_without_cosim_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _, hls_exec, linker = self.make_project(root)
            (output / "tb_data/rtl_cosim_results.log").unlink()
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(
                    implement_stage, "run_command"
                ) as run_command, mock.patch.object(
                    implement_stage, "finalize_hil_export"
                ):
                    self.assertEqual(implement_stage.implement_after_cosim(), 0)
            finally:
                os.chdir(previous)
            run_command.assert_called_once_with(
                ["./link_system.sh"], linker, "implementation and bitstream"
            )
            self.assertTrue((hls_exec / "demo_project_axi_stream.xo").is_file())

    def test_link_failure_propagates_and_skips_hil_export(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_project(root)
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(
                    implement_stage, "run_command", side_effect=RuntimeError("link failed")
                ), mock.patch.object(
                    implement_stage, "finalize_hil_export"
                ) as export:
                    with self.assertRaisesRegex(RuntimeError, "link failed"):
                        implement_stage.implement_after_cosim()
                    export.assert_not_called()
            finally:
                os.chdir(previous)

    def test_missing_xo_fails_before_implementation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, hls_exec, _ = self.make_project(root)
            (hls_exec / "demo_project_axi_stream.xo").unlink()
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(implement_stage, "run_command") as run_command:
                    with self.assertRaisesRegex(FileNotFoundError, "kernel object"):
                        implement_stage.implement_after_cosim()
                    run_command.assert_not_called()
            finally:
                os.chdir(previous)

    def test_actual_utilization_and_timing_schema_remain_separate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "demo"
            reports = model_dir / "hls4ml_project_demo_unified/final_reports"
            reports.mkdir(parents=True)
            util = reports / "impl_1_full_util_routed.rpt"
            timing = reports / "impl_1_test_timing_summary_routed.rpt"
            util.write_text("utilization\n", encoding="utf-8")
            timing.write_text("timing\n", encoding="utf-8")
            with mock.patch.object(
                parse_impl_report, "parse_utilization", return_value={"impl_lut": "41"}
            ), mock.patch.object(
                parse_impl_report,
                "parse_timing_summary",
                return_value={"wns_ns": "0.125"},
            ):
                result = parse_impl_report.build_impl_report(model_dir)
            self.assertEqual(
                result["post_implementation_actual"],
                {"impl_lut": "41", "wns_ns": "0.125"},
            )
            self.assertTrue(result["timing_met"])
            self.assertNotIn("csynth_estimate", result)

    def test_missing_implementation_reports_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "Utilization report"):
                parse_impl_report.build_impl_report(Path(directory) / "demo")


if __name__ == "__main__":
    unittest.main()
