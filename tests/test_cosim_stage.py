from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import build_metadata, cosim_stage
from ci.model_graph import MODEL_GRAPH_FILE


class CosimStageTests(unittest.TestCase):
    def make_project(self, root: Path) -> tuple[Path, Path, Path]:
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
            hls_exec / "hls/syn/report",
            linker,
            output / "vitis_workspace/zcu102/tcl_scripts",
            output / "export",
            root / "stage1_artifacts",
        ):
            directory.mkdir(parents=True, exist_ok=True)

        (output / "firmware/demo.cpp").write_text("// source\n", encoding="utf-8")
        (output / "myproject_test.cpp").write_text("// test\n", encoding="utf-8")
        (output / "export/axi_stream_driver.py").write_text("# driver\n", encoding="utf-8")
        for name in ("tb_input_features.dat", "tb_output_predictions.dat"):
            (output / "tb_data" / name).write_text(
                "".join(f"{index} {index + 1}\n" for index in range(5)),
                encoding="utf-8",
            )

        report = hls_exec / "hls/syn/report" / f"{top}_csynth.xml"
        report.write_text("<profile/>\n", encoding="utf-8")
        (hls_exec / f"{top}.xo").write_bytes(b"packaged kernel")
        (linker / "link_system.sh").write_text("#!/bin/bash\n", encoding="utf-8")
        (linker / "link_system.cfg").write_text("", encoding="utf-8")

        config = "\n".join(
            (
                f"syn.file={old_output}/firmware/demo.cpp",
                f"syn.top={top}",
                f"tb.file={old_output}/myproject_test.cpp",
                f"tb.file={old_output}/firmware/weights",
                f"tb.file={old_output}/tb_data",
                "cosim.enable_fifo_sizing={ENABLE_FIFO_SIZING}",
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
            json.dumps({"configFiles": [str(old_output / "hls_kernel_config.cfg")]}),
            encoding="utf-8",
        )

        graph = root / MODEL_GRAPH_FILE
        graph.write_bytes(b"fifo-optimized-model-graph")
        metadata = {
            "model": model,
            "output_dir": str(old_output),
            "project_name": project,
            "csynth_report": str(
                old_output
                / f"vitis_workspace/{project}/vitis_unified_project/hls/syn/report/{report.name}"
            ),
            "csynth_report_sha256": build_metadata.sha256_file(report),
            "csynth_report_mtime_ns": report.stat().st_mtime_ns,
        }
        metadata_path = root / "stage1_artifacts/build_metadata.json"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        return output, report, graph

    def run_stage(
        self,
        root: Path,
        calls: list[tuple],
        *,
        command_error: Exception | None = None,
    ) -> int:
        previous = Path.cwd()
        os.chdir(root)
        try:
            with mock.patch.object(cosim_stage, "require_tool") as require, mock.patch.object(
                cosim_stage,
                "run_command",
                side_effect=(
                    command_error
                    if command_error is not None
                    else lambda *args: calls.append(args)
                ),
            ):
                result = cosim_stage.package_and_cosim_after_synth()
            require.assert_called_once_with("vitis-run")
            return result
        finally:
            os.chdir(previous)

    def test_argument_parsing_accepts_no_stage_arguments(self) -> None:
        self.assertEqual(vars(cosim_stage.parse_args([])), {})
        with self.assertRaises(SystemExit):
            cosim_stage.parse_args(["--csim"])

    def test_restores_packages_and_runs_only_final_rtl_cosim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, report, graph = self.make_project(root)
            graph_before = graph.read_bytes()
            calls: list[tuple] = []

            self.assertEqual(self.run_stage(root, calls), 0)

            commands = [call[0] for call in calls]
            self.assertEqual(len(commands), 2)
            self.assertEqual(commands[0][0:4], ["vitis-run", "--mode", "hls", "--package"])
            self.assertEqual(commands[1][0:4], ["vitis-run", "--mode", "hls", "--cosim"])
            flattened = [item for command in commands for item in command]
            self.assertNotIn("--csim", flattened)
            self.assertNotIn("v++", flattened)
            self.assertNotIn("--compile", flattened)
            self.assertNotIn("fifo_depth_optimization", flattened)

            active_config = (output / "hls_kernel_config.cfg").read_text(encoding="utf-8")
            self.assertIn("cosim.enable_fifo_sizing=false", active_config)
            self.assertNotIn("/old/gitlab/job", active_config)
            self.assertEqual(graph.read_bytes(), graph_before)
            self.assertTrue((output / "vitis_workspace/system_link/link_system.sh").exists())
            self.assertTrue((output / "vitis_workspace/demo_project/vitis_unified_project/demo_project_axi_stream.xo").exists())

            metadata = build_metadata.load_build_metadata(
                root / "stage1_artifacts/build_metadata.json"
            )
            self.assertEqual(Path(str(metadata["csynth_report"])), report)
            self.assertNotIn("top", metadata)

    def test_command_failure_propagates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_project(root)
            with self.assertRaisesRegex(RuntimeError, "COSIM failed"):
                self.run_stage(root, [], command_error=RuntimeError("COSIM failed"))

    def test_missing_referenced_testbench_fails_before_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _, _ = self.make_project(root)
            (output / "tb_data/tb_output_predictions.dat").unlink()
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(cosim_stage, "require_tool") as require:
                    with self.assertRaisesRegex(FileNotFoundError, "testbench data"):
                        cosim_stage.package_and_cosim_after_synth()
                require.assert_not_called()
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
