from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import build_metadata, fifo_opt_stage


CSYNTH_XML = """<profile>
  <AreaEstimates><Resources>
    <LUT>111</LUT><FF>222</FF><BRAM_18K>3</BRAM_18K><DSP>4</DSP>
  </Resources></AreaEstimates>
  <PerformanceEstimates><SummaryOfOverallLatency>
    <Best-caseLatency>10</Best-caseLatency>
    <Worst-caseLatency>12</Worst-caseLatency>
    <Interval-min>5</Interval-min><Interval-max>6</Interval-max>
  </SummaryOfOverallLatency></PerformanceEstimates>
</profile>
"""


class FakeWriter:
    def __init__(self, output: Path):
        self.output = output

    def get_vitis_hls_dir(self, model) -> str:
        return str(self.output / "vitis_workspace/demo_project")

    def get_vitis_unified_working_directory(self, model) -> str:
        return str(self.output / "vitis_workspace")


class FakeBackend:
    def __init__(self, output: Path, calls: list[tuple]):
        self.writer = FakeWriter(output)
        self.calls = calls

    def prepare_sim_config_file(
        self, model, is_csim: bool, enable_fifo_sizing: bool
    ) -> None:
        self.calls.append(("prepare", is_csim, enable_fifo_sizing))


class FakeModelGraph:
    def __init__(
        self, output: Path, calls: list[tuple], *, fifo_setting: str = "false"
    ):
        self.output = output
        self.calls = calls
        self.fifo_setting = fifo_setting
        self.optimized = False
        self.config = mock.Mock()
        self.config.config = {"OutputDir": "/old/job/project"}
        self.config.backend = FakeBackend(output, calls)

    def apply_flow(self, flow: str) -> None:
        self.calls.append(("flow", flow))
        self.optimized = True
        (self.output / "hls_kernel_config.cfg").write_text(
            "syn.top=demo_project_axi_stream\n"
            f"cosim.enable_fifo_sizing={self.fifo_setting}\n",
            encoding="utf-8",
        )
        (self.output / "fifo_depths.json").write_text(
            json.dumps({"layer_out": {"initial": 2, "optimized": 9}}),
            encoding="utf-8",
        )


class FifoOptStageTests(unittest.TestCase):
    def make_handoff(self, root: Path) -> tuple[Path, Path, Path]:
        output = root / "hls4ml_project_demo_unified"
        hls_work = output / "vitis_workspace/demo_project"
        report = (
            hls_work
            / "vitis_unified_project/hls/syn/report/demo_project_axi_stream_csynth.xml"
        )
        report.parent.mkdir(parents=True)
        report.write_text(CSYNTH_XML, encoding="utf-8")
        (report.parent / "compute_csynth.xml").write_text(
            CSYNTH_XML.replace("111", "999"), encoding="utf-8"
        )
        impl_copy = (
            hls_work
            / "vitis_unified_project/hls/impl/ip/hls_files/hls/syn/report/csynth.xml"
        )
        impl_copy.parent.mkdir(parents=True)
        impl_copy.write_text(CSYNTH_XML.replace("111", "888"), encoding="utf-8")

        tb_data = output / "tb_data"
        tb_data.mkdir(parents=True)
        rows = "".join(f"{index} {index + 1}\n" for index in range(5))
        for filename in ("tb_input_features.dat", "tb_output_predictions.dat"):
            (tb_data / filename).write_text(rows, encoding="utf-8")

        artifact_dir = root / "stage1_artifacts"
        artifact_dir.mkdir()
        graph_path = artifact_dir / "model_graph.fml"
        graph_path.write_bytes(b"serialized")
        build_metadata.write_build_metadata(
            artifact_dir / "build_metadata.json",
            model="demo",
            output_dir=output,
            workspace=output / "vitis_workspace",
            project_name="demo_project",
            csynth_report=report,
        )
        return output, report, graph_path

    def run_stage(
        self,
        root: Path,
        graph: FakeModelGraph,
        calls: list[tuple],
        *,
        command_error: Exception | None = None,
        expected_depth: int = 100_000,
    ) -> int:
        previous = Path.cwd()
        os.chdir(root)
        try:
            with mock.patch.object(
                fifo_opt_stage.hls4ml.converters,
                "load_saved_model",
                return_value=graph,
            ), mock.patch.object(
                fifo_opt_stage.hls4ml.model.optimizer, "get_optimizer"
            ) as optimizer, mock.patch.object(
                fifo_opt_stage, "require_tool"
            ), mock.patch.object(
                fifo_opt_stage,
                "run_command",
                side_effect=(
                    command_error
                    if command_error is not None
                    else lambda *args: calls.append(("command", *args))
                ),
            ), mock.patch.object(
                fifo_opt_stage,
                "save_model_graph",
                side_effect=lambda saved_graph, path: self.assertTrue(
                    saved_graph.optimized
                ),
            ) as save_graph:
                result = fifo_opt_stage.optimize_fifos_after_synth()
            optimizer.return_value.configure.assert_called_once_with(
                profiling_fifo_depth=expected_depth
            )
            save_graph.assert_called_once()
            return result
        finally:
            os.chdir(previous)

    def test_argument_parsing_accepts_no_stage_arguments(self) -> None:
        self.assertEqual(vars(fifo_opt_stage.parse_args([])), {})
        with self.assertRaises(SystemExit):
            fifo_opt_stage.parse_args(["--csim"])

    def test_profiles_writes_depths_and_explicitly_resynthesizes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, report, graph_path = self.make_handoff(root)
            calls: list[tuple] = []
            graph = FakeModelGraph(output, calls)
            self.assertEqual(self.run_stage(root, graph, calls), 0)

            self.assertEqual(
                [call for call in calls if call[0] == "flow"],
                [("flow", fifo_opt_stage.FIFO_FLOW)],
            )
            self.assertIn(("prepare", True, False), calls)
            commands = [call[1] for call in calls if call[0] == "command"]
            self.assertEqual(len(commands), 1)
            self.assertEqual(commands[0][0:4], ["v++", "-c", "--mode", "hls"])
            self.assertNotIn("vitis-run", commands[0])
            self.assertNotIn("--csim", commands[0])
            self.assertEqual(
                json.loads((output / "fifo_depth.json").read_text()),
                {"layer_out": 9},
            )
            self.assertTrue(graph_path.exists())
            result = json.loads(
                (root / "stage1_artifacts/post_fifo_csynth_report.json").read_text()
            )
            self.assertEqual(result["source_report"], report.relative_to(root).as_posix())
            self.assertEqual(result["lut"], 111)
            self.assertNotIn("top", build_metadata.load_build_metadata(
                root / "stage1_artifacts/build_metadata.json"
            ))

    def test_profiling_depth_override_only_changes_temporary_profile_depth(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _, _ = self.make_handoff(root)
            calls: list[tuple] = []
            graph = FakeModelGraph(output, calls)
            with mock.patch.dict(os.environ, {"PROFILING_FIFO_DEPTH": "2048"}):
                self.assertEqual(
                    self.run_stage(root, graph, calls, expected_depth=2048), 0
                )
            self.assertEqual(json.loads((output / "fifo_depth.json").read_text()), {"layer_out": 9})

    def test_fifo_sizing_true_fails_before_resynthesis(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _, _ = self.make_handoff(root)
            calls: list[tuple] = []
            graph = FakeModelGraph(output, calls, fifo_setting="true")
            with self.assertRaisesRegex(ValueError, "cosim.enable_fifo_sizing=false"):
                self.run_stage(root, graph, calls)
            self.assertFalse(any(call[0] == "command" for call in calls))

    def test_missing_current_report_does_not_select_other_valid_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, report, _ = self.make_handoff(root)
            report.unlink()
            calls: list[tuple] = []
            graph = FakeModelGraph(output, calls)
            with self.assertRaisesRegex(
                FileNotFoundError, "demo_project_axi_stream_csynth.xml"
            ):
                self.run_stage(root, graph, calls)

    def test_command_failure_propagates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _, _ = self.make_handoff(root)
            graph = FakeModelGraph(output, [])
            with self.assertRaisesRegex(RuntimeError, r"v\+\+ failed"):
                self.run_stage(root, graph, [], command_error=RuntimeError("v++ failed"))

    def test_missing_model_graph_fails_before_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, graph_path = self.make_handoff(root)
            graph_path.unlink()
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(fifo_opt_stage, "require_tool") as require:
                    with self.assertRaisesRegex(FileNotFoundError, "ModelGraph"):
                        fifo_opt_stage.optimize_fifos_after_synth()
                require.assert_not_called()
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
