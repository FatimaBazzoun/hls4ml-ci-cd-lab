from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import hls4ml_build
from ci import (
    build_metadata,
    cosim_stage,
    csynth_stage,
    fifo_opt_stage,
    hil_export,
    implement_stage,
    vitis_tools,
)


class VitisContinuationTests(unittest.TestCase):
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
            hls_exec,
            linker,
            output / "vitis_workspace/zcu102/tcl_scripts",
            output / "export",
            root / "stage1_artifacts/reports",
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
                "".join(f"{index} {index + 1}\n" for index in range(5)),
                encoding="utf-8",
            )
        report = hls_exec / "hls/syn/report" / f"{top}_csynth.xml"
        report.parent.mkdir(parents=True)
        report.write_text("<profile/>\n", encoding="utf-8")
        # Packaged by cosim_<model>'s "vitis-run --package" step; link_system.sh
        # references it by a relative path (see ci/implement_stage.py) and
        # doesn't regenerate it.
        (hls_exec / f"{top}.xo").write_bytes(b"xo")
        config = "\n".join(
            [
                f"syn.file={old_output}/firmware/demo.cpp",
                f"syn.top={top}",
                f"tb.file={old_output}/myproject_test.cpp",
                f"tb.file={old_output}/firmware/weights",
                f"tb.file={old_output}/tb_data",
                "cosim.enable_fifo_sizing={ENABLE_FIFO_SIZING}",
                "",
            ]
        )
        for name in (
            "hls_kernel_config.cfg",
            "hls_kernel_config_csim.cfg",
            "hls_kernel_config_cosim.cfg",
        ):
            (output / name).write_text(config, encoding="utf-8")
        (hls_work / "vitis-comp.json").write_text(
            json.dumps(
                {
                    "configuration": {
                        "configFiles": [str(old_output / "hls_kernel_config.cfg")]
                    }
                }
            ),
            encoding="utf-8",
        )
        (linker / "link_system.sh").write_text("#!/bin/bash\n", encoding="utf-8")
        (linker / "link_system.cfg").write_text("", encoding="utf-8")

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
        return output, report, metadata_path

    def make_csim_handoff(self, root: Path, *, passed: bool = True) -> tuple[Path, Path]:
        output, report, _ = self.make_project(root)
        sample_count = 15
        for name in ("tb_input_features.dat", "tb_output_predictions.dat"):
            (output / "tb_data" / name).write_text(
                "".join(f"{index} {index + 1}\n" for index in range(sample_count)),
                encoding="utf-8",
            )
        indices = np.arange(sample_count, dtype=np.float64)
        values = np.column_stack((indices, indices + 1))
        np.save(root / "validation_inputs.npy", values)
        np.save(root / "keras_reference_predictions.npy", values)
        comparison = root / "stage1_artifacts/csim_comparison.json"
        comparison.write_text(
            json.dumps({"model": "demo", "passed": passed}) + "\n",
            encoding="utf-8",
        )
        metadata = {
            "model": "demo",
            "output_dir": "/old/gitlab/job/hls4ml_project_demo_unified",
            "workspace": "/old/gitlab/job/hls4ml_project_demo_unified/vitis_workspace",
            "project_name": "demo_project",
            "operations": ["csim"],
            "csim_comparison": "/old/gitlab/job/stage1_artifacts/csim_comparison.json",
            "csim_comparison_sha256": build_metadata.sha256_file(comparison),
            "csim_passed": True,
        }
        (root / "stage1_artifacts/csim_metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        return output, report

    def test_csynth_restores_project_and_runs_only_vpp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, report = self.make_csim_handoff(root)
            calls = []
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(csynth_stage, "require_tool"), mock.patch.object(
                    csynth_stage, "run_command", side_effect=lambda *args: calls.append(args)
                ), mock.patch.object(
                    csynth_stage,
                    "parse_and_preserve",
                    return_value={"source_report": str(report)},
                ) as preserve, mock.patch.object(
                    hls4ml_build, "load_qmodel"
                ) as load_model:
                    self.assertEqual(csynth_stage.synthesize_after_csim(), 0)
                    load_model.assert_not_called()
                    self.assertEqual(
                        preserve.call_args.kwargs["report_label"], "initial"
                    )
                    self.assertEqual(preserve.call_args.kwargs["report_path"], report)
            finally:
                os.chdir(previous)

            self.assertEqual([call[0][0] for call in calls], ["v++"])
            self.assertEqual(calls[0][0][1:4], ["-c", "--mode", "hls"])
            self.assertNotIn(
                "/old/gitlab/job",
                (output / "hls_kernel_config.cfg").read_text(encoding="utf-8"),
            )
            metadata = json.loads(
                (root / "stage1_artifacts/build_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(metadata["operations"], ["csim", "csynth"])
            self.assertNotIn("top", metadata)
            self.assertTrue((root / "stage1_artifacts/csim_comparison.json").exists())
            self.assertEqual(
                np.loadtxt(output / "tb_data/tb_input_features.dat", ndmin=2).shape[0],
                5,
            )

    def test_failed_csim_comparison_blocks_csynth_before_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_csim_handoff(root, passed=False)
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(
                    csynth_stage, "require_tool"
                ) as require_tool, mock.patch.object(
                    csynth_stage, "run_command"
                ) as run_command:
                    with self.assertRaisesRegex(RuntimeError, "did not pass"):
                        csynth_stage.synthesize_after_csim()
                    require_tool.assert_not_called()
                    run_command.assert_not_called()
            finally:
                os.chdir(previous)

    def test_continuation_order_and_relocation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _, _ = self.make_project(root)
            calls: list[tuple[list[str], Path, str]] = []

            def record(command, cwd, task):
                calls.append((command, cwd, task))
                if command == ["./link_system.sh"]:
                    (output / "export/system.bit").write_bytes(b"bitstream")
                    (output / "export/system.hwh").write_text(
                        "hwh fixture\n", encoding="utf-8"
                    )

            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(cosim_stage, "require_tool"), mock.patch.object(
                    cosim_stage, "run_command", side_effect=record
                ), mock.patch.object(
                    implement_stage, "run_command", side_effect=record
                ):
                    self.assertEqual(cosim_stage.package_and_cosim_after_synth(), 0)
                    self.assertEqual(implement_stage.implement_after_cosim(), 0)
            finally:
                os.chdir(previous)

            self.assertEqual(
                [call[0][3] if call[0][0] == "vitis-run" else call[0][0] for call in calls],
                ["--package", "--cosim", "./link_system.sh"],
            )
            self.assertNotIn(
                "/old/gitlab/job",
                (output / "hls_kernel_config_csim.cfg").read_text(encoding="utf-8"),
            )
            self.assertIn(
                str(output),
                (output / "hls_kernel_config_csim.cfg").read_text(encoding="utf-8"),
            )
            self.assertNotIn(
                "/old/gitlab/job",
                (output / "vitis_workspace/demo_project/vitis-comp.json").read_text(
                    encoding="utf-8"
                ),
            )

            # export/ must come out self-contained: the three tb_data test
            # vectors carried forward plus a manifest asserting the driver's
            # naming/shape/interrupt contract (see finalize_hil_export()).
            for name in (
                "tb_input_features.dat",
                "tb_output_predictions.dat",
                "rtl_cosim_results.log",
            ):
                self.assertEqual(
                    (output / "export" / name).read_text(encoding="utf-8"),
                    (output / "tb_data" / name).read_text(encoding="utf-8"),
                )
            manifest = json.loads(
                (output / "export/hil_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest,
                {
                    "model_name": "demo",
                    "x_shape": [5, 2],
                    "y_shape": [5, 2],
                    "pixels_per_image": 2,
                    "pixel_semantics": "input_elements_per_inference",
                    "dtype": "float32",
                    "ip_instance_name": "demo_project_axi_stream_1",
                    "bindto": "xilinx.com:hls:demo_project_axi_stream:1.0",
                    "batch_size_register_offset": "0x10",
                    "hls4ml_commit": hil_export.pinned_hls4ml_commit(),
                },
            )

    def test_full_stage1_testbench_cannot_reach_rtl_cosim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _, _ = self.make_project(root)
            for name in ("tb_input_features.dat", "tb_output_predictions.dat"):
                (output / "tb_data" / name).write_text(
                    "".join(f"{index} {index + 1}\n" for index in range(1000)),
                    encoding="utf-8",
                )
            calls = []
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(cosim_stage, "require_tool"), mock.patch.object(
                    cosim_stage, "run_command", side_effect=lambda *args: calls.append(args)
                ):
                    with self.assertRaisesRegex(ValueError, "has 1000 rows; expected 5"):
                        cosim_stage.package_and_cosim_after_synth()
            finally:
                os.chdir(previous)

            self.assertEqual(calls, [])

    def test_fifo_optimization_loads_model_graph_once_and_reruns_csynth(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, report, _ = self.make_project(root)
            model_graph = root / "stage1_artifacts/model_graph.fml"
            model_graph.write_bytes(b"serialized")
            calls = []

            class FakeWriter:
                def get_vitis_hls_dir(self, model):
                    return str(output / "vitis_workspace/demo_project")

                def get_vitis_unified_working_directory(self, model):
                    return str(output / "vitis_workspace")

            class FakeBackend:
                writer = FakeWriter()

                def prepare_sim_config_file(self, model, is_csim, enable_fifo_sizing):
                    calls.append(("prepare", is_csim, enable_fifo_sizing))

            class FakeModelGraph:
                def __init__(self):
                    self.config = mock.Mock()
                    self.config.config = {"OutputDir": "/old/job/project"}
                    self.config.backend = FakeBackend()

                def apply_flow(self, flow):
                    calls.append(("flow", flow))
                    (output / "hls_kernel_config.cfg").write_text(
                        "syn.top=demo_project_axi_stream\n"
                        "cosim.enable_fifo_sizing=false\n",
                        encoding="utf-8",
                    )
                    (output / "fifo_depths.json").write_text(
                        json.dumps(
                            {"layer_out": {"initial": 2, "optimized": 9}}
                        ),
                        encoding="utf-8",
                    )

            graph = FakeModelGraph()
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(
                    fifo_opt_stage.hls4ml.converters,
                    "load_saved_model",
                    return_value=graph,
                ) as load_saved, mock.patch.object(
                    fifo_opt_stage.hls4ml.model.optimizer, "get_optimizer"
                ) as get_optimizer, mock.patch.object(
                    fifo_opt_stage, "require_tool"
                ), mock.patch.object(
                    fifo_opt_stage,
                    "run_command",
                    side_effect=lambda *args: calls.append(("command", *args)),
                ), mock.patch.object(
                    fifo_opt_stage,
                    "parse_and_preserve",
                    return_value={"source_report": str(report)},
                ) as preserve, mock.patch.object(
                    hls4ml_build, "load_qmodel"
                ) as load_keras, mock.patch.object(
                    hls4ml_build.hls4ml.converters, "convert_from_keras_model"
                ) as convert, mock.patch.object(
                    fifo_opt_stage, "save_model_graph"
                ) as save_model_graph:
                    self.assertEqual(fifo_opt_stage.optimize_fifos_after_synth(), 0)
                    load_saved.assert_called_once_with(model_graph, output_dir=root)
                    load_keras.assert_not_called()
                    convert.assert_not_called()
                    save_model_graph.assert_called_once_with(graph, model_graph)
                    self.assertEqual(
                        preserve.call_args.kwargs["report_label"], "post_fifo"
                    )
                    self.assertEqual(preserve.call_args.kwargs["report_path"], report)
            finally:
                os.chdir(previous)

            get_optimizer.return_value.configure.assert_called_once_with(
                profiling_fifo_depth=100_000
            )
            self.assertEqual(
                [call for call in calls if call[0] == "flow"],
                [("flow", "vitisunified:fifo_depth_optimization")],
            )
            command = next(call for call in calls if call[0] == "command")
            self.assertEqual(command[1][0:4], ["v++", "-c", "--mode", "hls"])
            self.assertIn(("prepare", True, False), calls)
            self.assertEqual(
                json.loads((output / "fifo_depth.json").read_text()),
                {"layer_out": 9},
            )
            self.assertTrue((output / "fifo_depths.json").exists())

    def test_fifo_sizing_must_be_explicitly_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "hls_kernel_config.cfg"
            for invalid in (
                "cosim.enable_fifo_sizing=true\n",
                "cosim.enable_fifo_sizing={ENABLE_FIFO_SIZING}\n",
                "syn.top=demo\n",
            ):
                config.write_text(invalid, encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "cosim.enable_fifo_sizing=false"
                ):
                    vitis_tools.verify_fifo_sizing_disabled(config)

            config.write_text(
                "syn.top=demo\ncosim.enable_fifo_sizing=false\n",
                encoding="utf-8",
            )
            vitis_tools.verify_fifo_sizing_disabled(config)

    def test_missing_workspace_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, _ = self.make_project(root)
            missing = root / "hls4ml_project_demo_unified/vitis_workspace/demo_project/vitis_unified_project"
            shutil.rmtree(missing)
            previous = Path.cwd()
            os.chdir(root)
            try:
                with self.assertRaisesRegex(FileNotFoundError, "incomplete"):
                    cosim_stage.package_and_cosim_after_synth()
            finally:
                os.chdir(previous)

    def test_invalid_metadata_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "stage1_artifacts/build_metadata.json"
            metadata.parent.mkdir()
            metadata.write_text("{}", encoding="utf-8")
            previous = Path.cwd()
            os.chdir(root)
            try:
                with self.assertRaisesRegex(ValueError, "missing required fields"):
                    cosim_stage.package_and_cosim_after_synth()
            finally:
                os.chdir(previous)

    def test_continue_mode_does_not_load_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_project(root)
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch.object(
                    hls4ml_build, "load_qmodel"
                ) as load_model, mock.patch.object(cosim_stage, "require_tool"), mock.patch.object(
                    cosim_stage, "run_command"
                ):
                    self.assertEqual(cosim_stage.main([]), 0)
                    load_model.assert_not_called()
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
