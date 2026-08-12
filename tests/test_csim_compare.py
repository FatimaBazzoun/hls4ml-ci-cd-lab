from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import hls4ml_build
from ci import testbench_data, vitis_tools
from ci.csim_compare import compare_files, compare_outputs, parse_tolerance


class CsimComparisonTests(unittest.TestCase):
    @staticmethod
    def write_testbench_data(
        output_dir: Path, inputs: np.ndarray, predictions: np.ndarray
    ) -> None:
        tb_data = output_dir / "tb_data"
        tb_data.mkdir(parents=True, exist_ok=True)
        for filename, values in (
            ("tb_input_features.dat", inputs),
            ("tb_output_predictions.dat", predictions),
        ):
            flattened = np.asarray(values).reshape(values.shape[0], -1)
            rows = [
                " ".join(str(value) for value in row) + "\n" for row in flattened
            ]
            (tb_data / filename).write_text("".join(rows), encoding="utf-8")

    def test_float32_writer_round_trip_uses_writer_normalized_values(self) -> None:
        inputs = np.array([[0.1, 1.25], [2.5, 3.75]], dtype=np.float32)
        predictions = np.array(
            [[0.12345679, 0.2], [0.9876543, 0.3]], dtype=np.float32
        )
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            self.write_testbench_data(output_dir, inputs, predictions)
            parsed = np.loadtxt(
                output_dir / "tb_data/tb_output_predictions.dat", ndmin=2
            )

            self.assertFalse(
                np.allclose(parsed, predictions, rtol=0, atol=0),
                "the regression values must demonstrate the old exact comparison failure",
            )
            testbench_data.validate_testbench_data(
                output_dir,
                2,
                expected_inputs=inputs,
                expected_predictions=predictions,
                workload="Stage 1 csim",
            )
            np.testing.assert_array_equal(
                parsed,
                testbench_data.writer_normalized_testbench_data(predictions),
            )

    def test_writer_normalization_still_rejects_changed_value(self) -> None:
        inputs = np.array([[0.1], [0.2]], dtype=np.float32)
        predictions = np.array([[0.3], [0.4]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            changed = predictions.copy()
            changed[-1, 0] = np.float32(0.5)
            self.write_testbench_data(output_dir, inputs, changed)

            with self.assertRaisesRegex(ValueError, "intended first and last samples"):
                testbench_data.validate_testbench_data(
                    output_dir,
                    2,
                    expected_inputs=inputs,
                    expected_predictions=predictions,
                    workload="Stage 1 csim",
                )

    def test_stale_profile_prediction_at_full_validation_end_fails(self) -> None:
        inputs = np.arange(2000, dtype=np.float32).reshape(1000, 2)
        predictions = np.arange(10000, dtype=np.float32).reshape(1000, 10) / 10
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            stale = predictions.copy()
            stale[-1] = predictions[4]
            self.write_testbench_data(output_dir, inputs, stale)

            with self.assertRaisesRegex(ValueError, "intended first and last samples"):
                testbench_data.validate_testbench_data(
                    output_dir,
                    1000,
                    expected_inputs=inputs,
                    expected_predictions=predictions,
                    workload="Stage 1 csim",
                )

    def test_reordered_first_or_last_rows_fail(self) -> None:
        inputs = np.arange(8, dtype=np.float32).reshape(4, 2)
        predictions = np.arange(12, dtype=np.float32).reshape(4, 3)
        for reorder in (np.array([1, 0, 2, 3]), np.array([0, 1, 3, 2])):
            with (
                self.subTest(reorder=reorder),
                tempfile.TemporaryDirectory() as directory,
            ):
                output_dir = Path(directory)
                self.write_testbench_data(
                    output_dir, inputs[reorder], predictions[reorder]
                )
                with self.assertRaisesRegex(
                    ValueError, "intended first and last samples"
                ):
                    testbench_data.validate_testbench_data(
                        output_dir,
                        4,
                        expected_inputs=inputs,
                        expected_predictions=predictions,
                        workload="Stage 1 csim",
                    )

    def test_wrong_testbench_row_and_column_counts_fail(self) -> None:
        inputs = np.arange(8).reshape(4, 2)
        predictions = np.arange(12).reshape(4, 3)
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            self.write_testbench_data(output_dir, inputs[:3], predictions[:3])
            with self.assertRaisesRegex(ValueError, "has 3 rows; expected 4"):
                testbench_data.validate_testbench_data(
                    output_dir, 4, expected_inputs=inputs, workload="Stage 1 csim"
                )

            self.write_testbench_data(output_dir, inputs[:, :1], predictions)
            with self.assertRaisesRegex(ValueError, "has 1 columns; expected 2"):
                testbench_data.validate_testbench_data(
                    output_dir,
                    4,
                    expected_inputs=inputs,
                    expected_predictions=predictions,
                    workload="Stage 1 csim",
                )

    def test_integer_and_exact_float_testbench_values_pass(self) -> None:
        inputs = np.arange(8, dtype=np.int32).reshape(4, 2)
        predictions = np.arange(12, dtype=np.float32).reshape(4, 3) / 4
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            self.write_testbench_data(output_dir, inputs, predictions)
            testbench_data.validate_testbench_data(
                output_dir,
                4,
                expected_inputs=inputs,
                expected_predictions=predictions,
                workload="Stage 1 csim",
            )

    def test_writer_restores_full_validation_content_before_csim(self) -> None:
        class FaithfulWriterModel:
            def __init__(self, output_dir: Path, input_data: Path, predictions: Path):
                self.output_dir = output_dir
                self.config = SimpleNamespace(
                    config={
                        "InputData": str(input_data),
                        "OutputPredictions": str(predictions),
                    }
                )

            def write(self) -> None:
                tb_data = self.output_dir / "tb_data"
                tb_data.mkdir(parents=True, exist_ok=True)
                for key, filename in (
                    ("InputData", "tb_input_features.dat"),
                    ("OutputPredictions", "tb_output_predictions.dat"),
                ):
                    values = np.load(self.config.config[key])
                    values = values.reshape(values.shape[0], -1)
                    np.savetxt(tb_data / filename, values, fmt="%.18g")

            def compile(self) -> None:
                self.write()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "hls4ml_project"
            full_input_path = root / "validation_inputs.npy"
            full_prediction_path = root / "validation_predictions.npy"
            fifo_input_path = root / "fifo_profile_inputs.npy"
            fifo_prediction_path = root / "fifo_profile_predictions.npy"

            validation_inputs = np.arange(1000 * 4, dtype=np.float32).reshape(
                1000, 2, 2
            )
            validation_predictions = (
                np.arange(1000 * 10, dtype=np.float32).reshape(1000, 10) / 16.0
            )
            np.save(full_input_path, validation_inputs)
            np.save(full_prediction_path, validation_predictions)
            np.save(fifo_input_path, validation_inputs[:5])
            np.save(fifo_prediction_path, validation_predictions[:5])

            hls_model = FaithfulWriterModel(
                output_dir, fifo_input_path, fifo_prediction_path
            )
            testbench_data.use_validation_testbench_data(
                hls_model, full_input_path, full_prediction_path
            )
            hls_model.compile()
            testbench_data.validate_testbench_data(
                output_dir,
                1000,
                expected_inputs=validation_inputs,
                expected_predictions=validation_predictions,
                workload="Stage 1 csim",
            )

            generated_inputs = np.loadtxt(
                output_dir / "tb_data/tb_input_features.dat", ndmin=2
            )
            generated_predictions = np.loadtxt(
                output_dir / "tb_data/tb_output_predictions.dat", ndmin=2
            )
            expected_inputs = validation_inputs.reshape(1000, 4)
            expected_predictions = validation_predictions.reshape(1000, 10)

            self.assertEqual(generated_inputs.shape, (1000, 4))
            self.assertEqual(generated_predictions.shape, (1000, 10))
            np.testing.assert_allclose(generated_inputs[0], expected_inputs[0])
            np.testing.assert_allclose(generated_inputs[-1], expected_inputs[-1])
            np.testing.assert_allclose(
                generated_predictions[0], expected_predictions[0]
            )
            np.testing.assert_allclose(
                generated_predictions[-1], expected_predictions[-1]
            )
            self.assertFalse(
                np.array_equal(generated_inputs[-1], expected_inputs[4])
            )
            self.assertFalse(
                np.array_equal(generated_predictions[-1], expected_predictions[4])
            )

    def test_main_passes_fifo_files_to_conversion_then_restores_validation(self) -> None:
        class FakeKerasModel:
            name = "model"
            layers = []

            def predict(self, inputs, verbose=0):
                return np.arange(inputs.shape[0] * 10, dtype=np.float32).reshape(
                    inputs.shape[0], 10
                )

        class FakeWriter:
            def __init__(self, output_dir: Path):
                self.output_dir = output_dir

            def get_vitis_hls_dir(self, model):
                return str(self.output_dir / "vitis_workspace/model_project")

            def get_vitis_unified_working_directory(self, model):
                return str(self.output_dir / "vitis_workspace")

        class FakeHlsModel:
            def __init__(self, output_dir: Path, input_data: str, predictions: str):
                self.output_dir = output_dir
                self.writer = FakeWriter(output_dir)
                self.config = SimpleNamespace(
                    config={
                        "InputData": input_data,
                        "OutputPredictions": predictions,
                    },
                    backend=SimpleNamespace(
                        writer=self.writer,
                        prepare_sim_config_file=lambda *args: None,
                    ),
                )

            def compile(self) -> None:
                tb_data = self.output_dir / "tb_data"
                tb_data.mkdir(parents=True, exist_ok=True)
                for key, filename in (
                    ("InputData", "tb_input_features.dat"),
                    ("OutputPredictions", "tb_output_predictions.dat"),
                ):
                    values = np.load(self.config.config[key])
                    values = values.reshape(values.shape[0], -1)
                    np.savetxt(tb_data / filename, values)
                workspace = self.output_dir / "vitis_workspace/model_project"
                workspace.mkdir(parents=True, exist_ok=True)
                for config_name in (
                    "hls_kernel_config.cfg",
                    "hls_kernel_config_csim.cfg",
                    "hls_kernel_config_cosim.cfg",
                ):
                    (self.output_dir / config_name).write_text(
                        "syn.top=model_project_axi_stream\n", encoding="utf-8"
                    )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "results/model"
            run_dir.mkdir(parents=True)
            input_path = root / "models/X_test_model.npy"
            input_path.parent.mkdir()
            np.save(input_path, np.arange(1000 * 4).reshape(1000, 4))
            (run_dir / "model.h5").write_bytes(b"model")
            report = run_dir / "source_csynth.xml"
            report.write_text("<profile/>\n", encoding="utf-8")
            conversion_kwargs = {}
            converted_model = None

            def fake_compare(*args, **kwargs):
                output_path = args[3]
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text('{"passed": true}\n', encoding="utf-8")
                return {"passed": True}

            def fake_convert(*args, **kwargs):
                nonlocal converted_model
                conversion_kwargs.update(kwargs)
                converted_model = FakeHlsModel(
                    Path(kwargs["output_dir"]),
                    kwargs["input_data_tb"],
                    kwargs["output_data_tb"],
                )
                return converted_model

            previous = Path.cwd()
            try:
                import os

                os.chdir(run_dir)
                argv = [
                    "hls4ml_build.py",
                    "--model",
                    "model.h5",
                    "--inputs",
                    str(input_path),
                    "--csim",
                    "--csim-atol",
                    "0.125",
                    "--csim-rtol",
                    "0.0",
                ]
                with mock.patch.dict(
                    "os.environ", {"CLOCK_PERIOD_NS": "3.5", "TARGET_BOARD": "zcu102"}
                ), mock.patch("sys.argv", argv), mock.patch.object(
                    hls4ml_build, "load_qmodel", return_value=FakeKerasModel()
                ), mock.patch.object(
                    hls4ml_build, "config_from_keras_model", return_value={"Model": {}, "LayerName": {}}
                ), mock.patch.object(
                    hls4ml_build, "configure_common"
                ), mock.patch.object(
                    hls4ml_build.hls4ml.model.optimizer, "get_optimizer"
                ), mock.patch.object(
                    hls4ml_build.hls4ml.converters,
                    "convert_from_keras_model",
                    side_effect=fake_convert,
                ), mock.patch.object(
                    hls4ml_build, "require_tool"
                ), mock.patch.object(
                    hls4ml_build, "run_command"
                ), mock.patch.object(
                    hls4ml_build, "compare_files", side_effect=fake_compare
                ), mock.patch.object(
                    hls4ml_build, "save_model_graph"
                ) as save_model_graph:
                    self.assertEqual(hls4ml_build.main(), 0)
                    save_model_graph.assert_called_once_with(
                        converted_model, Path("stage1_artifacts/model_graph.fml")
                    )
            finally:
                os.chdir(previous)

            self.assertEqual(
                Path(conversion_kwargs["input_data_tb"]).name,
                "fifo_profile_inputs.npy",
            )
            self.assertEqual(conversion_kwargs["clock_period"], "3.5ns")
            self.assertEqual(conversion_kwargs["board"], "zcu102")
            self.assertEqual(
                Path(conversion_kwargs["output_data_tb"]).name,
                "fifo_profile_predictions.npy",
            )
            self.assertEqual(np.load(conversion_kwargs["input_data_tb"]).shape[0], 5)
            self.assertEqual(
                np.load(conversion_kwargs["output_data_tb"]).shape[0], 5
            )
            self.assertEqual(
                Path(converted_model.config.config["InputData"]).name,
                "fifo_profile_inputs.npy",
            )
            self.assertEqual(
                Path(converted_model.config.config["OutputPredictions"]).name,
                "fifo_profile_predictions.npy",
            )
            downstream_inputs = np.loadtxt(
                converted_model.output_dir / "tb_data/tb_input_features.dat", ndmin=2
            )
            downstream_predictions = np.loadtxt(
                converted_model.output_dir / "tb_data/tb_output_predictions.dat",
                ndmin=2,
            )
            self.assertEqual(downstream_inputs.shape, (1000, 4))
            self.assertEqual(downstream_predictions.shape, (1000, 10))
            np.testing.assert_array_equal(
                downstream_inputs, np.load(input_path)
            )
            np.testing.assert_array_equal(
                downstream_predictions,
                np.load(run_dir / "keras_reference_predictions.npy"),
            )

    def test_fifo_profile_uses_first_five_of_full_validation_data(self) -> None:
        class FakeModel:
            def predict(self, inputs, verbose=0):
                self.inputs = inputs.copy()
                return np.arange(inputs.shape[0] * 10, dtype=np.float32).reshape(
                    inputs.shape[0], 10
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "validation_inputs.npy"
            reference_path = root / "validation_predictions.npy"
            fifo_input_path = root / "fifo_profile_inputs.npy"
            fifo_reference_path = root / "fifo_profile_predictions.npy"
            inputs = np.arange(1000 * 4, dtype=np.float32).reshape(1000, 4)
            np.save(input_path, inputs)
            model = FakeModel()

            (
                validation_inputs,
                validation_predictions,
                fifo_profile_inputs,
                fifo_profile_predictions,
            ) = testbench_data.prepare_stage1_datasets(
                model,
                input_path,
                reference_path,
                fifo_input_path,
                fifo_reference_path,
            )

            self.assertEqual(validation_inputs.shape, (1000, 4))
            self.assertEqual(validation_predictions.shape, (1000, 10))
            self.assertEqual(fifo_profile_inputs.shape, (5, 4))
            self.assertEqual(fifo_profile_predictions.shape, (5, 10))
            np.testing.assert_array_equal(fifo_profile_inputs, validation_inputs[:5])
            np.testing.assert_array_equal(
                fifo_profile_predictions, validation_predictions[:5]
            )
            np.testing.assert_array_equal(np.load(fifo_input_path), validation_inputs[:5])
            np.testing.assert_array_equal(
                np.load(fifo_reference_path), validation_predictions[:5]
            )
            np.testing.assert_array_equal(np.load(reference_path), validation_predictions)

    def test_full_validation_data_replaces_fifo_profile_before_compile(self) -> None:
        source = Path(hls4ml_build.__file__).read_text(encoding="utf-8")
        convert_position = source.index("hls4ml.converters.convert_from_keras_model(")
        fifo_input_position = source.index("input_data_tb=str(fifo_input_path)")
        restore_position = source.index("use_validation_testbench_data(", convert_position)
        compile_position = source.index("hls_model.compile()", restore_position)
        validate_position = source.index("validate_testbench_data(", compile_position)
        csim_position = source.index('print("STAGE1_CSIM_START")', validate_position)
        self.assertLess(convert_position, fifo_input_position)
        self.assertLess(fifo_input_position, restore_position)
        self.assertLess(restore_position, compile_position)
        self.assertLess(compile_position, validate_position)
        self.assertLess(validate_position, csim_position)

        config = SimpleNamespace(config={"InputData": "fifo", "OutputPredictions": "fifo"})
        hls_model = SimpleNamespace(config=config)
        testbench_data.use_validation_testbench_data(
            hls_model, Path("validation.npy"), Path("reference.npy")
        )
        self.assertEqual(config.config["InputData"], "validation.npy")
        self.assertEqual(config.config["OutputPredictions"], "reference.npy")

    def test_explicit_csim_testbench_requires_all_1000_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            tb_data = output_dir / "tb_data"
            tb_data.mkdir()
            full_rows = "\n".join("1 2" for _ in range(1000)) + "\n"
            (tb_data / "tb_input_features.dat").write_text(
                full_rows, encoding="utf-8"
            )
            (tb_data / "tb_output_predictions.dat").write_text(
                full_rows, encoding="utf-8"
            )
            testbench_data.validate_testbench_data(
                output_dir, 1000, workload="Stage 1 csim"
            )

            (tb_data / "tb_input_features.dat").write_text(
                "\n".join("1 2" for _ in range(5)) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "has 5 rows; expected 1000"):
                testbench_data.validate_testbench_data(
                    output_dir, 1000, workload="Stage 1 csim"
                )

    def test_downstream_replacement_preserves_hls4ml_rows_and_first_five(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            tb_data = output_dir / "tb_data"
            tb_data.mkdir()
            inputs = np.arange(1000 * 4, dtype=np.float32).reshape(1000, 2, 2)
            predictions = np.arange(1000 * 10, dtype=np.float32).reshape(1000, 10)
            input_rows = [" ".join(map(str, row)) + " \n" for row in inputs.reshape(1000, -1)]
            prediction_rows = [" ".join(map(str, row)) + " \n" for row in predictions]
            (tb_data / "tb_input_features.dat").write_text(
                "".join(input_rows), encoding="utf-8"
            )
            (tb_data / "tb_output_predictions.dat").write_text(
                "".join(prediction_rows), encoding="utf-8"
            )

            testbench_data.replace_with_downstream_testbench(
                output_dir, inputs, predictions
            )

            self.assertEqual(
                (tb_data / "tb_input_features.dat").read_text(encoding="utf-8"),
                "".join(input_rows[:5]),
            )
            self.assertEqual(
                (tb_data / "tb_output_predictions.dat").read_text(encoding="utf-8"),
                "".join(prediction_rows[:5]),
            )

    def test_downstream_replacement_is_only_after_restored_csynth(self) -> None:
        csynth_source = (
            Path(__file__).resolve().parents[1] / "ci/csynth_stage.py"
        ).read_text(encoding="utf-8")
        replacement = csynth_source.index("replace_with_downstream_testbench(")
        for marker in (
            'print("STAGE1_CSYNTH_COMPLETE")',
            "parse_and_preserve(",
            "write_build_metadata(",
        ):
            self.assertLess(csynth_source.index(marker), replacement)
        source = Path(hls4ml_build.__file__).read_text(encoding="utf-8")
        csim_source = source[source.index("def main()") :]
        self.assertNotIn("replace_with_downstream_testbench(", csim_source)

    def test_full_numerical_comparison_still_covers_1000_by_10(self) -> None:
        reference = np.arange(10000, dtype=np.float64).reshape(1000, 10)
        result = compare_outputs(
            "fashion_dense_8_bit",
            reference,
            reference.copy(),
            atol=0.125,
            rtol=0.0,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["samples"], 1000)
        self.assertEqual(result["outputs_compared"], 10000)

    def test_fifo_flow_is_separate_from_csim_conversion(self) -> None:
        source = Path(hls4ml_build.__file__).read_text(encoding="utf-8")
        fifo_source = (
            Path(__file__).resolve().parents[1] / "ci/fifo_opt_stage.py"
        ).read_text(encoding="utf-8")
        self.assertIn('FIFO_FLOW = "vitisunified:fifo_depth_optimization"', fifo_source)
        self.assertIn("profiling_fifo_depth=profiling_fifo_depth()", fifo_source)
        conversion = source[source.index("def main()") :]
        self.assertNotIn('config["Flows"]', conversion)
        fifo_function = fifo_source[
            fifo_source.index("def optimize_fifos_after_synth()") :
            fifo_source.index("def main(")
        ]
        self.assertEqual(fifo_function.count("hls_model.apply_flow(FIFO_FLOW)"), 1)
        self.assertNotIn('"{ENABLE_FIFO_SIZING}", "true"', fifo_source)
        self.assertIn(
            '"vitis-run",\n                "--mode",\n                "hls",\n                "--csim"',
            source,
        )
        self.assertIn(
            '"v++",\n            "-c",\n            "--mode",\n            "hls"',
            fifo_source,
        )

    def test_fifo_depth_artifact_uses_native_optimized_values_without_increment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "fifo_depths.json"
            artifact = root / "fifo_depth.json"
            native.write_text(
                json.dumps(
                    {
                        "layer1_out": {"initial": 2, "optimized": 7},
                        "layer2_out": {"initial": 16, "optimized": 16},
                    }
                ),
                encoding="utf-8",
            )
            result = vitis_tools.write_fifo_depth_artifact(native, artifact)
            self.assertEqual(result, {"layer1_out": 7, "layer2_out": 16})
            self.assertEqual(json.loads(artifact.read_text()), result)
            self.assertTrue(native.exists())

    def test_generated_softmax_tables_and_inferred_accumulators(self) -> None:
        import hls4ml
        from qkeras.utils import load_qmodel

        repository = Path(__file__).resolve().parents[1]
        model = load_qmodel(repository / "models/fashion_dense_8_bit.h5")
        config = hls4ml.utils.config_from_keras_model(model, granularity="name")
        hls4ml_build.configure_common(config, model)

        with tempfile.TemporaryDirectory(dir="/tmp") as output_dir:
            hls_model = hls4ml.converters.convert_from_keras_model(
                model,
                hls_config=config,
                output_dir=output_dir,
                project_name="precision_test",
                backend="Vitis",
                part="xczu9eg-ffvb1156-2-e",
                clock_period="5ns",
                io_type="io_stream",
            )
            hls_model.write()
            firmware = Path(output_dir) / "firmware"
            defines = (firmware / "defines.h").read_text(encoding="utf-8")
            parameters = (firmware / "parameters.h").read_text(encoding="utf-8")

        self.assertIn("static const unsigned exp_table_size = 16384;", parameters)
        self.assertIn("static const unsigned inv_table_size = 16384;", parameters)
        self.assertIn("typedef ap_fixed<16,6> model_default_t;", defines)
        self.assertNotIn("conv1_bn_accum_t", defines)
        self.assertNotIn("pool1_accum_t", defines)
        self.assertIn(
            "nnet::array<ap_fixed<8,4,AP_RND,AP_SAT,0>, 10*1> result_t;",
            defines,
        )

    def test_common_precision_preserves_final_dense_and_softmax_accumulators(self) -> None:
        config = {
            "Model": {},
            "LayerName": {
                "conv1_bn": {"Precision": {"accum": "conv-auto"}},
                "output_dense": {"Precision": {"accum": "dense-auto"}},
                "output_dense_linear": {"Precision": {"accum": "linear-auto"}},
                "softmax": {
                    "Precision": {"accum": "softmax-auto", "result": "result-auto"}
                },
            },
        }
        model = SimpleNamespace(
            name="fashion_dense_8_bit",
            layers=[
                SimpleNamespace(name="conv1_bn"),
                SimpleNamespace(name="output_dense"),
                SimpleNamespace(name="softmax"),
            ],
        )

        hls4ml_build.configure_common(config, model)

        self.assertEqual(config["LayerName"]["conv1_bn"]["Precision"]["accum"], "fixed<8,4>")
        self.assertEqual(config["LayerName"]["output_dense"]["Precision"]["accum"], "dense-auto")
        self.assertEqual(
            config["LayerName"]["output_dense_linear"]["Precision"]["accum"],
            "linear-auto",
        )
        self.assertEqual(config["LayerName"]["softmax"]["Precision"]["accum"], "softmax-auto")
        self.assertEqual(
            config["LayerName"]["softmax"]["Precision"]["result"],
            "fixed<8,4,RND,SAT>",
        )

    def test_common_precision_preserves_convolution_and_pooling_accumulators(self) -> None:
        class QConv2DBatchnorm:
            def __init__(self, name: str) -> None:
                self.name = name

        class MaxPooling2D:
            def __init__(self, name: str) -> None:
                self.name = name

        config = {
            "Model": {
                "IOType": "io_stream",
                "InputType": "float",
                "OutputType": "float",
            },
            "LayerName": {
                "conv1_bn": {
                    "Precision": {"accum": "conv-auto", "result": "conv-result"}
                },
                "conv1_bn_linear": {"Precision": {"accum": "linear-auto"}},
                "pool1": {
                    "Precision": {"accum": "pool-auto", "result": "pool-result"}
                },
                "ordinary_dense": {
                    "Precision": {
                        "accum": "ordinary-auto",
                        "result": "ordinary-result",
                    }
                },
                "output_dense": {
                    "Precision": {"accum": "output-auto", "result": "output-result"}
                },
                "softmax": {
                    "Precision": {
                        "accum": "softmax-auto",
                        "result": "softmax-result",
                    }
                },
            },
        }
        model = SimpleNamespace(
            name="fashion_dense_8_bit",
            layers=[
                QConv2DBatchnorm("conv1_bn"),
                MaxPooling2D("pool1"),
                SimpleNamespace(name="ordinary_dense"),
                SimpleNamespace(name="output_dense"),
                SimpleNamespace(name="softmax"),
            ],
        )

        hls4ml_build.configure_common(config, model)

        precision = {
            name: value["Precision"] for name, value in config["LayerName"].items()
        }
        self.assertEqual(precision["conv1_bn"]["accum"], "conv-auto")
        self.assertEqual(precision["conv1_bn_linear"]["accum"], "linear-auto")
        self.assertEqual(precision["pool1"]["accum"], "pool-auto")
        self.assertEqual(precision["output_dense"]["accum"], "output-auto")
        self.assertEqual(precision["softmax"]["accum"], "softmax-auto")
        self.assertEqual(config["LayerName"]["softmax"]["TableSize"], 16384)
        with mock.patch.dict("os.environ", {"SOFTMAX_TABLE_SIZE": "8192"}):
            hls4ml_build.configure_common(config, model)
        self.assertEqual(config["LayerName"]["softmax"]["TableSize"], 8192)
        self.assertEqual(precision["softmax"]["result"], "fixed<8,4,RND,SAT>")
        self.assertEqual(precision["ordinary_dense"]["accum"], "fixed<8,4>")
        self.assertEqual(precision["conv1_bn"]["result"], "conv-result")
        self.assertEqual(precision["pool1"]["result"], "pool-result")
        self.assertEqual(precision["ordinary_dense"]["result"], "ordinary-result")
        self.assertEqual(
            config["Model"],
            {
                "IOType": "io_stream",
                "InputType": "float",
                "OutputType": "float",
                "ReuseFactor": 1,
                "Strategy": "Latency",
            },
        )

    def test_reuse_factor_override_is_applied_by_stage1_configuration(self) -> None:
        model = SimpleNamespace(
            name="demo_8_bit",
            layers=[SimpleNamespace(name="output")],
        )
        config = {
            "Model": {},
            "LayerName": {"output": {"Precision": {"result": "auto", "accum": "auto"}}},
        }
        with mock.patch.dict("os.environ", {"REUSE_FACTOR": "7"}):
            hls4ml_build.configure_common(config, model)
        self.assertEqual(config["Model"]["ReuseFactor"], 7)

    def test_common_precision_discovers_all_convolution_and_pooling_names(self) -> None:
        class QConv2DBatchnorm:
            def __init__(self, name: str) -> None:
                self.name = name

        class MaxPooling2D:
            def __init__(self, name: str) -> None:
                self.name = name

        preserved = {
            "conv1_bn",
            "conv1_bn_linear",
            "pool1",
            "conv2_bn",
            "conv2_bn_linear",
            "pool2",
            "output_dense",
            "output_dense_linear",
            "softmax",
        }
        config = {
            "Model": {},
            "LayerName": {
                name: {"Precision": {"accum": f"{name}-auto"}}
                for name in preserved | {"ordinary"}
            },
        }
        model = SimpleNamespace(
            name="fashion_cnn_8_bit_b",
            layers=[
                QConv2DBatchnorm("conv1_bn"),
                MaxPooling2D("pool1"),
                QConv2DBatchnorm("conv2_bn"),
                MaxPooling2D("pool2"),
                SimpleNamespace(name="ordinary"),
                SimpleNamespace(name="output_dense"),
                SimpleNamespace(name="softmax"),
            ],
        )

        hls4ml_build.configure_common(config, model)

        for name in preserved:
            self.assertEqual(config["LayerName"][name]["Precision"]["accum"], f"{name}-auto")
        self.assertEqual(config["LayerName"]["ordinary"]["Precision"]["accum"], "fixed<20,8>")

    def test_common_precision_handles_only_generated_output_layer_names_present(self) -> None:
        config = {
            "Model": {},
            "LayerName": {
                "hidden_dense": {"Precision": {"accum": "hidden-auto"}},
                "output_dense_linear": {"Precision": {"result": "linear-auto"}},
                "softmax": {"Precision": {"result": "softmax-auto"}},
            },
        }
        model = SimpleNamespace(
            name="fashion_dense_8_bit",
            layers=[
                SimpleNamespace(name="hidden_dense"),
                SimpleNamespace(name="output_dense_linear"),
                SimpleNamespace(name="softmax"),
            ],
        )

        hls4ml_build.configure_common(config, model)

        self.assertEqual(
            config["LayerName"]["hidden_dense"]["Precision"]["accum"],
            "fixed<8,4>",
        )
        self.assertNotIn(
            "accum", config["LayerName"]["output_dense_linear"]["Precision"]
        )
        self.assertNotIn("accum", config["LayerName"]["softmax"]["Precision"])

    def test_equal_outputs_pass(self) -> None:
        values = np.array([[1.0, 2.0]])
        result = compare_outputs("model", values, values, atol=0.0, rtol=0.0)
        self.assertTrue(result["passed"])

    def test_outputs_within_tolerance_pass(self) -> None:
        reference = np.array([[1.0]])
        actual = np.array([[1.01]])
        result = compare_outputs("model", reference, actual, atol=0.02, rtol=0.0)
        self.assertTrue(result["passed"])

    def test_outputs_outside_tolerance_fail(self) -> None:
        reference = np.array([[1.0]])
        actual = np.array([[1.1]])
        result = compare_outputs("model", reference, actual, atol=0.01, rtol=0.0)
        self.assertFalse(result["passed"])

    def test_missing_tolerance_is_actionable(self) -> None:
        with self.assertRaisesRegex(ValueError, "CSIM_ATOL is required"):
            parse_tolerance(None, "CSIM_ATOL")

    def test_missing_cli_tolerances_are_actionable(self) -> None:
        for atol, rtol, missing in (
            (None, "0", "--csim-atol"),
            ("0", None, "--csim-rtol"),
        ):
            with self.subTest(missing=missing), self.assertRaisesRegex(
                ValueError, f"{missing} is required"
            ):
                hls4ml_build.stage1_tolerances(
                    SimpleNamespace(csim_atol=atol, csim_rtol=rtol)
                )

    def test_missing_cli_tolerance_stops_before_csim(self) -> None:
        argv = [
            "hls4ml_build.py",
            "--model",
            "model.h5",
            "--inputs",
            "inputs.npy",
            "--csim",
            "--csim-rtol",
            "0",
        ]
        with mock.patch("sys.argv", argv), mock.patch.object(
            hls4ml_build, "load_qmodel"
        ) as load_model, mock.patch.object(
            hls4ml_build, "run_command"
        ) as run_command:
            self.assertEqual(hls4ml_build.main(), 1)
            load_model.assert_not_called()
            run_command.assert_not_called()

    def test_zero_and_positive_cli_tolerances_are_accepted(self) -> None:
        self.assertEqual(
            hls4ml_build.stage1_tolerances(
                SimpleNamespace(csim_atol="0", csim_rtol="0")
            ),
            (0.0, 0.0),
        )
        self.assertEqual(
            hls4ml_build.stage1_tolerances(
                SimpleNamespace(csim_atol="1e-3", csim_rtol="2.5e-2")
            ),
            (1e-3, 2.5e-2),
        )

    def test_invalid_tolerances_fail(self) -> None:
        for value in ("-1", "nan", "inf", "not-a-number"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_tolerance(value, "CSIM_RTOL")

    def test_comparison_json_records_supplied_tolerances(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.npy"
            actual = root / "csim_results.log"
            report = root / "csim_comparison.json"
            np.save(reference, np.array([[1.0, 2.0]]))
            actual.write_text("1.0 2.0\n", encoding="utf-8")
            compare_files(
                "model",
                reference,
                actual,
                report,
                atol=1e-3,
                rtol=2e-3,
            )
            result = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(result["atol"], 1e-3)
            self.assertEqual(result["rtol"], 2e-3)

    def test_non_finite_outputs_fail(self) -> None:
        for value in (np.nan, np.inf):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "NaN or infinity"
            ):
                compare_outputs(
                    "model",
                    np.array([[1.0]]),
                    np.array([[value]]),
                    atol=0.0,
                    rtol=0.0,
                )

    def test_shape_mismatch_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            compare_outputs(
                "model",
                np.zeros((1, 2)),
                np.zeros((2, 1)),
                atol=0.0,
                rtol=0.0,
            )


if __name__ == "__main__":
    unittest.main()
