from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ci import testbench_data


class TestbenchDataTests(unittest.TestCase):
    @staticmethod
    def write_testbench(
        output_dir: Path, inputs: np.ndarray, predictions: np.ndarray
    ) -> None:
        tb_data = output_dir / "tb_data"
        tb_data.mkdir(parents=True, exist_ok=True)
        for filename, values in (
            ("tb_input_features.dat", inputs),
            ("tb_output_predictions.dat", predictions),
        ):
            flattened = np.asarray(values).reshape(values.shape[0], -1)
            rows = [" ".join(str(value) for value in row) + "\n" for row in flattened]
            (tb_data / filename).write_text("".join(rows), encoding="utf-8")

    def test_fifo_profile_sample_count_is_five(self) -> None:
        self.assertEqual(testbench_data.FIFO_PROFILE_SAMPLES, 5)

    def test_stage1_datasets_preserve_full_data_and_first_five_profile(self) -> None:
        class Model:
            def predict(self, inputs, verbose=0):
                self.verbose = verbose
                return inputs[:, :2] * 2

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = np.arange(28, dtype=np.float32).reshape(7, 4)
            input_path = root / "inputs.npy"
            reference_path = root / "reference.npy"
            fifo_input_path = root / "fifo_inputs.npy"
            fifo_reference_path = root / "fifo_reference.npy"
            np.save(input_path, inputs)

            full_inputs, full_predictions, fifo_inputs, fifo_predictions = (
                testbench_data.prepare_stage1_datasets(
                    Model(),
                    input_path,
                    reference_path,
                    fifo_input_path,
                    fifo_reference_path,
                )
            )

            np.testing.assert_array_equal(full_inputs, inputs)
            np.testing.assert_array_equal(full_predictions, inputs[:, :2] * 2)
            np.testing.assert_array_equal(fifo_inputs, full_inputs[:5])
            np.testing.assert_array_equal(fifo_predictions, full_predictions[:5])
            np.testing.assert_array_equal(np.load(reference_path), full_predictions)
            np.testing.assert_array_equal(np.load(fifo_input_path), fifo_inputs)
            np.testing.assert_array_equal(np.load(fifo_reference_path), fifo_predictions)

    def test_stage1_datasets_reject_invalid_sample_axes_and_counts(self) -> None:
        class ScalarPredictionModel:
            def predict(self, inputs, verbose=0):
                return np.array(1.0)

        class WrongCountModel:
            def predict(self, inputs, verbose=0):
                return inputs[:-1]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / name for name in ("reference.npy", "fifo_x.npy", "fifo_y.npy")]
            input_path = root / "inputs.npy"
            np.save(input_path, np.arange(24).reshape(6, 4))
            with self.assertRaisesRegex(ValueError, "must have a sample axis"):
                testbench_data.prepare_stage1_datasets(
                    ScalarPredictionModel(), input_path, *paths
                )
            with self.assertRaisesRegex(ValueError, "sample counts do not match"):
                testbench_data.prepare_stage1_datasets(
                    WrongCountModel(), input_path, *paths
                )

    def test_stage1_datasets_require_five_samples(self) -> None:
        class Model:
            def predict(self, inputs, verbose=0):
                return inputs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "inputs.npy"
            np.save(input_path, np.arange(8).reshape(4, 2))
            with self.assertRaisesRegex(ValueError, "at least 5 validation samples"):
                testbench_data.prepare_stage1_datasets(
                    Model(),
                    input_path,
                    root / "reference.npy",
                    root / "fifo_x.npy",
                    root / "fifo_y.npy",
                )

    def test_validation_data_paths_are_applied_to_model_config(self) -> None:
        model = SimpleNamespace(config=SimpleNamespace(config={}))
        testbench_data.use_validation_testbench_data(
            model, Path("validation.npy"), Path("reference.npy")
        )
        self.assertEqual(model.config.config["InputData"], "validation.npy")
        self.assertEqual(model.config.config["OutputPredictions"], "reference.npy")

    def test_numeric_testbench_loading_is_two_dimensional(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.dat"
            path.write_text("1 2 3\n", encoding="utf-8")
            loaded = testbench_data.load_testbench_data(path)
            self.assertEqual(loaded.shape, (1, 3))
            np.testing.assert_array_equal(loaded, [[1, 2, 3]])

    def test_missing_and_malformed_testbench_files_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.dat"
            with self.assertRaisesRegex(FileNotFoundError, "not found"):
                testbench_data.load_testbench_data(path)
            path.write_text("not numeric\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "is not numeric"):
                testbench_data.load_testbench_data(path)

    def test_row_column_and_boundary_fidelity_are_validated(self) -> None:
        inputs = np.arange(8, dtype=np.float32).reshape(4, 2)
        predictions = np.arange(12, dtype=np.float32).reshape(4, 3)
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            self.write_testbench(output_dir, inputs, predictions)
            testbench_data.validate_testbench_data(
                output_dir,
                4,
                expected_inputs=inputs,
                expected_predictions=predictions,
                workload="Stage 1 csim",
            )

            self.write_testbench(output_dir, inputs[:3], predictions[:3])
            with self.assertRaisesRegex(ValueError, "has 3 rows; expected 4"):
                testbench_data.validate_testbench_data(
                    output_dir, 4, workload="Stage 1 csim"
                )

            self.write_testbench(output_dir, inputs[:, :1], predictions)
            with self.assertRaisesRegex(ValueError, "has 1 columns; expected 2"):
                testbench_data.validate_testbench_data(
                    output_dir,
                    4,
                    expected_inputs=inputs,
                    expected_predictions=predictions,
                    workload="Stage 1 csim",
                )

            changed = predictions.copy()
            changed[-1, 0] += 1
            self.write_testbench(output_dir, inputs, changed)
            with self.assertRaisesRegex(ValueError, "intended first and last samples"):
                testbench_data.validate_testbench_data(
                    output_dir,
                    4,
                    expected_inputs=inputs,
                    expected_predictions=predictions,
                    workload="Stage 1 csim",
                )

    def test_writer_normalization_matches_hls4ml_text_round_trip(self) -> None:
        values = np.array([[0.12345679, 0.2], [0.9876543, 0.3]], dtype=np.float32)
        expected = np.array(
            [[float(str(value)) for value in row] for row in values],
            dtype=np.float64,
        )
        np.testing.assert_array_equal(
            testbench_data.writer_normalized_testbench_data(values), expected
        )

    def test_downstream_replacement_preserves_first_five_formatted_rows(self) -> None:
        inputs = np.arange(14, dtype=np.float32).reshape(7, 2)
        predictions = np.arange(21, dtype=np.float32).reshape(7, 3)
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            self.write_testbench(output_dir, inputs, predictions)
            input_path = output_dir / "tb_data/tb_input_features.dat"
            prediction_path = output_dir / "tb_data/tb_output_predictions.dat"
            input_rows = input_path.read_text(encoding="utf-8").splitlines(keepends=True)
            prediction_rows = prediction_path.read_text(encoding="utf-8").splitlines(
                keepends=True
            )

            testbench_data.replace_with_downstream_testbench(
                output_dir, inputs, predictions
            )

            self.assertEqual(
                input_path.read_text(encoding="utf-8"), "".join(input_rows[:5])
            )
            self.assertEqual(
                prediction_path.read_text(encoding="utf-8"),
                "".join(prediction_rows[:5]),
            )


if __name__ == "__main__":
    unittest.main()
