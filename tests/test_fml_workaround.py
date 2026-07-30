"""Real filesystem/hls4ml round-trip coverage for the .fml write-side workaround.

hls4ml's own serialize_model() has a bug: it looks up InputData/OutputPredictions
one dict level too shallow, so ModelGraph.save() silently omits the embedded
testbench .npy files from the .fml archive it writes. hls4ml_build.py works
around this at the write side (embed_testbench_data / verify_saved_model_graph /
save_model_graph). These tests exercise that workaround against real Keras
models, real hls4ml ModelGraph objects, and real .fml archives -- no mocks.
"""

from __future__ import annotations

import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tensorflow import keras

import hls4ml
import hls4ml_build


class FmlWorkaroundTests(unittest.TestCase):
    def _build_model_graph(
        self,
        work_dir: Path,
        *,
        input_data: Path | None = None,
        output_predictions: Path | None = None,
    ):
        """Build a tiny real Keras/hls4ml ModelGraph for .fml workaround tests."""
        keras_model = keras.Sequential(
            [
                keras.layers.Input(shape=(4,)),
                keras.layers.Dense(3, activation="relu", name="dense_hidden"),
                keras.layers.Dense(2, activation="softmax", name="dense_out"),
            ]
        )
        keras_model.compile(optimizer="adam", loss="mse")
        config = hls4ml.utils.config_from_keras_model(keras_model, granularity="model")
        hls_model = hls4ml.converters.convert_from_keras_model(
            keras_model,
            hls_config=config,
            output_dir=str(work_dir / "hls_prj"),
            backend="Vivado",
        )
        if input_data is not None:
            hls_model.config.config["InputData"] = str(input_data)
        if output_predictions is not None:
            hls_model.config.config["OutputPredictions"] = str(output_predictions)
        return keras_model, hls_model

    def _make_testbench_files(self, work_dir: Path, keras_model) -> tuple[Path, Path]:
        """Create real, on-disk input/prediction .npy files for a Keras model."""
        inputs = np.random.rand(4, 4).astype(np.float32)
        predictions = np.asarray(keras_model.predict(inputs, verbose=0))
        input_path = work_dir / "source_input.npy"
        output_path = work_dir / "source_output.npy"
        np.save(input_path, inputs)
        np.save(output_path, predictions)
        return input_path, output_path

    def test_save_model_graph_embeds_both_testbench_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fml_embed_") as directory:
            work_dir = Path(directory)
            keras_model, hls_model = self._build_model_graph(work_dir)
            input_path, output_path = self._make_testbench_files(work_dir, keras_model)
            hls4ml_build.use_validation_testbench_data(hls_model, input_path, output_path)

            fml_path = work_dir / "model_graph.fml"
            hls4ml_build.save_model_graph(hls_model, fml_path)

            with tarfile.open(fml_path, mode="r:gz") as archive:
                names = {member.name for member in archive.getmembers()}
            self.assertIn("input_data_tb.npy", names)
            self.assertIn("output_data_tb.npy", names)

    def test_saved_model_graph_reloads_with_load_saved_model(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fml_reload_") as directory:
            work_dir = Path(directory)
            keras_model, hls_model = self._build_model_graph(work_dir)
            input_path, output_path = self._make_testbench_files(work_dir, keras_model)
            hls4ml_build.use_validation_testbench_data(hls_model, input_path, output_path)

            fml_path = work_dir / "model_graph.fml"
            hls4ml_build.save_model_graph(hls_model, fml_path)

            reload_dir = work_dir / "reloaded"
            reload_dir.mkdir()
            reloaded = hls4ml.converters.load_saved_model(fml_path, output_dir=reload_dir)
            self.assertIsNotNone(reloaded)

    def test_restored_testbench_files_match_originals(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fml_match_") as directory:
            work_dir = Path(directory)
            keras_model, hls_model = self._build_model_graph(work_dir)
            input_path, output_path = self._make_testbench_files(work_dir, keras_model)
            hls4ml_build.use_validation_testbench_data(hls_model, input_path, output_path)

            fml_path = work_dir / "model_graph.fml"
            hls4ml_build.save_model_graph(hls_model, fml_path)

            reload_dir = work_dir / "reloaded"
            reload_dir.mkdir()
            reloaded = hls4ml.converters.load_saved_model(fml_path, output_dir=reload_dir)

            np.testing.assert_array_equal(
                np.load(reloaded.config.config["InputData"]), np.load(input_path)
            )
            np.testing.assert_array_equal(
                np.load(reloaded.config.config["OutputPredictions"]), np.load(output_path)
            )

    def test_embed_testbench_data_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fml_idem_") as directory:
            work_dir = Path(directory)
            keras_model, hls_model = self._build_model_graph(work_dir)
            input_path, output_path = self._make_testbench_files(work_dir, keras_model)
            hls4ml_build.use_validation_testbench_data(hls_model, input_path, output_path)

            fml_path = work_dir / "model_graph.fml"
            hls_model.save(fml_path)

            hls4ml_build.embed_testbench_data(fml_path)
            with tarfile.open(fml_path, mode="r:gz") as archive:
                names_after_first = sorted(member.name for member in archive.getmembers())

            hls4ml_build.embed_testbench_data(fml_path)
            with tarfile.open(fml_path, mode="r:gz") as archive:
                names_after_second = sorted(member.name for member in archive.getmembers())

            self.assertEqual(names_after_first, names_after_second)

    def test_missing_source_file_fails_clearly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fml_missing_") as directory:
            work_dir = Path(directory)
            _, hls_model = self._build_model_graph(
                work_dir,
                input_data=work_dir / "does_not_exist_input.npy",
                output_predictions=work_dir / "does_not_exist_output.npy",
            )

            fml_path = work_dir / "model_graph.fml"
            hls_model.save(fml_path)

            with self.assertRaises(FileNotFoundError):
                hls4ml_build.embed_testbench_data(fml_path)

    def test_raw_unpatched_archive_fails_verification(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fml_rawverify_") as directory:
            work_dir = Path(directory)
            keras_model, hls_model = self._build_model_graph(work_dir)
            input_path, output_path = self._make_testbench_files(work_dir, keras_model)
            hls4ml_build.use_validation_testbench_data(hls_model, input_path, output_path)

            fml_path = work_dir / "model_graph.fml"
            hls_model.save(fml_path)  # raw hls4ml save only, no workaround applied

            with self.assertRaises(RuntimeError):
                hls4ml_build.verify_saved_model_graph(fml_path)


if __name__ == "__main__":
    unittest.main()
