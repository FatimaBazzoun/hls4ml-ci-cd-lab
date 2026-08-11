from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import model_graph


class ModelGraphTests(unittest.TestCase):
    @staticmethod
    def write_valid_archive(path: Path) -> None:
        with tarfile.open(path, mode="w:gz") as archive:
            for name in ("input_data_tb.npy", "output_data_tb.npy"):
                payload = b"fixture"
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

    def test_model_graph_file_location_is_preserved(self) -> None:
        self.assertEqual(
            model_graph.MODEL_GRAPH_FILE, "stage1_artifacts/model_graph.fml"
        )

    def test_save_creates_and_verifies_model_graph(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_graph.fml"
            graph = mock.Mock()
            graph.save.side_effect = lambda destination: self.write_valid_archive(
                Path(destination)
            )
            with mock.patch.object(
                model_graph.hls4ml.converters, "load_saved_model", return_value=object()
            ) as load_saved:
                model_graph.save_model_graph(graph, path)
            graph.save.assert_called_once_with(path)
            self.assertTrue(path.exists())
            load_saved.assert_called_once()
            self.assertEqual(load_saved.call_args.args[0], path)

    def test_verify_restores_saved_model_graph(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_graph.fml"
            self.write_valid_archive(path)
            with mock.patch.object(
                model_graph.hls4ml.converters, "load_saved_model", return_value=object()
            ) as load_saved:
                model_graph.verify_saved_model_graph(path)
            self.assertEqual(load_saved.call_args.args[0], path)
            self.assertIn("fml_verify_", str(load_saved.call_args.kwargs["output_dir"]))

    def test_missing_model_graph_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                model_graph.verify_saved_model_graph(
                    Path(directory) / "missing_model_graph.fml"
                )

    def test_corrupt_model_graph_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.fml"
            path.write_text("not a tar archive", encoding="utf-8")
            with self.assertRaises(tarfile.ReadError):
                model_graph.verify_saved_model_graph(path)

    def test_missing_embedded_testbench_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.fml"
            with tarfile.open(path, mode="w:gz") as archive:
                payload = b"fixture"
                info = tarfile.TarInfo("input_data_tb.npy")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            with self.assertRaisesRegex(RuntimeError, "output_data_tb.npy"):
                model_graph.verify_saved_model_graph(path)


if __name__ == "__main__":
    unittest.main()
