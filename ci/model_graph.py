"""Persist and verify hls4ml ModelGraph continuation artifacts."""

from __future__ import annotations

from pathlib import Path
import tarfile
import tempfile

import hls4ml


MODEL_GRAPH_FILE = "stage1_artifacts/model_graph.fml"


def verify_saved_model_graph(model_graph_path: Path) -> None:
    """Confirm a saved .fml embeds its testbench files and reloads normally."""
    with tarfile.open(model_graph_path, mode="r:gz") as archive:
        names = {member.name for member in archive.getmembers()}
    for member_name in ("input_data_tb.npy", "output_data_tb.npy"):
        if member_name not in names:
            raise RuntimeError(
                f"{model_graph_path} is missing expected archive member: {member_name}"
            )
    with tempfile.TemporaryDirectory(prefix="fml_verify_") as tmpdir:
        hls4ml.converters.load_saved_model(model_graph_path, output_dir=Path(tmpdir))


def save_model_graph(hls_model, model_graph_path: Path) -> None:
    """Save a ModelGraph and verify hls4ml embedded its testbench files."""
    model_graph_path = Path(model_graph_path)
    hls_model.save(model_graph_path)
    verify_saved_model_graph(model_graph_path)
