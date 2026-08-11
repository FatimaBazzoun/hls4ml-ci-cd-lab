"""Prepare and validate hls4ml testbench datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np


FIFO_PROFILE_SAMPLES = 5


def prepare_stage1_datasets(
    model,
    input_path: Path,
    reference_path: Path,
    fifo_input_path: Path,
    fifo_reference_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare full validation data and the five-sample FIFO profiling subset."""
    validation_inputs = np.load(input_path)
    validation_predictions = np.asarray(model.predict(validation_inputs, verbose=0))
    if validation_inputs.ndim == 0 or validation_predictions.ndim == 0:
        raise ValueError("Stage 1 validation inputs and predictions must have a sample axis.")
    if validation_inputs.shape[0] != validation_predictions.shape[0]:
        raise ValueError(
            "Stage 1 validation input and prediction sample counts do not match: "
            f"{validation_inputs.shape[0]} != {validation_predictions.shape[0]}."
        )
    if validation_inputs.shape[0] < FIFO_PROFILE_SAMPLES:
        raise ValueError(
            f"Stage 1 requires at least {FIFO_PROFILE_SAMPLES} validation samples "
            "for FIFO profiling."
        )

    fifo_profile_inputs = validation_inputs[:FIFO_PROFILE_SAMPLES]
    fifo_profile_predictions = validation_predictions[:FIFO_PROFILE_SAMPLES]
    np.save(reference_path, validation_predictions)
    np.save(fifo_input_path, fifo_profile_inputs)
    np.save(fifo_reference_path, fifo_profile_predictions)
    return (
        validation_inputs,
        validation_predictions,
        fifo_profile_inputs,
        fifo_profile_predictions,
    )


def use_validation_testbench_data(
    hls_model, input_path: Path, reference_path: Path
) -> None:
    """Point subsequent project writes at the complete Stage 1 validation data."""
    hls_model.config.config["InputData"] = str(input_path)
    hls_model.config.config["OutputPredictions"] = str(reference_path)


def load_testbench_data(path: Path) -> np.ndarray:
    """Load an hls4ml testbench file as a two-dimensional numeric array."""
    if not path.exists():
        raise FileNotFoundError(f"Generated testbench data not found: {path}")
    try:
        return np.loadtxt(path, ndmin=2)
    except ValueError as exc:
        raise ValueError(f"Generated testbench data is not numeric: {path}") from exc


def writer_normalized_testbench_data(expected: np.ndarray) -> np.ndarray:
    """Reproduce hls4ml's ``str(value)`` testbench text round trip."""
    flattened = np.asarray(expected).reshape(expected.shape[0], -1)
    return np.fromiter(
        (float(str(value)) for value in flattened.flat),
        dtype=np.float64,
        count=flattened.size,
    ).reshape(flattened.shape)


def validate_testbench_data(
    output_dir: Path,
    expected_rows: int,
    *,
    expected_inputs: np.ndarray | None = None,
    expected_predictions: np.ndarray | None = None,
    workload: str,
) -> None:
    """Fail fast unless generated input and prediction data match a workload."""
    expected_arrays = (
        (
            output_dir / "tb_data/tb_input_features.dat",
            expected_inputs,
        ),
        (
            output_dir / "tb_data/tb_output_predictions.dat",
            expected_predictions,
        ),
    )
    loaded: list[np.ndarray] = []
    for path, expected in expected_arrays:
        if not path.exists():
            raise FileNotFoundError(f"Generated {workload} testbench data not found: {path}")
        data = load_testbench_data(path)
        loaded.append(data)
        row_count = data.shape[0]
        if row_count != expected_rows:
            raise ValueError(
                f"Generated {workload} testbench data {path} has {row_count} rows; "
                f"expected {expected_rows}."
            )
        if expected is not None:
            flattened = np.asarray(expected).reshape(expected.shape[0], -1)
            if data.shape[1] != flattened.shape[1]:
                raise ValueError(
                    f"Generated {workload} testbench data {path} has "
                    f"{data.shape[1]} columns; expected {flattened.shape[1]}."
                )
            normalized = writer_normalized_testbench_data(expected)
            if not np.allclose(data[[0, -1]], normalized[[0, -1]], rtol=0, atol=0):
                raise ValueError(
                    f"Generated {workload} testbench data {path} does not match "
                    "the intended first and last samples."
                )
    if loaded[0].shape[0] != loaded[1].shape[0]:
        raise ValueError(
            f"Generated {workload} input and prediction sample counts do not match: "
            f"{loaded[0].shape[0]} != {loaded[1].shape[0]}."
        )
    print(
        f"{workload.upper().replace(' ', '_')}_TESTBENCH "
        f"input_rows={loaded[0].shape[0]} input_columns={loaded[0].shape[1]} "
        f"prediction_rows={loaded[1].shape[0]} "
        f"prediction_columns={loaded[1].shape[1]}"
    )


def replace_with_downstream_testbench(
    output_dir: Path,
    validation_inputs: np.ndarray,
    validation_predictions: np.ndarray,
) -> None:
    """Keep the first five hls4ml-formatted rows for downstream RTL cosim."""
    validate_testbench_data(
        output_dir,
        validation_inputs.shape[0],
        expected_inputs=validation_inputs,
        expected_predictions=validation_predictions,
        workload="Stage 1 csim",
    )
    for filename in ("tb_input_features.dat", "tb_output_predictions.dat"):
        path = output_dir / "tb_data" / filename
        rows = [
            line
            for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
            if line.strip()
        ]
        path.write_text("".join(rows[:FIFO_PROFILE_SAMPLES]), encoding="utf-8")
    validate_testbench_data(
        output_dir,
        FIFO_PROFILE_SAMPLES,
        expected_inputs=validation_inputs[:FIFO_PROFILE_SAMPLES],
        expected_predictions=validation_predictions[:FIFO_PROFILE_SAMPLES],
        workload="downstream RTL cosim",
    )
