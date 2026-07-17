#!/usr/bin/env python3
"""Compare Vitis C-simulation output with Keras/QKeras reference output."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def parse_tolerance(value: str | None, name: str) -> float:
    """Parse a required non-negative finite comparison tolerance."""
    if value is None or not value.strip():
        raise ValueError(
            f"{name} is required and must be provided as a non-negative "
            "numerical tolerance."
        )
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid number, got {value!r}.") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}.")
    return parsed


def load_csim_output(path: Path) -> np.ndarray:
    """Load whitespace-separated C-simulation output rows."""
    try:
        values = np.loadtxt(path, dtype=np.float64, ndmin=2)
    except OSError as exc:
        raise ValueError(f"C-simulation output not found: {path}") from exc
    except ValueError as exc:
        raise ValueError(f"Failed to parse C-simulation output {path}: {exc}") from exc
    return np.asarray(values, dtype=np.float64)


def compare_outputs(
    model: str,
    reference: np.ndarray,
    actual: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> dict[str, object]:
    """Compare arrays and return a JSON-compatible result."""
    reference = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)

    if reference.shape != actual.shape:
        raise ValueError(
            f"C-simulation output shape {actual.shape} does not match "
            f"Keras reference shape {reference.shape}."
        )
    if not np.all(np.isfinite(reference)):
        raise ValueError("Keras reference contains NaN or infinity.")
    if not np.all(np.isfinite(actual)):
        raise ValueError("C-simulation output contains NaN or infinity.")

    absolute_error = np.abs(actual - reference)
    denominator = np.abs(reference)
    relative_error = np.zeros_like(absolute_error)
    np.divide(
        absolute_error,
        denominator,
        out=relative_error,
        where=denominator != 0,
    )
    relative_error[(denominator == 0) & (absolute_error != 0)] = np.inf

    passed = bool(np.allclose(actual, reference, atol=atol, rtol=rtol))
    maximum_relative_error = float(np.max(relative_error)) if relative_error.size else 0.0
    return {
        "model": model,
        "samples": int(reference.shape[0]) if reference.ndim else 1,
        "outputs_compared": int(reference.size),
        "passed": passed,
        "atol": atol,
        "rtol": rtol,
        "maximum_absolute_error": float(np.max(absolute_error)) if absolute_error.size else 0.0,
        "maximum_relative_error": (
            maximum_relative_error if math.isfinite(maximum_relative_error) else None
        ),
    }


def compare_files(
    model: str,
    reference_path: Path,
    actual_path: Path,
    output_path: Path,
    *,
    atol: float,
    rtol: float,
) -> dict[str, object]:
    """Compare saved reference and C-simulation output and write JSON."""
    reference = np.load(reference_path)
    reference = np.asarray(reference).reshape(reference.shape[0], -1)
    actual = load_csim_output(actual_path)
    result = compare_outputs(model, reference, actual, atol=atol, rtol=rtol)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        raise ValueError(
            "C-simulation output exceeds the configured tolerance: "
            f"max absolute error={result['maximum_absolute_error']}, "
            f"max relative error={result['maximum_relative_error']}, "
            f"atol={atol}, rtol={rtol}."
        )
    return result
