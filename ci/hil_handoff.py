#!/usr/bin/env python3
"""Validate a Stage 3 ``export/`` handoff before it is trusted for HIL.

Runs CI-side (the GitLab runner, not the board), so it deliberately avoids
importing numpy/hls4ml: it only needs to prove the files a per-model HIL run
depends on actually exist, agree with each other, and agree with
``hil_manifest.json`` - the same self-contained ``export/`` directory
``finalize_hil_export()`` called by ``ci/implement_stage.py`` assembles at implementation
time (system.bit, system.hwh, axi_stream_driver.py, tb_input_features.dat,
tb_output_predictions.dat, hil_manifest.json).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_FILES = (
    "system.bit",
    "system.hwh",
    "axi_stream_driver.py",
    "hil_manifest.json",
    "tb_input_features.dat",
    "tb_output_predictions.dat",
)

REQUIRED_MANIFEST_FIELDS = (
    "model_name",
    "x_shape",
    "y_shape",
    "pixels_per_image",
    "pixel_semantics",
    "dtype",
    "ip_instance_name",
    "bindto",
    "batch_size_register_offset",
    "hls4ml_commit",
)

HLS4ML_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class HandoffValidationError(ValueError):
    """Raised for a structurally-present but internally inconsistent handoff."""


@dataclass
class HandoffValidationResult:
    ok: bool
    model_dir: Path
    missing_files: list[str] = field(default_factory=list)
    reason: str | None = None
    manifest: dict | None = None


def _numeric_table_shape(path: Path) -> tuple[int, int]:
    """Return (rows, columns) of an hls4ml whitespace-delimited .dat file.

    Deliberately dependency-free (no numpy) since this module runs with the
    plain system Python the ``hil_run`` job uses, not the conda build
    environment. Mirrors ``np.loadtxt(path, ndmin=2)``'s row/column counting
    closely enough to validate manifest shapes: every non-blank line is one
    numeric row and every row must have the first row's column count.
    """
    rows = 0
    columns = 0
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if rows == 0:
            columns = len(tokens)
        elif len(tokens) != columns:
            raise HandoffValidationError(
                f"{path.name} row {line_number} has {len(tokens)} columns; "
                f"expected {columns}."
            )
        for token in tokens:
            try:
                value = float(token)
            except ValueError as exc:
                raise HandoffValidationError(
                    f"{path.name} row {line_number} contains nonnumeric token {token!r}."
                ) from exc
            if not math.isfinite(value):
                raise HandoffValidationError(
                    f"{path.name} row {line_number} contains nonfinite token {token!r}."
                )
        rows += 1
    if rows == 0:
        raise HandoffValidationError(f"{path.name} contains no numeric rows.")
    return rows, columns


def load_manifest(manifest_path: Path) -> dict:
    """Load and structurally validate ``hil_manifest.json``."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HandoffValidationError(f"Invalid hil_manifest.json: {exc}") from exc
    if not isinstance(manifest, dict):
        raise HandoffValidationError("hil_manifest.json must contain a JSON object.")
    missing = [f for f in REQUIRED_MANIFEST_FIELDS if f not in manifest]
    if missing:
        raise HandoffValidationError(
            f"hil_manifest.json is missing required fields: {', '.join(missing)}"
        )
    for field_name in (
        "model_name",
        "dtype",
        "pixel_semantics",
        "ip_instance_name",
        "bindto",
        "batch_size_register_offset",
        "hls4ml_commit",
    ):
        value = manifest[field_name]
        if not isinstance(value, str) or not value.strip():
            raise HandoffValidationError(
                f"hil_manifest.json field {field_name!r} must be a non-empty string."
            )
    if manifest["pixel_semantics"] != "input_elements_per_inference":
        raise HandoffValidationError(
            "hil_manifest.json field 'pixel_semantics' must be "
            "'input_elements_per_inference'."
        )
    pixels_per_image = manifest["pixels_per_image"]
    if (
        isinstance(pixels_per_image, bool)
        or not isinstance(pixels_per_image, int)
        or pixels_per_image <= 0
    ):
        raise HandoffValidationError(
            "hil_manifest.json field 'pixels_per_image' must be a positive integer."
        )
    for field_name in ("x_shape", "y_shape"):
        shape = manifest[field_name]
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                for value in shape
            )
        ):
            raise HandoffValidationError(
                f"hil_manifest.json field {field_name!r} must be two positive integers."
            )
    return manifest


def validate_handoff(model_dir: Path, model: str) -> HandoffValidationResult:
    """Validate one model's staged Stage 3 export directory.

    Args:
        model_dir: Directory containing the staged handoff files (the HIL
            job's local copy, e.g. ``ci_artifacts/<model>/``).
        model: Expected model name, used to cross-check the manifest and to
            build per-model result identifiers.

    Returns:
        A result that is either ``ok`` or carries a specific, classifiable
        skip reason - never raises for an incomplete handoff, since a
        missing model must not fail the whole HIL job.
    """
    missing_files = [
        name for name in REQUIRED_FILES if not (model_dir / name).exists()
    ]
    if missing_files:
        return HandoffValidationResult(
            ok=False,
            model_dir=model_dir,
            missing_files=missing_files,
            reason="missing_stage3_artifact",
        )

    try:
        manifest = load_manifest(model_dir / "hil_manifest.json")
    except HandoffValidationError as exc:
        return HandoffValidationResult(
            ok=False, model_dir=model_dir, reason=f"invalid_manifest: {exc}"
        )

    if manifest["model_name"] != model:
        return HandoffValidationResult(
            ok=False,
            model_dir=model_dir,
            reason=(
                "manifest_model_mismatch: hil_manifest.json declares "
                f"{manifest['model_name']!r}, expected {model!r}"
            ),
        )

    bit_stem = (model_dir / "system.bit").stem
    hwh_stem = (model_dir / "system.hwh").stem
    if bit_stem != hwh_stem:
        return HandoffValidationResult(
            ok=False,
            model_dir=model_dir,
            reason=(
                f"bitstream_hwh_stem_mismatch: system.bit stem {bit_stem!r} != "
                f"system.hwh stem {hwh_stem!r}"
            ),
        )

    if not HLS4ML_COMMIT_PATTERN.fullmatch(str(manifest.get("hls4ml_commit", ""))):
        return HandoffValidationResult(
            ok=False,
            model_dir=model_dir,
            reason=(
                "invalid_hls4ml_commit: hil_manifest.json hls4ml_commit is not "
                "a 40-hex-character commit SHA"
            ),
        )

    try:
        x_rows, x_columns = _numeric_table_shape(model_dir / "tb_input_features.dat")
        y_rows, y_columns = _numeric_table_shape(
            model_dir / "tb_output_predictions.dat"
        )
    except (OSError, ValueError) as exc:
        return HandoffValidationResult(
            ok=False,
            model_dir=model_dir,
            reason=f"unreadable_test_vectors: {exc}",
        )

    manifest_x_shape = manifest["x_shape"]
    manifest_y_shape = manifest["y_shape"]
    actual_x_shape = [x_rows, x_columns]
    actual_y_shape = [y_rows, y_columns]
    if manifest_x_shape != actual_x_shape:
        return HandoffValidationResult(
            ok=False,
            model_dir=model_dir,
            reason=(
                f"manifest_x_shape_mismatch: manifest={manifest_x_shape} "
                f"actual={actual_x_shape}"
            ),
        )
    if manifest_y_shape != actual_y_shape:
        return HandoffValidationResult(
            ok=False,
            model_dir=model_dir,
            reason=(
                f"manifest_y_shape_mismatch: manifest={manifest_y_shape} "
                f"actual={actual_y_shape}"
            ),
        )
    if x_rows != y_rows:
        return HandoffValidationResult(
            ok=False,
            model_dir=model_dir,
            reason=(
                f"test_vector_row_count_mismatch: inputs={x_rows} "
                f"predictions={y_rows}"
            ),
        )

    return HandoffValidationResult(ok=True, model_dir=model_dir, manifest=manifest)
