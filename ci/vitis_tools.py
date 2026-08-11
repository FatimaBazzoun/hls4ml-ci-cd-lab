#!/usr/bin/env python3
"""Small helpers for invoking and validating Vitis-generated projects."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess


def require_tool(name: str) -> None:
    """Fail clearly when a required Vitis executable is unavailable."""
    if shutil.which(name) is None:
        raise RuntimeError(f"Required Vitis executable not found on PATH: {name}")


def run_command(command: list[str], cwd: Path, task: str) -> None:
    """Run one Stage 1 command and fail immediately on an error."""
    print(f"Running {task}: {' '.join(command)}")
    subprocess.run(command, cwd=cwd, check=True)


def generated_top(config_path: Path) -> str:
    """Read the generated synthesis top from the hls4ml configuration."""
    for line in config_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip() == "syn.top" and value.strip():
            return value.strip()
    raise ValueError(f"Generated configuration has no syn.top value: {config_path}")


def verify_fifo_sizing_disabled(config_path: Path) -> None:
    """Require the generated cosimulation configuration to disable FIFO sizing."""
    if not config_path.exists():
        raise FileNotFoundError(f"Generated cosimulation configuration not found: {config_path}")
    settings: dict[str, str] = {}
    for line in config_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            settings[key.strip()] = value.strip()
    if settings.get("cosim.enable_fifo_sizing") != "false":
        raise ValueError(
            "Generated cosimulation configuration must contain "
            f"cosim.enable_fifo_sizing=false: {config_path}"
        )


def write_fifo_depth_artifact(native_path: Path, artifact_path: Path) -> dict[str, int]:
    """Validate hls4ml's native FIFO report and copy its optimized values."""
    if not native_path.exists():
        raise FileNotFoundError(f"Native FIFO depth report not found: {native_path}")
    try:
        native_depths = json.loads(native_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid native FIFO depth report: {native_path}") from exc
    if not isinstance(native_depths, dict):
        raise ValueError("Native FIFO depth report must contain a JSON object.")

    optimized_depths: dict[str, int] = {}
    for fifo_name, depths in native_depths.items():
        if (
            not isinstance(fifo_name, str)
            or not isinstance(depths, dict)
            or not isinstance(depths.get("optimized"), int)
            or isinstance(depths.get("optimized"), bool)
            or depths["optimized"] < 0
        ):
            raise ValueError(
                "Native FIFO depth report has an invalid optimized value for "
                f"{fifo_name!r}."
            )
        optimized_depths[fifo_name] = depths["optimized"]

    artifact_path.write_text(
        json.dumps(optimized_depths, indent=2) + "\n", encoding="utf-8"
    )
    return optimized_depths
