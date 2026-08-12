"""Assemble the filesystem handoff consumed by Stage 4 HIL."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

import numpy as np

from ci.testbench_data import load_testbench_data


def pinned_hls4ml_commit() -> str:
    """Read the hls4ml fork commit pinned in envs/environment-base.yml.

    Requires a full 40-hex-character commit SHA, not a branch or tag: a
    manifest that recorded a moving ref instead would be close to
    worthless for reproducibility, and wouldn't have caught the incident
    that motivated pinning a SHA here in the first place - main once
    pointed at 0c883daf, which had no vitis_unified backend at all (see
    651ff87). Fail loudly rather than silently record a ref that can move.
    """
    env_file = Path(__file__).resolve().parents[1] / "envs/environment-base.yml"
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip().strip("-").strip().strip('"')
        if stripped.startswith("git+") and "hls4ml.git@" in stripped:
            ref = stripped.rsplit("@", 1)[1]
            if not re.fullmatch(r"[0-9a-f]{40}", ref):
                raise ValueError(
                    f"Pinned hls4ml ref {ref!r} in {env_file} is not a full "
                    "40-hex-character commit SHA; pin an exact commit, not a "
                    "branch or tag, so hil_manifest.json stays reproducible."
                )
            return ref
    raise ValueError(f"No pinned hls4ml git+ pip requirement found in {env_file}")


def write_hil_manifest(
    export_dir: Path, output_dir: Path, model: str, top: str
) -> Path:
    """Write export/hil_manifest.json, the HIL job's assertable contract.

    dtype is hardcoded to float32: this pipeline always converts with
    input_type="float"/output_type="float", so the generated AXI stream uses
    float payloads rather than the fixed-point type used inside the model.
    """
    x_shape = load_testbench_data(output_dir / "tb_data/tb_input_features.dat").shape
    y_shape = load_testbench_data(output_dir / "tb_data/tb_output_predictions.dat").shape
    manifest = {
        "model_name": model,
        "x_shape": list(x_shape),
        "y_shape": list(y_shape),
        "pixels_per_image": int(np.prod(x_shape[1:])),
        "pixel_semantics": "input_elements_per_inference",
        "dtype": "float32",
        "ip_instance_name": f"{top}_1",
        "bindto": f"xilinx.com:hls:{top}:1.0",
        "batch_size_register_offset": "0x10",
        "hls4ml_commit": pinned_hls4ml_commit(),
    }
    manifest_path = export_dir / "hil_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def finalize_hil_export(output_dir: Path, model: str, top: str) -> None:
    """Make export/ self-contained: bitstream, driver, vectors, manifest.

    system.bit/system.hwh and axi_stream_driver.py are already in export/ by
    the time this runs; this adds the test vectors and manifest needed by HIL.
    """
    export_dir = output_dir / "export"
    tb_data = output_dir / "tb_data"
    for filename in ("system.bit", "system.hwh"):
        hardware_file = export_dir / filename
        if not hardware_file.is_file():
            raise RuntimeError(
                f"Required implemented HIL hardware file not found: {hardware_file}"
            )
        if hardware_file.stat().st_size == 0:
            raise RuntimeError(
                f"Required implemented HIL hardware file is empty: {hardware_file}"
            )
    for filename in (
        "tb_input_features.dat",
        "tb_output_predictions.dat",
        "rtl_cosim_results.log",
    ):
        source = tb_data / filename
        if not source.exists():
            raise FileNotFoundError(f"Required HIL test vector not found: {source}")
        shutil.copy2(source, export_dir / filename)
    write_hil_manifest(export_dir, output_dir, model, top)
