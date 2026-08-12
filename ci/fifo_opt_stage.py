#!/usr/bin/env python3
"""Optimize FIFO depths and explicitly resynthesize the restored project."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import hls4ml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ci.build_metadata import load_build_metadata, write_build_metadata  # noqa: E402
from ci.model_graph import MODEL_GRAPH_FILE, save_model_graph  # noqa: E402
from ci.parse_csynth_report import parse_and_preserve  # noqa: E402
from ci.runtime_config import profiling_fifo_depth  # noqa: E402
from ci.testbench_data import FIFO_PROFILE_SAMPLES, validate_testbench_data  # noqa: E402
from ci.vitis_tools import (  # noqa: E402
    generated_top,
    require_tool,
    run_command,
    verify_fifo_sizing_disabled,
    write_fifo_depth_artifact,
)

FIFO_FLOW = "vitisunified:fifo_depth_optimization"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the FIFO optimization stage command line."""
    parser = argparse.ArgumentParser(
        description="Optimize FIFO depths and rerun C synthesis"
    )
    return parser.parse_args(argv)


def optimize_fifos_after_synth() -> int:
    """Apply native FIFO optimization once, then explicitly rerun C synthesis."""
    run_dir = Path.cwd().resolve()
    artifact_dir = run_dir / "stage1_artifacts"
    metadata = load_build_metadata(artifact_dir / "build_metadata.json")
    model = str(metadata["model"])
    project_name = str(metadata["project_name"])
    output_dir = (run_dir / f"hls4ml_project_{model}_unified").resolve()
    model_graph_path = run_dir / MODEL_GRAPH_FILE

    if not model_graph_path.exists():
        raise FileNotFoundError(
            f"Serialized hls4ml ModelGraph not found: {model_graph_path}"
        )

    hls_model = hls4ml.converters.load_saved_model(
        model_graph_path, output_dir=run_dir
    )
    hls_model.config.config["OutputDir"] = str(output_dir)
    hls4ml.model.optimizer.get_optimizer(FIFO_FLOW).configure(
        profiling_fifo_depth=profiling_fifo_depth()
    )

    print("FIFO_OPTIMIZATION_START")
    hls_model.apply_flow(FIFO_FLOW)
    print("FIFO_OPTIMIZATION_COMPLETE")
    verify_fifo_sizing_disabled(output_dir / "hls_kernel_config.cfg")

    native_depths = output_dir / "fifo_depths.json"
    write_fifo_depth_artifact(native_depths, output_dir / "fifo_depth.json")
    save_model_graph(hls_model, model_graph_path)

    writer = hls_model.config.backend.writer
    hls_work_dir = Path(writer.get_vitis_hls_dir(hls_model)).resolve()
    workspace = Path(writer.get_vitis_unified_working_directory(hls_model)).resolve()
    validate_testbench_data(
        output_dir, FIFO_PROFILE_SAMPLES, workload="FIFO profiling"
    )
    hls_model.config.backend.prepare_sim_config_file(hls_model, True, False)
    require_tool("v++")
    print("FIFO_OPT_CSYNTH_START")
    run_command(
        [
            "v++",
            "-c",
            "--mode",
            "hls",
            "--config",
            str(output_dir / "hls_kernel_config.cfg"),
            "--work_dir",
            "vitis_unified_project",
        ],
        hls_work_dir,
        "post-FIFO C synthesis",
    )
    print("FIFO_OPT_CSYNTH_COMPLETE")

    current_top = generated_top(output_dir / "hls_kernel_config.cfg")
    report_path = (
        hls_work_dir
        / "vitis_unified_project/hls/syn/report"
        / f"{current_top}_csynth.xml"
    )
    csynth_result = parse_and_preserve(
        model=model,
        output_dir=output_dir,
        report_path=report_path,
        artifact_dir=artifact_dir,
        job_root=run_dir,
        report_label="post_fifo",
    )
    csynth_report = Path(str(csynth_result["source_report"])).resolve()
    write_build_metadata(
        artifact_dir / "build_metadata.json",
        model=model,
        output_dir=output_dir,
        workspace=workspace,
        project_name=project_name,
        csynth_report=csynth_report,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the FIFO optimization stage."""
    parse_args(argv)
    try:
        return optimize_fifos_after_synth()
    except Exception as exc:
        print(f"\nError: {exc}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
