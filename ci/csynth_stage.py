#!/usr/bin/env python3
"""Restore a verified CSIM handoff and run the initial C-synthesis stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ci.build_metadata import (  # noqa: E402
    load_csim_metadata,
    sha256_file,
    write_build_metadata,
)
from ci.parse_csynth_report import parse_and_preserve  # noqa: E402
from ci.project_restore import (  # noqa: E402
    relocate_text_file,
    validate_continuation_project,
)
from ci.testbench_data import (  # noqa: E402
    replace_with_downstream_testbench,
    validate_testbench_data,
)
from ci.vitis_tools import generated_top, require_tool, run_command  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the initial C-synthesis stage command line."""
    parser = argparse.ArgumentParser(
        description="Run C synthesis from a restored, verified CSIM project"
    )
    return parser.parse_args(argv)


def synthesize_after_csim() -> int:
    """Restore a compared CSIM project and run only explicit C synthesis."""
    run_dir = Path.cwd().resolve()
    artifact_dir = run_dir / "stage1_artifacts"
    metadata = load_csim_metadata(artifact_dir / "csim_metadata.json")
    model = str(metadata["model"])
    project_name = str(metadata["project_name"])
    old_output_dir = Path(str(metadata["output_dir"]))
    output_dir = (run_dir / f"hls4ml_project_{model}_unified").resolve()
    workspace = output_dir / "vitis_workspace"
    comparison = artifact_dir / "csim_comparison.json"

    if sha256_file(comparison) != str(metadata["csim_comparison_sha256"]):
        raise RuntimeError("Restored CSIM comparison does not match its metadata.")
    comparison_result = json.loads(comparison.read_text(encoding="utf-8"))
    if comparison_result.get("passed") is not True:
        raise RuntimeError("Restored CSIM comparison did not pass.")

    generated_files = [
        output_dir / "hls_kernel_config.cfg",
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
        output_dir / f"vitis_workspace/{project_name}/vitis-comp.json",
    ]
    for path in generated_files:
        relocate_text_file(path, old_output_dir, output_dir)

    hls_work_dir, _, _ = validate_continuation_project(output_dir, project_name)
    validation_inputs = np.load(run_dir / "validation_inputs.npy")
    validate_testbench_data(
        output_dir, validation_inputs.shape[0], workload="Stage 1 csim"
    )
    require_tool("v++")
    print("STAGE1_CSYNTH_START")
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
        "C synthesis",
    )
    print("STAGE1_CSYNTH_COMPLETE")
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
        report_label="initial",
    )
    print("C-synthesis report parsed\n")

    csynth_report = Path(str(csynth_result["source_report"])).resolve()
    report_stat = csynth_report.stat()
    print(
        f"STAGE1_CSYNTH_REPORT path={csynth_report} "
        f"sha256={sha256_file(csynth_report)} "
        f"mtime_ns={report_stat.st_mtime_ns}"
    )
    write_build_metadata(
        artifact_dir / "build_metadata.json",
        model=model,
        output_dir=output_dir,
        workspace=workspace,
        project_name=project_name,
        csynth_report=csynth_report,
    )
    replace_with_downstream_testbench(
        output_dir,
        validation_inputs,
        np.load(run_dir / "keras_reference_predictions.npy"),
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the initial C-synthesis stage."""
    parse_args(argv)
    try:
        return synthesize_after_csim()
    except Exception as exc:
        print(f"\nError: {exc}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
