#!/usr/bin/env python3
"""Package and RTL-cosimulate a restored FIFO-optimized project."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ci.build_metadata import (  # noqa: E402
    load_build_metadata,
    verify_report_fingerprint,
    write_build_metadata,
)
from ci.project_restore import (  # noqa: E402
    config_referenced_paths,
    relocate_text_file,
    validate_continuation_project,
)
from ci.testbench_data import FIFO_PROFILE_SAMPLES, validate_testbench_data  # noqa: E402
from ci.vitis_tools import (  # noqa: E402
    require_tool,
    run_command,
    verify_fifo_sizing_disabled,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the final RTL COSIM stage command line."""
    parser = argparse.ArgumentParser(
        description="Package and RTL-cosimulate a FIFO-optimized project"
    )
    return parser.parse_args(argv)


def package_and_cosim_after_synth() -> int:
    """Package and RTL-cosimulate a restored, FIFO-optimized project.

    Runs RTL cosimulation as a separate validation gate so implementation
    only proceeds from a successfully cosim-verified artifact.
    """
    run_dir = Path.cwd().resolve()
    metadata_path = run_dir / "stage1_artifacts/build_metadata.json"
    metadata = load_build_metadata(metadata_path)
    old_output_dir = Path(str(metadata["output_dir"]))
    model = str(metadata["model"])
    project_name = str(metadata["project_name"])
    output_dir = (run_dir / f"hls4ml_project_{model}_unified").resolve()

    if not output_dir.exists():
        raise FileNotFoundError(f"Restored Stage 1 output directory not found: {output_dir}")

    generated_files = [
        output_dir / "hls_kernel_config.cfg",
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
        output_dir / f"vitis_workspace/{project_name}/vitis-comp.json",
    ]
    for path in generated_files:
        relocate_text_file(path, old_output_dir, output_dir)

    hls_work_dir, _, _ = validate_continuation_project(output_dir, project_name)
    validate_testbench_data(
        output_dir,
        FIFO_PROFILE_SAMPLES,
        workload="downstream RTL cosim",
    )
    for config_path in (
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
    ):
        missing_references = [
            str(path)
            for path in config_referenced_paths(config_path)
            if not path.exists()
        ]
        if missing_references:
            raise FileNotFoundError(
                f"Generated configuration {config_path} references missing paths:\n - "
                + "\n - ".join(missing_references)
            )

    report = Path(str(metadata["csynth_report"]))
    try:
        report = output_dir / report.relative_to(old_output_dir)
    except ValueError:
        report = run_dir / "stage1_artifacts/reports" / report.name
    if not report.exists():
        raise FileNotFoundError(f"Preserved C-synthesis report not found: {report}")

    expected_sha256 = str(metadata["csynth_report_sha256"])
    expected_mtime_ns = int(metadata["csynth_report_mtime_ns"])
    verify_report_fingerprint(
        report, expected_sha256, expected_mtime_ns, "STAGE2_BEFORE_PACKAGE"
    )

    require_tool("vitis-run")
    shutil.copy2(
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config.cfg",
    )
    print("STAGE2_PACKAGE_START")
    run_command(
        [
            "vitis-run",
            "--mode",
            "hls",
            "--package",
            "--config",
            str(output_dir / "hls_kernel_config.cfg"),
            "--work_dir",
            "vitis_unified_project",
        ],
        hls_work_dir,
        "HLS package",
    )
    print("STAGE2_PACKAGE_COMPLETE")
    verify_report_fingerprint(
        report, expected_sha256, expected_mtime_ns, "STAGE2_AFTER_PACKAGE"
    )

    cosim_config = output_dir / "hls_kernel_config_cosim.cfg"
    shutil.copy2(cosim_config, output_dir / "hls_kernel_config.cfg")
    active_config = output_dir / "hls_kernel_config.cfg"
    active_config.write_text(
        active_config.read_text(encoding="utf-8").replace(
            "{ENABLE_FIFO_SIZING}", "false"
        ),
        encoding="utf-8",
    )
    verify_fifo_sizing_disabled(active_config)
    validate_testbench_data(
        output_dir,
        FIFO_PROFILE_SAMPLES,
        workload="downstream RTL cosim",
    )
    print("STAGE2_COSIM_START")
    run_command(
        [
            "vitis-run",
            "--mode",
            "hls",
            "--cosim",
            "--config",
            str(active_config),
            "--work_dir",
            "vitis_unified_project",
        ],
        hls_work_dir,
        "RTL cosimulation",
    )
    print("STAGE2_COSIM_COMPLETE")
    verify_report_fingerprint(
        report, expected_sha256, expected_mtime_ns, "STAGE2_AFTER_COSIM"
    )

    workspace = output_dir / "vitis_workspace"
    write_build_metadata(
        metadata_path,
        model=model,
        output_dir=output_dir,
        workspace=workspace,
        project_name=project_name,
        csynth_report=report,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the final RTL COSIM stage."""
    parse_args(argv)
    try:
        return package_and_cosim_after_synth()
    except Exception as exc:
        print(f"\nError: {exc}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
