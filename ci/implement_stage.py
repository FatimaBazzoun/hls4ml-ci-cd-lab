#!/usr/bin/env python3
"""Run implementation and prepare the Stage 4 HIL handoff."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ci.build_metadata import load_build_metadata, verify_report_fingerprint  # noqa: E402
from ci.hil_export import finalize_hil_export  # noqa: E402
from ci.project_restore import (  # noqa: E402
    relocate_text_file,
    validate_continuation_project,
)
from ci.vitis_tools import generated_top, run_command  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse implementation-stage arguments."""
    parser = argparse.ArgumentParser(
        description="Implement a COSIM-verified Vitis Unified project"
    )
    return parser.parse_args(argv)


def implement_after_cosim() -> int:
    """Implement and produce a bitstream for a COSIM-verified project.

    Restores the project the same way every other continuation stage does,
    then re-verifies the C-synthesis report fingerprint that ci/cosim_stage.py
    stamped into build_metadata.json before running link_system.sh. That
    script performs synthesis, implementation, place and route, and bitstream
    generation internally. Finally, the complete Stage 4 HIL handoff is
    assembled in export/.
    """
    run_dir = Path.cwd().resolve()
    metadata_path = run_dir / "stage1_artifacts/build_metadata.json"
    metadata = load_build_metadata(metadata_path)
    old_output_dir = Path(str(metadata["output_dir"]))
    model = str(metadata["model"])
    project_name = str(metadata["project_name"])
    output_dir = (run_dir / f"hls4ml_project_{model}_unified").resolve()

    if not output_dir.exists():
        raise FileNotFoundError(
            f"Restored Stage 1 output directory not found: {output_dir}"
        )

    generated_files = [
        output_dir / "hls_kernel_config.cfg",
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
        output_dir / f"vitis_workspace/{project_name}/vitis-comp.json",
    ]
    for path in generated_files:
        relocate_text_file(path, old_output_dir, output_dir)

    _, hls_exec_dir, linker_dir = validate_continuation_project(
        output_dir, project_name
    )

    # Current-runtime discovery only: this identifies the packaged kernel and
    # generated IP used by the HIL manifest; it is not compared across stages.
    top = generated_top(output_dir / "hls_kernel_config_csim.cfg")

    # link_system.sh references this .xo by a path relative to linker_dir. It
    # was produced by the COSIM packaging step and is not regenerated here.
    kernel_xo = hls_exec_dir / f"{top}.xo"
    if not kernel_xo.exists():
        raise FileNotFoundError(
            f"Packaged kernel object not found: {kernel_xo}. "
            "link_system.sh references this file by a path relative to "
            "vitis_workspace/system_link/, produced by cosim_<model>'s "
            "packaging step and expected to still be present here - check "
            "that cosim_<model>'s artifact still carries "
            "vitis_unified_project/*.xo alongside system_link/."
        )

    report = Path(str(metadata["csynth_report"]))
    try:
        report = output_dir / report.relative_to(old_output_dir)
    except ValueError:
        report = run_dir / "stage1_artifacts/reports" / report.name
    if not report.exists():
        raise FileNotFoundError(f"Preserved C-synthesis report not found: {report}")

    verify_report_fingerprint(
        report,
        str(metadata["csynth_report_sha256"]),
        int(metadata["csynth_report_mtime_ns"]),
        "STAGE3_BEFORE_IMPLEMENTATION",
    )

    print("STAGE2_IMPLEMENTATION_START")
    run_command(["./link_system.sh"], linker_dir, "implementation and bitstream")
    print("STAGE2_IMPLEMENTATION_COMPLETE")

    finalize_hil_export(output_dir, model, top)
    print("STAGE3_HIL_EXPORT_COMPLETE")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the implementation continuation stage."""
    parse_args(argv)
    try:
        return implement_after_cosim()
    except Exception as exc:
        print(f"\nError: {exc}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
