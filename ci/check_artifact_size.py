#!/usr/bin/env python3
"""Check staged artifact sizes without changing what GitLab uploads.

Sums the same COSIM_ARTIFACT_KEEP_GLOBS that generate_child_pipeline.py
turns into the job's `artifacts:paths`, so a Vitis scratch tree silently
falling back into scope trips a hard failure - the way
verify_saved_model_graph() guards the FIFO fix - instead of going unnoticed
the way the original 245 MB artifact did.

The budget itself (COSIM_ARTIFACT_SIZE_BUDGET_MB) is set by
generate_child_pipeline.py from the COSIM_ARTIFACT_MAX_MB environment
variable, defaulting to 75 MB when unset.

The FIFO job uses ``--recursive --warn-only`` to measure its complete result
directory against ``FIFO_ARTIFACT_WARN_MB`` (2048 MB by default). That mode is
diagnostic only and always succeeds when the threshold is exceeded.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# generate_child_pipeline.py bare-imports its sibling project_naming.py (the
# convention this ci/ package uses for scripts run directly); put ci/ itself
# on sys.path too so that resolves here, where it's imported as ci.*.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ci.generate_child_pipeline import (  # noqa: E402
    COSIM_ARTIFACT_EXCLUDE_GLOBS,
    COSIM_ARTIFACT_KEEP_GLOBS,
    COSIM_ARTIFACT_SIZE_BUDGET_MB,
)

FIFO_ARTIFACT_WARNING_MB = int(os.environ.get("FIFO_ARTIFACT_WARN_MB", "2048"))


def curated_artifact_files(project_dir: Path) -> dict[Path, int]:
    """Map every file the cosim_<model> keep-list matches to its size in bytes."""
    excluded = {
        path.resolve()
        for pattern in COSIM_ARTIFACT_EXCLUDE_GLOBS
        for path in project_dir.glob(pattern)
    }
    matched = {
        path.resolve()
        for pattern in COSIM_ARTIFACT_KEEP_GLOBS
        for path in project_dir.glob(pattern)
        if path.is_file()
    }
    return {path: path.stat().st_size for path in matched - excluded}


def curated_artifact_size_bytes(project_dir: Path) -> int:
    """Sum the size of every file the cosim_<model> keep-list matches."""
    return sum(curated_artifact_files(project_dir).values())


def recursive_artifact_files(directory: Path) -> dict[Path, int]:
    """Map every regular file below ``directory`` to its size in bytes."""
    return {
        path.resolve(): path.stat().st_size
        for path in directory.rglob("*")
        if path.is_file()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-dir",
        required=True,
        type=Path,
        help="hls4ml_project_<model>_unified directory to measure.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Measure every file recursively instead of the COSIM keep-list.",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Print a warning instead of failing when the threshold is exceeded.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files = (
        recursive_artifact_files(args.project_dir)
        if args.recursive
        else curated_artifact_files(args.project_dir)
    )
    budget_mb = (
        FIFO_ARTIFACT_WARNING_MB
        if args.warn_only
        else COSIM_ARTIFACT_SIZE_BUDGET_MB
    )
    artifact_label = "recursive FIFO" if args.recursive else "cosim"
    size_mb = sum(files.values()) / (1024 * 1024)
    print(
        f"{artifact_label} artifact size (uncompressed): {size_mb:.1f} MB "
        f"({'warning threshold' if args.warn_only else 'budget'} "
        f"{budget_mb} MB uncompressed)"
    )
    if size_mb > budget_mb:
        if args.warn_only:
            print(
                f"WARNING: {artifact_label} artifact exceeds the {budget_mb} MB "
                "uncompressed warning threshold; upload will continue."
            )
            return 0
        print(
            f"FAIL: cosim_<model> artifact exceeded "
            f"{budget_mb} MB uncompressed budget "
            f"(GitLab's compressed upload will be smaller - this checks "
            f"on-disk bytes, not the zip it ships)"
        )
        # GitLab only uploads artifacts on success (artifacts:when:
        # on_success is the default), so this log is the only place to see
        # what blew up - print it here rather than relying on inspecting
        # the (nonexistent) uploaded artifact.
        print("Largest files counted against the budget:")
        largest = sorted(files.items(), key=lambda item: item[1], reverse=True)
        for path, size in largest[:10]:
            try:
                display_path = path.relative_to(args.project_dir.resolve())
            except ValueError:
                display_path = path
            print(f"  {size / (1024 * 1024):8.2f} MB  {display_path}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
