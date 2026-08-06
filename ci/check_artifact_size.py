#!/usr/bin/env python3
"""Fail the cosim_<model> job if its curated artifact exceeds its size budget.

Sums the same COSIM_ARTIFACT_KEEP_GLOBS that generate_child_pipeline.py
turns into the job's `artifacts:paths`, so a Vitis scratch tree silently
falling back into scope trips a hard failure - the way
verify_saved_model_graph() guards the FIFO fix - instead of going unnoticed
the way the original 245 MB artifact did.

The budget itself (COSIM_ARTIFACT_SIZE_BUDGET_MB) is set by
generate_child_pipeline.py from the COSIM_ARTIFACT_MAX_MB environment
variable, defaulting to 75 MB when unset.
"""

from __future__ import annotations

import argparse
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-dir",
        required=True,
        type=Path,
        help="hls4ml_project_<model>_unified directory to measure.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files = curated_artifact_files(args.project_dir)
    size_mb = sum(files.values()) / (1024 * 1024)
    print(
        f"cosim artifact size (uncompressed): {size_mb:.1f} MB "
        f"(budget {COSIM_ARTIFACT_SIZE_BUDGET_MB} MB uncompressed)"
    )
    if size_mb > COSIM_ARTIFACT_SIZE_BUDGET_MB:
        print(
            f"FAIL: cosim_<model> artifact exceeded "
            f"{COSIM_ARTIFACT_SIZE_BUDGET_MB} MB uncompressed budget "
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
