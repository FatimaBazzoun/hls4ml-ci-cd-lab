#!/usr/bin/env python3
"""Locate, preserve, and normalize a Vitis C-synthesis XML report."""

from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


METRIC_PATHS = {
    "lut": "./AreaEstimates/Resources/LUT",
    "ff": "./AreaEstimates/Resources/FF",
    "bram": "./AreaEstimates/Resources/BRAM_18K",
    "dsp": "./AreaEstimates/Resources/DSP",
    "latency_cycles_min": (
        "./PerformanceEstimates/SummaryOfOverallLatency/Best-caseLatency"
    ),
    "latency_cycles_max": (
        "./PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency"
    ),
    "initiation_interval_min": (
        "./PerformanceEstimates/SummaryOfOverallLatency/Interval-min"
    ),
    "initiation_interval_max": (
        "./PerformanceEstimates/SummaryOfOverallLatency/Interval-max"
    ),
}


def parse_integer(root: ET.Element, path: str) -> int | None:
    """Read one integer XML field, preserving absent/non-numeric values as null."""
    node = root.find(path)
    if node is None or node.text is None or not node.text.strip():
        return None
    try:
        return int(node.text.strip())
    except ValueError:
        return None


def valid_synthesis_report(path: Path) -> ET.Element | None:
    """Return a valid synthesis profile, or None."""
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return None
    if (
        root.tag != "profile"
        or root.find("./PerformanceEstimates/SummaryOfOverallLatency") is None
        or root.find("./AreaEstimates/Resources") is None
    ):
        return None
    return root


def locate_report(workspace: Path) -> tuple[Path, ET.Element]:
    """Locate the single valid synthesis report beneath a workspace."""
    valid: list[tuple[Path, ET.Element]] = []
    for path in sorted(workspace.rglob("*.xml")):
        root = valid_synthesis_report(path)
        if root is not None:
            valid.append((path, root))

    if not valid:
        raise ValueError(
            f"No valid C-synthesis XML report was found beneath {workspace}."
        )

    if len(valid) == 1:
        return valid[0][0], valid[0][1]

    candidates = "\n".join(f" - {item[0]}" for item in valid)
    raise ValueError(
        "Several valid C-synthesis XML reports were found and cannot be "
        f"identified safely:\n{candidates}"
    )


def parse_and_preserve(
    *,
    model: str,
    output_dir: Path,
    workspace: Path,
    artifact_dir: Path,
    job_root: Path,
    report_label: str | None = None,
) -> dict[str, object]:
    """Locate a report, copy it unchanged, and write normalized JSON."""
    report_path, root = locate_report(workspace)
    reports_dir = artifact_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{report_label}_" if report_label else ""
    preserved_path = reports_dir / f"{prefix}{report_path.name}"
    shutil.copyfile(report_path, preserved_path)

    try:
        source_report = report_path.resolve().relative_to(job_root.resolve()).as_posix()
    except ValueError:
        source_report = report_path.resolve().as_posix()

    result: dict[str, object] = {
        "model": model,
        "stage": "csynth",
        **{name: parse_integer(root, path) for name, path in METRIC_PATHS.items()},
        "source_report": source_report,
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / f"{prefix}csynth_report.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--artifact-dir", required=True, type=Path)
    parser.add_argument("--job-root", default=".", type=Path)
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    parse_and_preserve(
        model=args.model,
        output_dir=args.output_dir,
        workspace=args.workspace,
        artifact_dir=args.artifact_dir,
        job_root=args.job_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
