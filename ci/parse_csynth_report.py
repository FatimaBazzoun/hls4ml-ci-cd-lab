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


def load_synthesis_report(report_path: Path) -> ET.Element:
    """Load one explicitly identified C-synthesis report."""
    if not report_path.is_file():
        raise FileNotFoundError(f"C-synthesis XML report not found: {report_path}")
    root = valid_synthesis_report(report_path)
    if root is None:
        raise ValueError(f"Invalid C-synthesis XML report: {report_path}")
    return root


def parse_and_preserve(
    *,
    model: str,
    output_dir: Path,
    report_path: Path,
    artifact_dir: Path,
    job_root: Path,
    report_label: str | None = None,
) -> dict[str, object]:
    """Validate an explicit report, copy it unchanged, and write normalized JSON."""
    root = load_synthesis_report(report_path)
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
    parser.add_argument("--report-path", required=True, type=Path)
    parser.add_argument("--artifact-dir", required=True, type=Path)
    parser.add_argument("--job-root", default=".", type=Path)
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    parse_and_preserve(
        model=args.model,
        output_dir=args.output_dir,
        report_path=args.report_path,
        artifact_dir=args.artifact_dir,
        job_root=args.job_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
