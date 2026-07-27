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


def synthesis_identity(path: Path) -> tuple[ET.Element, str] | None:
    """Return a valid synthesis profile and top name, or None."""
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return None
    top = root.findtext("./UserAssignments/TopModelName")
    if (
        root.tag != "profile"
        or not top
        or root.find("./PerformanceEstimates/SummaryOfOverallLatency") is None
        or root.find("./AreaEstimates/Resources") is None
    ):
        return None
    return root, top.strip()


def locate_report(workspace: Path, expected_top: str) -> tuple[Path, ET.Element]:
    """Locate one safely identified top-level synthesis report."""
    valid: list[tuple[Path, ET.Element, str]] = []
    for path in sorted(workspace.rglob("*.xml")):
        identity = synthesis_identity(path)
        if identity is not None:
            root, top = identity
            if top == expected_top:
                valid.append((path, root, top))

    if not valid:
        raise ValueError(
            f"No valid C-synthesis XML report for top {expected_top!r} "
            f"was found beneath {workspace}."
        )

    exact_name = [
        item for item in valid if item[0].name == f"{expected_top}_csynth.xml"
    ]
    if len(exact_name) == 1:
        return exact_name[0][0], exact_name[0][1]
    if len(exact_name) > 1:
        valid = exact_name

    if len(valid) == 1:
        return valid[0][0], valid[0][1]

    candidates = "\n".join(f" - {item[0]}" for item in valid)
    raise ValueError(
        "Several valid C-synthesis XML reports match the generated top and "
        f"cannot be identified safely:\n{candidates}"
    )


def parse_and_preserve(
    *,
    model: str,
    output_dir: Path,
    workspace: Path,
    expected_top: str,
    artifact_dir: Path,
    job_root: Path,
    report_label: str | None = None,
) -> dict[str, object]:
    """Locate a report, copy it unchanged, and write normalized JSON."""
    report_path, root = locate_report(workspace, expected_top)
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
    parser.add_argument("--expected-top", required=True)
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
        expected_top=args.expected_top,
        artifact_dir=args.artifact_dir,
        job_root=args.job_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
