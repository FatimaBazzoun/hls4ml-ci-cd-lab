#!/usr/bin/env python3
"""Write a per-model Stage 3 post-implementation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .compare_models import report_paths
    from .report_parsers import is_timing_met, parse_timing_summary, parse_utilization
except ImportError:  # Direct script execution from ci/.
    from compare_models import report_paths
    from report_parsers import is_timing_met, parse_timing_summary, parse_utilization


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Write a per-model Stage 3 post-implementation report."
    )
    parser.add_argument("--model-dir", required=True, help="Path to a results/<model> build directory")
    return parser.parse_args()


def build_impl_report(model_dir: Path) -> dict:
    """Combine utilization and timing actuals into one Stage 3 report.

    Args:
        model_dir: Per-model build output directory, e.g. ``results/<model>``.

    Returns:
        JSON-serializable report with post-implementation actuals under
        ``post_implementation_actual`` and a top-level ``timing_met`` verdict.
    """
    paths = report_paths(model_dir)
    util_rpt = paths["util_rpt"]
    timing_rpt = paths["timing_rpt"]

    if not util_rpt or not util_rpt.exists():
        raise FileNotFoundError(f"Utilization report not found: {util_rpt}")
    if not timing_rpt or not timing_rpt.exists():
        raise FileNotFoundError(f"Timing summary report not found: {timing_rpt}")

    post_implementation_actual = {
        **parse_utilization(util_rpt),
        **parse_timing_summary(timing_rpt),
    }

    report = {
        "model": model_dir.name,
        "post_implementation_actual": post_implementation_actual,
    }
    if "wns_ns" in post_implementation_actual:
        report["timing_met"] = is_timing_met(post_implementation_actual["wns_ns"])

    return report


def main() -> int:
    """Write ``reports/<model_name>_impl_report.json`` for one model."""
    args = parse_args()
    model_dir = Path(args.model_dir)

    report = build_impl_report(model_dir)

    output_path = Path("reports") / f"{model_dir.name}_impl_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
