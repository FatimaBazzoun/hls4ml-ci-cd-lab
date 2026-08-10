#!/usr/bin/env python3
"""Render the model comparison dashboard from JSON and an HTML template."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Render dashboard HTML from model comparison JSON.")
    parser.add_argument(
        "--input",
        default="ci_artifacts/model_comparison.json",
        help="Path to model_comparison.json",
    )
    parser.add_argument(
        "--hil",
        default=None,
        help=(
            "Optional path to Stage 4's merged ci_artifacts/hil/hil_results.json. "
            "Merged into the rendered rows by model name for display only - "
            "model_comparison.json itself is never modified (Stage 4 does not "
            "aggregate into Stage 5's final comparison; see the README)."
        ),
    )
    parser.add_argument(
        "--template",
        default="ci/dashboard_template.html",
        help="Path to HTML template with __MODEL_JSON__ placeholder",
    )
    parser.add_argument(
        "--output",
        default="ci_artifacts/dashboard.html",
        help="Path to rendered HTML output",
    )
    return parser.parse_args()


def flatten_hil_result(hil_result: dict) -> dict:
    """Flatten schema-v1 HIL data into explicit-unit Stage 5 fields.

    Synthesis estimates already use unprefixed ``power_*`` keys in comparison
    rows. Board measurements therefore use ``hil_measured_*`` names and are
    never copied into or used to replace synthesis fields.
    """
    throughput = hil_result.get("throughput") or {}
    correctness = hil_result.get("correctness") or {}
    latency = hil_result.get("latency") or {}
    power = hil_result.get("power") or {}
    efficiency = hil_result.get("energy_efficiency") or {}
    return {
        "hil_status": hil_result.get("hil_status"),
        "hil_reason": hil_result.get("hil_reason") or hil_result.get("fail_reason") or hil_result.get("skip_reason"),
        "hil_latency_mean_us": latency.get("mean"),
        "hil_latency_p95_us": latency.get("p95"),
        "hil_inferences_per_second": throughput.get("inferences_per_second"),
        "hil_pixels_per_second": throughput.get("pixels_per_second"),
        "hil_pixels_per_image": throughput.get("pixels_per_image"),
        "hil_error_mae": correctness.get("mae"),
        "hil_error_mse": correctness.get("mse"),
        "hil_measured_power_status": power.get("status"),
        "hil_measured_power_coverage": power.get("coverage"),
        "hil_measured_idle_power_w": power.get("idle_mean_w"),
        "hil_measured_active_power_w": power.get("active_mean_w"),
        "hil_measured_peak_power_w": power.get("active_peak_w"),
        "hil_measured_dynamic_power_w": power.get("dynamic_mean_w"),
        "hil_measured_pixels_per_second_per_watt": efficiency.get(
            "pixels_per_second_per_watt"
        ),
        "hil_measured_pixels_per_second_per_dynamic_watt": efficiency.get(
            "pixels_per_second_per_dynamic_watt"
        ),
    }


def merge_hil_results(rows: list[dict], hil_path: Path) -> list[dict]:
    """Merge merged HIL results into comparison rows for display, by model name."""
    hil_results = json.loads(hil_path.read_text(encoding="utf-8"))
    by_model = {entry.get("model"): entry for entry in hil_results if "model" in entry}
    merged_rows = []
    for row in rows:
        merged_row = dict(row)
        hil_entry = by_model.get(row.get("model"))
        if hil_entry is not None:
            merged_row.update(flatten_hil_result(hil_entry))
        merged_rows.append(merged_row)
    return merged_rows


def main() -> int:
    """Inject model comparison JSON into the dashboard template."""
    args = parse_args()

    input_path = Path(args.input)
    template_path = Path(args.template)
    output_path = Path(args.output)

    rows = json.loads(input_path.read_text(encoding="utf-8"))
    if args.hil:
        hil_path = Path(args.hil)
        if hil_path.exists():
            rows = merge_hil_results(rows, hil_path)
        else:
            print(f"--hil path {hil_path} does not exist; rendering without HIL columns.")
    template = template_path.read_text(encoding="utf-8")

    payload = json.dumps(rows, indent=2)
    rendered = template.replace("__MODEL_JSON__", payload)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")

    print(f"Rendered dashboard: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
