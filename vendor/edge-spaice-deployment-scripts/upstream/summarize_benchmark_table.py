#!/usr/bin/env python3
"""Build summary table: throughput, power, latency, efficiency (matches report format)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from analyze_synced_power import analyze_synced


@dataclass(frozen=True)
class BenchmarkConfig:
    key: str
    model_label: str
    power_log: str
    image_dimension: int


# Must match run_all_deployments.sh naming.
BENCHMARK_CONFIGS = [
    BenchmarkConfig(
        key="50k_4b_256_dim256_freq200",
        model_label="50k – 4bit – 256x256 (f=200)",
        power_log="50k_4b_256_dim256_freq200.txt",
        image_dimension=256,
    ),
    BenchmarkConfig(
        key="100k_4b_256_dim256_freq300",
        model_label="100k – 4bit – 256x256 (f=300)",
        power_log="100k_4b_256_dim256_freq300.txt",
        image_dimension=256,
    ),
    BenchmarkConfig(
        key="100k_4b_dim512_freq250",
        model_label="100k – 4bit – 512x512 (f=250)",
        power_log="100k_4b_dim512_freq250.txt",
        image_dimension=512,
    ),
]

DEPLOYMENT_NAME = "hls4ml"


def efficiency_metric(frames_per_s: float, image_dim: int, power_w: float) -> float:
    """Pixels s⁻¹ W⁻¹ (×10⁶)."""
    pixels_per_s = frames_per_s * (image_dim**2)
    return pixels_per_s / power_w / 1e6


def load_results_json(power_dir: Path, key: str) -> dict:
    path = power_dir / f"{key}.results.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing results file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def collect_row(cfg: BenchmarkConfig, power_dir: Path) -> dict:
    metrics = load_results_json(power_dir, cfg.key)
    power_log = power_dir / cfg.power_log
    power = analyze_synced(power_log)

    throughput = float(metrics["throughput_fps"])
    latency_ms = metrics.get("latency_ms")
    if latency_ms is None:
        raise ValueError(f"No latency_ms in {cfg.key}.results.json — re-run with latency enabled.")
    latency_ms = float(latency_ms)
    power_w = power.average_power_w
    eff = efficiency_metric(throughput, cfg.image_dimension, power_w)

    return {
        "model": cfg.model_label,
        "deployment": DEPLOYMENT_NAME,
        "frames_per_s": throughput,
        "power_w": power_w,
        "latency_ms": latency_ms,
        "efficiency": eff,
    }


def format_table(rows: list[dict]) -> str:
    headers = [
        "Model",
        "Deployment",
        "Frames s⁻¹",
        "Power (W)",
        "Latency (ms)",
        "Pixels s⁻¹ W⁻¹ (×10⁶)",
    ]
    col_widths = [32, 12, 14, 12, 14, 22]

    def fmt_row(cells: list[str]) -> str:
        return " | ".join(c.ljust(w) for c, w in zip(cells, col_widths))

    lines = [
        fmt_row(headers),
        "-+-".join("-" * w for w in col_widths),
    ]
    for r in rows:
        lines.append(
            fmt_row(
                [
                    r["model"],
                    r["deployment"],
                    f"{r['frames_per_s']:.1f}",
                    f"{r['power_w']:.1f}",
                    f"{r['latency_ms']:.1f}",
                    f"{r['efficiency']:.1f}",
                ]
            )
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--power-dir",
        type=Path,
        default=Path("power_logs"),
        help="Directory with .txt, .markers.csv, .results.json files",
    )
    parser.add_argument("--plot", action="store_true", help="Also write synced region plots")
    args = parser.parse_args()

    power_dir = args.power_dir
    rows = []
    for cfg in BENCHMARK_CONFIGS:
        rows.append(collect_row(cfg, power_dir))
        if args.plot:
            from analyze_synced_power import plot_synced_regions

            log = power_dir / cfg.power_log
            result = analyze_synced(log)
            plot_synced_regions(log, result, log.with_name(log.stem + "_synced.png"))

    table = format_table(rows)
    print()
    print("========== Benchmark summary ==========")
    print(table)
    print()

    summary_path = power_dir / "benchmark_summary.txt"
    summary_path.write_text(table + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
