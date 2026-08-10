#!/usr/bin/env python3
"""
Align power logs with pynq_deployment marker CSVs (perf_counter_ns / t_mono_ns).

Computes pooled mean total power over exact [start, end] windows per inference.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from power_log_io import load_power_log, markers_path_for_power_log


@dataclass
class InferenceWindow:
    iteration: int
    t_start_ns: int
    t_end_ns: int
    i_start: int
    i_end: int  # exclusive
    mean_total_w: float
    mean_ps_w: float
    mean_pl_w: float
    duration_ns: int
    n_samples: int


@dataclass
class SyncAnalysisResult:
    """average_power_w: pooled mean of PS+PL total over all marker [start, end] windows."""

    power_log: str
    markers_file: str
    n_inferences: int
    average_power_w: float
    windows: list[InferenceWindow]


def load_markers(path: str | Path) -> list[dict[str, str | int]]:
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "iteration": int(row["iteration"]),
                    "phase": row["phase"],
                    "t_mono_ns": int(row["t_mono_ns"]),
                }
            )
    return rows


def inference_windows_from_markers(markers: list[dict]) -> list[tuple[int, int, int]]:
    """Return list of (iteration, t_start_ns, t_end_ns) for phase start/end pairs."""
    by_iter: dict[int, dict[str, int]] = {}
    for row in markers:
        if row["phase"] not in ("start", "end"):
            continue
        it = int(row["iteration"])
        if it < 0:
            continue
        by_iter.setdefault(it, {})[row["phase"]] = int(row["t_mono_ns"])

    windows = []
    for it in sorted(by_iter):
        phases = by_iter[it]
        if "start" in phases and "end" in phases:
            windows.append((it, phases["start"], phases["end"]))
    return windows


def sample_range_for_interval(
    t_power: np.ndarray, t_start: int, t_end: int
) -> tuple[int, int]:
    i_start = int(np.searchsorted(t_power, t_start, side="left"))
    i_end = int(np.searchsorted(t_power, t_end, side="right"))
    return i_start, max(i_start, i_end)


def analyze_synced(
    power_log: str | Path,
    markers_file: str | Path | None = None,
) -> SyncAnalysisResult:
    power_log = Path(power_log)
    markers_file = Path(markers_file or markers_path_for_power_log(power_log))

    ps, pl, _mgt, total, t_mono = load_power_log(power_log)
    if t_mono is None:
        raise ValueError(
            f"{power_log} has no t_mono_ns column. "
            "Rebuild power_monitor_og from agenium-export-v2 and re-run deployment."
        )

    marker_rows = load_markers(markers_file)
    raw_windows = inference_windows_from_markers(marker_rows)

    built: list[InferenceWindow] = []

    for iteration, t_start, t_end in raw_windows:
        i_start, i_end = sample_range_for_interval(t_mono, t_start, t_end)
        if i_end <= i_start:
            continue
        sl = slice(i_start, i_end)
        built.append(
            InferenceWindow(
                iteration=iteration,
                t_start_ns=t_start,
                t_end_ns=t_end,
                i_start=i_start,
                i_end=i_end,
                mean_total_w=float(total[sl].mean()),
                mean_ps_w=float(ps[sl].mean()),
                mean_pl_w=float(pl[sl].mean()),
                duration_ns=int(t_end - t_start),
                n_samples=i_end - i_start,
            )
        )

    if not built:
        raise ValueError(f"No valid inference windows found in {markers_file}")

    concat_mask = np.zeros(len(total), dtype=bool)
    for w in built:
        concat_mask[w.i_start : w.i_end] = True

    average_power_w = float(total[concat_mask].mean())

    return SyncAnalysisResult(
        power_log=str(power_log),
        markers_file=str(markers_file),
        n_inferences=len(built),
        average_power_w=average_power_w,
        windows=built,
    )


def pick_consecutive_windows(
    windows: list[InferenceWindow],
    n_peaks: int = 3,
    peak_start: int | None = None,
) -> tuple[list[InferenceWindow], int]:
    if len(windows) < n_peaks:
        raise ValueError(f"Need at least {n_peaks} inference windows, found {len(windows)}")
    if peak_start is None:
        peak_start = max(0, len(windows) // 2 - n_peaks // 2)
    if peak_start + n_peaks > len(windows):
        raise ValueError(
            f"peak_start={peak_start} with n_peaks={n_peaks} exceeds {len(windows)} windows"
        )
    return windows[peak_start : peak_start + n_peaks], peak_start


def plot_synced_regions(
    power_log: str | Path,
    result: SyncAnalysisResult,
    output_path: str | Path,
    *,
    n_peaks: int = 3,
    peak_start: int | None = None,
    padding_samples: int = 30,
) -> int:
    """
    Plot three consecutive inference windows.
    Green = samples included in average power; white = excluded.
    Returns the index of the first plotted window.
    """
    ps, pl, _mgt, total, t_mono = load_power_log(power_log)
    trio, start_idx = pick_consecutive_windows(result.windows, n_peaks, peak_start)

    i0 = max(0, trio[0].i_start - padding_samples)
    i1 = min(len(total), trio[-1].i_end + padding_samples)
    sl = slice(i0, i1)

    t_ms = (t_mono[sl] - t_mono[i0]).astype(np.float64) * 1e-6

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_facecolor("white")

    # Green = used for average; white gaps between = not used
    for w in trio:
        t0 = (t_mono[w.i_start] - t_mono[i0]) * 1e-6
        t1 = (t_mono[w.i_end - 1] - t_mono[i0]) * 1e-6
        ax.axvspan(t0, t1, facecolor="#b8e6b8", edgecolor="green", linewidth=1.2, alpha=0.85, zorder=0)

    ax.plot(t_ms, ps[sl], color="C0", label="PS", linewidth=1.8, zorder=2)
    ax.plot(t_ms, pl[sl], color="C1", label="PL", linewidth=1.8, zorder=2)
    ax.plot(t_ms, total[sl], color="darkorange", label="PS+PL (total)", linewidth=2.2, zorder=2)

    iters = ", ".join(str(w.iteration) for w in trio)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Power (W)")
    ax.set_title(
        f"{Path(power_log).name} — inferences {iters}\n"
        f"Green = included in average  |  White = excluded  |  "
        f"Average power (all {result.n_inferences} inferences): {result.average_power_w:.3f} W"
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return start_idx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("power_logs", nargs="+", help="Power log .txt files")
    parser.add_argument("--markers", nargs="*", help="Marker CSV paths (default: <log>.markers.csv)")
    parser.add_argument("--plot", action="store_true", help="Write *_synced.png (3 consecutive windows)")
    parser.add_argument("--plot-peaks", type=int, default=3, help="Consecutive windows shown in plot")
    parser.add_argument(
        "--peak-start",
        type=int,
        default=None,
        help="Index of first window in plot (default: middle of run)",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON: average_power_w and n_inferences")
    args = parser.parse_args()

    marker_args = args.markers or []
    if marker_args and len(marker_args) not in (1, len(args.power_logs)):
        parser.error("Provide 0, 1, or N marker files matching power logs")

    results = []
    for i, log in enumerate(args.power_logs):
        markers = marker_args[i] if len(marker_args) == len(args.power_logs) else (
            marker_args[0] if len(marker_args) == 1 else None
        )
        result = analyze_synced(log, markers)
        results.append(result)

        if args.plot:
            out = Path(log).with_name(Path(log).stem + "_synced.png")
            plot_start = plot_synced_regions(
                log,
                result,
                out,
                n_peaks=args.plot_peaks,
                peak_start=args.peak_start,
            )
            if not args.json:
                print(f"  plot: {out} (windows {plot_start}–{plot_start + args.plot_peaks - 1})")

        if not args.json:
            print(f"\n=== {Path(log).name} ===")
            print(
                f"  Average power (PS+PL during inference): {result.average_power_w:.4f} W"
            )
            print(f"  (from {result.n_inferences} inference windows, marker start→end)")

    if args.json:
        payload = [
            {
                "power_log": r.power_log,
                "markers_file": r.markers_file,
                "n_inferences": r.n_inferences,
                "average_power_w": r.average_power_w,
            }
            for r in results
        ]
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
