"""Load power_monitor_og logs (with or without t_mono_ns column)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_power_log(
    file_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Returns (ps_w, pl_w, mgt_w, total_w, t_mono_ns).
    t_mono_ns is None for legacy logs without timestamps.
    """
    lines = Path(file_path).read_text().splitlines()
    if len(lines) < 2:
        raise ValueError(f"Power log too short: {file_path}")

    header = lines[0]
    has_timestamps = "t_mono_ns" in header
    data_lines = lines[1:-1] if len(lines) > 2 else lines[1:]

    ps, pl, mgt, total, timestamps = [], [], [], [], []
    for line in data_lines:
        if not line.strip():
            continue
        values = [v.strip() for v in line.split(",")]
        if len(values) < 4:
            continue
        ps.append(float(values[0]))
        pl.append(float(values[1]))
        mgt.append(float(values[2]))
        if has_timestamps:
            total.append(float(values[3]))
            timestamps.append(int(values[4]))
        else:
            total.append(float(values[3]))
            if len(values) > 4:
                timestamps.append(int(values[-1]))

    t_mono = np.array(timestamps, dtype=np.int64) if timestamps else None
    return (
        np.array(ps, dtype=np.float64),
        np.array(pl, dtype=np.float64),
        np.array(mgt, dtype=np.float64),
        np.array(total, dtype=np.float64),
        t_mono,
    )


def markers_path_for_power_log(power_log: str | Path) -> Path:
    path = Path(power_log)
    return path.with_name(path.stem + ".markers.csv")
