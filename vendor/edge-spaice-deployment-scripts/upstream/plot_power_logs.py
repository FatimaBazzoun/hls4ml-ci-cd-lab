import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from power_log_io import load_power_log


def plot_power_logs_file(
    file_path,
    index_start=0,
    index_end=-1,
    skip_first_line=True,
    calculate_power=False,
    output_path=None,
):
    """
    Plot power measurements from a txt log file.

    Args:
        file_path (str): Path to the txt log file.
        index_start (int, optional): Start index for the plot range. Defaults to 0.
        index_end (int, optional): End index for the plot range. Defaults to -1 (end of the file).
        skip_first_line (bool, optional): If True, skips the first line of the file (header). Defaults to True.
    """
    ps, pl, _mgt, total, t_mono = load_power_log(file_path)

    ps = ps[index_start:index_end]
    pl = pl[index_start:index_end]
    total = total[index_start:index_end]
    if t_mono is not None:
        t_mono = t_mono[index_start:index_end]
        x = (t_mono - t_mono[0]).astype(np.float64) * 1e-6
        x_label = "Time since start (ms)"
    else:
        x = np.arange(len(ps))
        x_label = "Sample"

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.plot(x, ps, label="PS", linewidth=2)
    ax.plot(x, pl, label="PL", linewidth=2)
    ax.plot(x, total, label="PS+PL", linewidth=2)

    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel('Power (W)', fontsize=14)
    ax.set_title(f'Power Monitoring — {Path(file_path).name}', fontsize=16)
    ax.legend()
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved plot to {output_path}")
    else:
        plt.show()

    mean_power = None
    if calculate_power:
        mean_power = float(total.mean())
        print("Mean Power = ", mean_power, " (W)")

    return mean_power


def _default_output_path(input_path: str) -> str:
    path = Path(input_path)
    return str(path.with_suffix(".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot power log files from power_monitor_og.")
    parser.add_argument(
        "log_files",
        nargs="+",
        help="One or more power log .txt files",
    )
    parser.add_argument(
        "--output",
        nargs="*",
        help="Output image path(s); defaults to <log>.png beside each input file",
    )
    parser.add_argument("--calculate-power", action="store_true", help="Print mean total power")
    args = parser.parse_args()

    outputs = args.output or []
    if outputs and len(outputs) not in (1, len(args.log_files)):
        parser.error("Provide zero outputs (auto .png), one output, or one per input file")

    for i, log_file in enumerate(args.log_files):
        out = outputs[i] if len(outputs) == len(args.log_files) else (outputs[0] if len(outputs) == 1 else _default_output_path(log_file))
        plot_power_logs_file(log_file, calculate_power=args.calculate_power, output_path=out)
