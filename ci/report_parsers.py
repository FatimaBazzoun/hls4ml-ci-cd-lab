"""Parse synthesis, simulation, and implementation report contents."""

from __future__ import annotations

from pathlib import Path
import re
import xml.etree.ElementTree as ET


CSYNTH_METRIC_PATHS = {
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


def extract_number(value: str) -> str:
    """Return the first integer or decimal number in a string, or ``N/A``."""
    match = re.search(r"-?\d+(?:\.\d+)?", value)
    return match.group(0) if match else "N/A"


def parse_hls_compile_report(hls_rpt: Path) -> dict[str, str]:
    """Parse latency estimates from a text hls_compile report."""
    lines = hls_rpt.read_text(encoding="utf-8", errors="ignore").splitlines()
    best: tuple[int, float, str] | None = None
    for line in lines:
        if not line.strip().startswith("|"):
            continue
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) < 7 or not parts[3].isdigit():
            continue
        try:
            latency_cycles = int(parts[3])
            latency_ns = float(parts[4])
        except ValueError:
            continue
        if best is None or latency_cycles > best[0]:
            best = (latency_cycles, latency_ns, extract_number(parts[6]))
    if best is None:
        raise ValueError(f"Failed to parse HLS latency in {hls_rpt}")
    latency_cycles, latency_ns, interval = best
    latency_us = latency_ns / 1000.0
    return {
        "hls_ii_min": interval,
        "hls_ii_max": interval,
        "hls_latency_min_us": f"{latency_us:.3f} us",
        "hls_latency_avg_us": f"{latency_us:.3f} us",
        "hls_latency_max_us": f"{latency_us:.3f} us",
        "hls_latency_cycles": str(latency_cycles),
    }


def parse_rtl_cosim(cosim_rpt: Path) -> dict[str, str]:
    """Parse RTL co-simulation latency and interval metrics."""
    lines = cosim_rpt.read_text(encoding="utf-8", errors="ignore").splitlines()

    def parse_line(target: str) -> dict[str, str] | None:
        for line in lines:
            if target not in line or "|" not in line:
                continue
            numbers = re.findall(r"-?\d+(?:\.\d+)?", line)
            if len(numbers) < 6:
                continue
            metrics = {
                "rtl_latency_min_cycles": numbers[0],
                "rtl_latency_avg_cycles": numbers[1],
                "rtl_latency_max_cycles": numbers[2],
                "rtl_interval_min_cycles": numbers[3],
                "rtl_interval_avg_cycles": numbers[4],
                "rtl_interval_max_cycles": numbers[5],
            }
            if len(numbers) >= 7:
                metrics["rtl_total_exec_cycles"] = numbers[6]
            return metrics
        return None

    return parse_line("Verilog") or parse_line("VHDL") or {}


def parse_utilization(util_path: Path) -> dict[str, str]:
    """Parse implementation utilization actuals from a Vivado report."""
    lines = util_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for line in lines:
        if "(top)" not in line or not line.strip().startswith("|"):
            continue
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) < 11:
            break
        return {
            "impl_lut": extract_number(parts[2]),
            "impl_ff": extract_number(parts[6]),
            "impl_bram36": extract_number(parts[7]),
            "impl_bram18": extract_number(parts[8]),
            "impl_uram": extract_number(parts[9]),
            "impl_dsp": extract_number(parts[10]),
        }
    summary = {}
    patterns = {
        r"^\|\s*CLB LUTs\s*\|": ("impl_lut", "impl_lut_pct"),
        r"^\|\s*CLB Registers\s*\|": ("impl_ff", "impl_ff_pct"),
        r"^\|\s*RAMB36/FIFO": ("impl_bram36", "impl_bram36_pct"),
        r"^\|\s*RAMB18\s*\|": ("impl_bram18", "impl_bram18_pct"),
        r"^\|\s*DSPs\s*\|": ("impl_dsp", "impl_dsp_pct"),
        r"^\|\s*URAM\s*\|": ("impl_uram", "impl_uram_pct"),
        r"^\|\s*URAMs\s*\|": ("impl_uram", "impl_uram_pct"),
    }
    for line in lines:
        for pattern, (field, pct_field) in patterns.items():
            if not re.search(pattern, line):
                continue
            parts = [part.strip() for part in line.strip().strip("|").split("|")]
            if len(parts) >= 2:
                value = extract_number(parts[1])
                if value != "N/A":
                    summary[field] = value
            if len(parts) > 2:
                pct_value = extract_number(parts[-1])
                if pct_value != "N/A":
                    summary[pct_field] = pct_value
            break
    if summary:
        return summary
    raise ValueError(f"Failed to parse utilization in {util_path}")


def parse_timing_summary(timing_path: Path) -> dict[str, str]:
    """Parse routed timing slack and clock actuals from a Vivado report."""
    lines = timing_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    clk_period = "N/A"
    clk_freq = "N/A"
    in_clock_summary = False
    for line in lines:
        if "Clock Summary" in line:
            in_clock_summary = True
            continue
        if not in_clock_summary or line.strip().startswith("Clock"):
            continue
        if not line.strip() or set(line.strip()) <= {"-"}:
            continue
        numbers = re.findall(r"-?\d+(?:\.\d+)?", line)
        if len(numbers) >= 2:
            clk_period, clk_freq = numbers[-2], numbers[-1]
            break
    in_summary = False
    for idx, line in enumerate(lines):
        if "Design Timing Summary" in line:
            in_summary = True
            continue
        if not in_summary or not line.strip().startswith("WNS("):
            continue
        for candidate in lines[idx + 1 : idx + 6]:
            candidate = candidate.strip()
            if not candidate or set(candidate) <= {"-", " "}:
                continue
            values = re.findall(r"-?\d+(?:\.\d+)?", candidate)
            if len(values) >= 12:
                return {
                    "wns_ns": values[0],
                    "clk_period_ns": clk_period,
                    "clk_freq_mhz": clk_freq,
                }
    raise ValueError(f"Failed to parse timing summary in {timing_path}")


def is_timing_met(wns_ns: str) -> bool | None:
    """Return whether routed worst negative slack is non-negative."""
    if not wns_ns:
        return None
    try:
        return float(wns_ns) >= 0
    except ValueError:
        return None


def parse_power_summary(power_path: Path) -> dict[str, str]:
    """Parse total, dynamic, and static power actuals from a Vivado report."""
    text = power_path.read_text(encoding="utf-8", errors="ignore")

    def find(pattern: str) -> str:
        match = re.search(pattern, text)
        return match.group(1) if match else "N/A"

    power_total = find(r"Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)")
    power_dynamic = find(r"Dynamic \(W\)\s*\|\s*([0-9.]+)")
    power_static = find(r"Device Static \(W\)\s*\|\s*([0-9.]+)")
    if "N/A" in (power_total, power_dynamic, power_static):
        raise ValueError(f"Failed to parse power in {power_path}")
    return {
        "power_total_w": power_total,
        "power_dynamic_w": power_dynamic,
        "power_static_w": power_static,
    }


def parse_impl_elapsed(runme_log: Path) -> dict[str, str]:
    """Parse total implementation elapsed seconds from Vivado run logs."""
    text = runme_log.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r"elapsed = (\d+):(\d+):(\d+)", text)
    if not matches:
        raise ValueError(f"No elapsed time found in {runme_log}")
    total = sum(
        int(hours) * 3600 + int(minutes) * 60 + int(seconds)
        for hours, minutes, seconds in matches
    )
    return {"impl_elapsed_sec": str(total)}
