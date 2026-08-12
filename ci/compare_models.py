#!/usr/bin/env python3
"""Generate model comparison JSON from local hls4ml build results."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

try:
    from .report_parsers import (
        is_timing_met,
        parse_hls_compile_report,
        parse_impl_elapsed,
        parse_power_summary,
        parse_rtl_cosim,
        parse_timing_summary,
        parse_utilization,
    )
except ImportError:  # Direct script execution from ci/.
    from report_parsers import (
        is_timing_met,
        parse_hls_compile_report,
        parse_impl_elapsed,
        parse_power_summary,
        parse_rtl_cosim,
        parse_timing_summary,
        parse_utilization,
    )


def update_if_present(metrics: dict[str, str], path: Path | None, parser) -> None:
    """Merge parsed metrics when an optional report exists.

    Args:
        metrics: Mutable metrics dictionary for one model row.
        path: Optional report path.
        parser: Callable that converts the report into a metrics dictionary.
    """
    if not path or not path.exists():
        return
    try:
        metrics.update(parser(path))
    except Exception as exc:
        metrics[f"parse_warning_{path.name}"] = str(exc)


def parse_model_info(model_info: Path) -> dict:
    """Read model metadata generated during a build job."""
    return json.loads(model_info.read_text(encoding="utf-8"))


def vitis_project_dir(model_dir: Path) -> Path:
    """Return the expected Vitis Unified hls4ml project directory."""
    return model_dir / f"hls4ml_project_{model_dir.name}_unified"


def first_glob(directory: Path, pattern: str) -> Path | None:
    """Return the first path matching a non-recursive glob pattern."""
    matches = sorted(directory.glob(pattern)) if directory.exists() else []
    return matches[0] if matches else None


def report_paths(model_dir: Path) -> dict[str, Path | None]:
    """Build explicit Vitis Unified report and artifact paths for one model."""
    project_dir = vitis_project_dir(model_dir)
    final_reports = project_dir / "final_reports"
    export_dir = project_dir / "export"

    return {
        "util_rpt": final_reports / "impl_1_full_util_routed.rpt",
        "timing_rpt": first_glob(
            final_reports, "impl_1_*timing_summary_routed.rpt"
        ),
        "power_rpt": final_reports / "impl_1_power_routed.rpt",
        "cosim_rpt": final_reports / "hls_cosim.rpt",
        # Relocated by the cosim_implementation job's after_script before it
        # deletes vitis_workspace/system_link/_x/, which is where Vivado
        # actually writes this log.
        "impl_runme_log": final_reports / "impl_1_runme.log",
        "hls_compile_rpt": final_reports / "hls_compile.rpt",
        "model_info": model_dir / "model_info.json",
        "pynq_driver": export_dir / "axi_stream_driver.py",
        "bit_file": export_dir / "system.bit",
        "hwh_file": export_dir / "system.hwh",
        # Stage 4 (HIL) validates and consumes these directly from
        # ci_artifacts/<model>/ - see ci/hil_handoff.py and
        # finalize_hil_export() in ci/implement_stage.py, which is what actually
        # assembles this self-contained export/ directory.
        "hil_manifest": export_dir / "hil_manifest.json",
        "tb_input_features": export_dir / "tb_input_features.dat",
        "tb_output_predictions": export_dir / "tb_output_predictions.dat",
    }


def main() -> int:
    """Collect completed model runs and write ``model_comparison.json``."""
    base = Path("results")
    model_dirs = sorted(
        entry
        for entry in base.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
    ) if base.exists() else []

    rows: list[dict[str, str]] = []
    for model_dir in model_dirs:
        model_name = model_dir.name
        metrics: dict[str, str] = {"model": model_name}
        paths = report_paths(model_dir)

        util_rpt = paths["util_rpt"]
        timing_rpt = paths["timing_rpt"]
        power_rpt = paths["power_rpt"]
        cosim_rpt = paths["cosim_rpt"]
        impl_runme_log = paths["impl_runme_log"]
        hls_compile_rpt = paths["hls_compile_rpt"]
        model_info = paths["model_info"]

        if not (
            util_rpt
            and util_rpt.exists()
            and timing_rpt
            and timing_rpt.exists()
        ):
            continue

        update_if_present(metrics, util_rpt, parse_utilization)
        update_if_present(metrics, timing_rpt, parse_timing_summary)
        update_if_present(metrics, power_rpt, parse_power_summary)
        update_if_present(metrics, impl_runme_log, parse_impl_elapsed)
        update_if_present(metrics, model_info, parse_model_info)
        update_if_present(metrics, hls_compile_rpt, parse_hls_compile_report)
        update_if_present(metrics, cosim_rpt, parse_rtl_cosim)

        if "wns_ns" in metrics:
            metrics["timing_met"] = is_timing_met(metrics["wns_ns"])

        artifacts_root = Path("ci_artifacts") / model_name
        artifacts_root.mkdir(parents=True, exist_ok=True)

        def stage_report(path: Path | None) -> str:
            """Copy a report into the CI artifacts directory when it exists."""
            if not path or not path.exists():
                return "N/A"
            destination = artifacts_root / path.name
            if destination != path:
                shutil.copy2(path, destination)
            return str(path)

        def stage_many(paths: list[Path | None]) -> list[str]:
            """Copy many artifacts into the CI artifacts directory."""
            staged = []
            seen = set()
            for path in paths:
                if not path or not path.exists():
                    continue
                destination = artifacts_root / path.name
                if destination != path:
                    shutil.copy2(path, destination)
                src_str = str(path)
                if src_str not in seen:
                    staged.append(src_str)
                    seen.add(src_str)
            return staged

        sources = {
            "util_rpt": stage_report(util_rpt),
            "timing_rpt": stage_report(timing_rpt),
            "power_rpt": stage_report(power_rpt),
            "cosim_rpt": stage_report(cosim_rpt),
            "impl_runme_log": stage_report(impl_runme_log),
            "hls_compile_rpt": stage_report(hls_compile_rpt),
            "model_info": stage_report(model_info),
            "pynq_drivers": stage_many([paths["pynq_driver"]]),
            "bit_files": stage_many([paths["bit_file"]]),
            "hwh_files": stage_many([paths["hwh_file"]]),
            "hil_manifest_files": stage_many([paths["hil_manifest"]]),
            "hil_test_vector_files": stage_many(
                [paths["tb_input_features"], paths["tb_output_predictions"]]
            ),
        }

        rows.append({**metrics, **sources})

    json_path = Path("ci_artifacts/model_comparison.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)

    if not model_dirs:
        print(
            "ERROR: No model directories found under results/ after all model "
            "chains became terminal. Wrote empty comparison JSON."
        )
    elif not rows:
        print(
            "ERROR: No completed model runs found after all model chains became "
            "terminal. Wrote empty comparison JSON."
        )

    print(f"Wrote {json_path}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
