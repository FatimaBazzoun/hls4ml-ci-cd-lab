#!/usr/bin/env python3
"""Board-side hardware-in-the-loop benchmark for one model on the ZCU102.

Runs under the board's own Python (PYNQ), invoked by ``ci/hil_run.py`` over
SSH. Loads the model-specific ``axi_stream_driver.py`` (never
``pynq_driver.py`` - the upstream issue text names the wrong file; see
``upstream-hls4ml/hls4ml/templates/vitis_unified/zcu102/python_drivers/
axi_stream_driver.py.hls4ml`` for the template this repository's Stage 3
actually writes) and drives its verified ``NeuralNetworkOverlay.predict()``
contract:

    def predict(self, X, debug=False, profile=False, encode=None, decode=None):
        ...
        if profile:
            return self.output_buffer, exec_time, performance
        return self.output_buffer

``exec_time`` (when ``profile=True``) is measured inside
``HLS4ML_IP.transfer()`` with ``time.perf_counter()`` spanning: the DMA
input-transfer issue, accelerator execution, the DMA output transfer, and
the interrupt-driven wait for completion. It excludes: the host-side
``np.copyto`` buffer fill, the batch-size register write, the control
register ("ap_start") write, and any ``decode`` callback - all of which run
outside that timed region in the driver. That is the "latency" this module
reports; see ``LATENCY_TIMING_DEFINITION`` below for the exact wording
embedded in every result.

Every phase below is a small, independently-testable function that accepts
an injected ``predict_fn``/clock so ``tests/test_hil_bench.py`` can exercise
the statistics, correctness, and pixel-throughput logic without PYNQ, a
board, or real wall-clock timing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

SCHEMA_VERSION = 1

LATENCY_TIMING_DEFINITION = (
    "axi_stream_driver.py HLS4ML_IP.transfer(): time.perf_counter() span from "
    "issuing the DMA input transfer through accelerator execution and the DMA "
    "output transfer to the s2mm interrupt firing. Excludes host-side "
    "np.copyto buffer fill, batch-size register write, ap_start register "
    "write, and any decode() callback."
)


class HilBenchError(Exception):
    """Base class for classifiable per-model HIL benchmark failures."""

    status = "fail_inference"


class DriverImportError(HilBenchError):
    status = "fail_driver_import"


class OverlayLoadError(HilBenchError):
    status = "fail_overlay_load"


class OutputValidationError(HilBenchError):
    status = "fail_output_validation"


class InferenceError(HilBenchError):
    status = "fail_inference"


# --- Driver / data loading ---------------------------------------------------


def load_driver(driver_path: str):
    """Load a generated PYNQ driver module from a file path.

    Args:
        driver_path: Path to ``axi_stream_driver.py``.

    Returns:
        Imported Python module object.

    Raises:
        DriverImportError: If the module cannot be loaded/imported.
    """
    try:
        spec = importlib.util.spec_from_file_location("axi_stream_driver", driver_path)
        if spec is None or spec.loader is None:
            raise DriverImportError(f"Failed to load driver spec from {driver_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except DriverImportError:
        raise
    except Exception as exc:  # noqa: BLE001 - reclassified for the caller
        raise DriverImportError(f"Failed to import {driver_path}: {exc}") from exc
    return module


def ensure_hwh_for_bit(bit_path: str, hwh_path: str | None) -> None:
    """Place the HWH file next to its bitstream when PYNQ needs that layout."""
    if not hwh_path:
        return
    bit = Path(bit_path).resolve()
    source_hwh = Path(hwh_path).resolve()
    target_hwh = bit.with_suffix(".hwh")
    if source_hwh == target_hwh:
        return
    if target_hwh.exists():
        return
    shutil.copyfile(source_hwh, target_hwh)


def load_testbench_arrays(inputs_path: str, expected_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load the Stage 3 ``tb_input_features.dat``/``tb_output_predictions.dat`` pair."""
    x_all = np.loadtxt(inputs_path, ndmin=2)
    y_all = np.loadtxt(expected_path, ndmin=2)
    return x_all, y_all


# --- Phase B: correctness ----------------------------------------------------


def validate_correctness(y_hw: np.ndarray, y_expected: np.ndarray) -> dict:
    """Compare board output to the software reference, per Issue 5 section 7B.

    Requires exact shape equality (no broadcasting), rejects non-finite
    board output, and computes MAE/MSE/max-abs-error in float64 regardless
    of the arrays' original dtypes - so integer/float32 rounding in either
    input cannot corrupt the error statistics.

    Raises:
        OutputValidationError: On shape mismatch or non-finite output.
    """
    y_hw = np.asarray(y_hw)
    y_expected = np.asarray(y_expected)
    expected_dtype = str(y_expected.dtype)
    actual_dtype = str(y_hw.dtype)
    expected_shape = list(y_expected.shape)
    actual_shape = list(y_hw.shape)

    if actual_shape != expected_shape:
        raise OutputValidationError(
            f"Board output shape {actual_shape} does not exactly match the "
            f"expected shape {expected_shape}; refusing to broadcast."
        )

    finite_outputs = bool(np.isfinite(y_hw).all())
    if not finite_outputs:
        raise OutputValidationError("Board output contains NaN/Inf values.")

    y_hw64 = y_hw.astype(np.float64)
    y_expected64 = y_expected.astype(np.float64)
    diff = y_hw64 - y_expected64

    return {
        "sample_count": int(y_expected.shape[0]),
        "mae": float(np.mean(np.abs(diff))),
        "mse": float(np.mean(diff * diff)),
        "max_abs_error": float(np.max(np.abs(diff))),
        "expected_shape": expected_shape,
        "actual_shape": actual_shape,
        "expected_dtype": expected_dtype,
        "actual_dtype": actual_dtype,
        "comparison_dtype": "float64",
        "finite_outputs": finite_outputs,
    }


# --- Phase C/D: warmup + latency --------------------------------------------

PredictFn = Callable[..., tuple]


def run_warmup(predict_fn: PredictFn, x_one: np.ndarray, iterations: int) -> None:
    """Run untimed warm-up inferences; results are intentionally discarded."""
    for _ in range(iterations):
        predict_fn(x_one, profile=False)


def run_latency_benchmark(
    predict_fn: PredictFn,
    x_one: np.ndarray,
    *,
    warmup_iterations: int,
    measured_iterations: int,
) -> dict:
    """Measure single-sample (batch_size=1) latency over repeated calls.

    ``predict_fn`` must return ``(output, exec_time_seconds, performance)``
    when called with ``profile=True`` - the same 3-tuple
    ``NeuralNetworkOverlay.predict(..., profile=True)`` returns. Warm-up
    iterations run first and are excluded from every statistic below.
    """
    run_warmup(predict_fn, x_one, warmup_iterations)

    samples_s: list[float] = []
    for _ in range(measured_iterations):
        _, exec_time_s, _ = predict_fn(x_one, profile=True)
        samples_s.append(float(exec_time_s))

    samples_us = np.asarray(samples_s, dtype=np.float64) * 1e6
    return {
        "unit": "us",
        "timing_definition": LATENCY_TIMING_DEFINITION,
        "batch_size": 1,
        "warmup_iterations": warmup_iterations,
        "measured_iterations": measured_iterations,
        "mean": float(np.mean(samples_us)),
        "median": float(np.median(samples_us)),
        "p95": float(np.percentile(samples_us, 95)),
        "min": float(np.min(samples_us)),
        "max": float(np.max(samples_us)),
        "stddev": float(np.std(samples_us, ddof=0)),
    }


# --- Phase E: sustained throughput -------------------------------------------


def run_throughput_benchmark(
    predict_fn: PredictFn,
    x_one: np.ndarray,
    *,
    duration_s: float,
    clock: Callable[[], float] = time.perf_counter,
    marker: Callable[[int, str], None] | None = None,
) -> dict:
    """Run repeated batch-size-1 inference for at least ``duration_s`` seconds.

    Unlike timing a single full-dataset call, this loops real inference
    calls and measures wall time with ``clock`` (an injectable monotonic
    timer - tests pass a deterministic fake), so ``observed_duration_s`` can
    exceed ``requested_duration_s`` by up to one inference's worth of time.
    """
    start = clock()
    iterations = 0
    while (clock() - start) < duration_s:
        if marker is not None:
            marker(iterations, "start")
        predict_fn(x_one, profile=False)
        if marker is not None:
            marker(iterations, "end")
        iterations += 1
    observed_duration_s = clock() - start
    samples_processed = iterations * 1

    return {
        "requested_duration_s": duration_s,
        "observed_duration_s": observed_duration_s,
        "batch_size": 1,
        "iterations": iterations,
        "samples_processed": samples_processed,
        "samples_per_second": (
            samples_processed / observed_duration_s if observed_duration_s > 0 else None
        ),
    }


# --- Pixel-throughput semantics ----------------------------------------------


def pixel_geometry_from_model_input_shape(model_input_shape: list | None) -> int | None:
    """Return pixels-per-image (H*W, channels excluded) or None if not image-shaped.

    Never guesses dimensions: only a Keras ``model.input_shape`` with a
    spatial rank (batch, H, W) or (batch, H, W, C) - as recorded in
    ``model_info.json`` by ``ci/model_metadata.py`` - counts as image-shaped.
    A plain (batch, features) dense input yields ``None``.
    """
    if not model_input_shape or not isinstance(model_input_shape, list):
        return None
    dims = [d for d in model_input_shape]
    if len(dims) not in (3, 4):
        return None
    height, width = dims[1], dims[2]
    if not isinstance(height, int) or not isinstance(width, int):
        return None
    return height * width


def pixels_per_image_from_manifest(manifest: dict) -> int:
    """Return the explicit input-elements-per-inference pixel count."""
    if manifest.get("pixel_semantics") != "input_elements_per_inference":
        raise ValueError(
            "pixel_semantics must be 'input_elements_per_inference'"
        )
    value = manifest.get("pixels_per_image")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("pixels_per_image must be a positive integer")
    return value


def compute_pixel_metrics(
    samples_per_second: float | None,
    input_elements_per_sample: int,
    pixels_per_image: int | None,
) -> dict:
    """Build the throughput block's pixel/input-element fields."""
    inferences_per_second = samples_per_second
    pixels_per_second = None
    if pixels_per_image is not None and inferences_per_second is not None:
        pixels_per_second = inferences_per_second * pixels_per_image
    input_elements_per_second = None
    if inferences_per_second is not None:
        input_elements_per_second = inferences_per_second * input_elements_per_sample
    return {
        "inferences_per_second": inferences_per_second,
        "pixels_per_image": pixels_per_image,
        "pixels_per_second": pixels_per_second,
        "pixels_channels_excluded": (
            pixels_per_image is not None
            and pixels_per_image != input_elements_per_sample
        ),
        "input_elements_per_sample": input_elements_per_sample,
        "input_elements_per_second": input_elements_per_second,
    }


def compute_energy_efficiency(pixels_per_second: float | None, power: dict) -> dict:
    """Compute pixels/s/W, distinguishing total vs. subset rail coverage.

    Never divides by zero (returns ``None`` instead of infinity), and never
    labels a subset-rail measurement as total-board efficiency.
    """
    if power.get("status") != "measured" or pixels_per_second is None:
        return {"pixels_per_second_per_watt": None, "status": "unavailable"}

    coverage = power.get("coverage")
    active_mean_w = power.get("active_mean_w")
    dynamic_mean_w = power.get("dynamic_mean_w")

    def _safe_div(numerator, denominator):
        if denominator is None or denominator <= 0:
            return None
        return numerator / denominator

    total_efficiency = _safe_div(pixels_per_second, active_mean_w)
    accepted_denominator = coverage == "total" or power.get("accepted_for_efficiency") is True
    result = {
        "status": "measured",
        "coverage": coverage,
        "pixels_per_second_per_watt": total_efficiency if accepted_denominator else None,
        "pixels_per_second_per_dynamic_watt": _safe_div(pixels_per_second, dynamic_mean_w),
    }
    if not accepted_denominator:
        result["pixels_per_second_per_watt_subset_rails"] = total_efficiency
        result["note"] = (
            "Coverage is 'subset', not confirmed total-board power; "
            "pixels_per_second_per_watt is intentionally null. See "
            "pixels_per_second_per_watt_subset_rails."
        )
    return result


def attach_power_provenance(power_summary: dict, provider_provenance: dict) -> dict:
    """Attach sensor provenance without overwriting measurement status.

    Provider discovery uses statuses such as ``ok``/``permission_denied``;
    the outer power status describes whether benchmark samples were actually
    measured. Keeping them at different levels prevents a successful sensor
    probe from changing ``measured`` into the semantically different ``ok``.
    """
    result = dict(power_summary)
    result["coverage"] = provider_provenance.get("coverage")
    result["provenance"] = dict(provider_provenance)
    if (
        result.get("status") == "measured"
        and provider_provenance.get("provider") == "generic_linux_hwmon_fallback"
    ):
        result["status"] = "measured_diagnostic_fallback"
        result["accepted_for_efficiency"] = False
        result["note"] = (
            "Generic hwmon is a diagnostic fallback. Primary ZCU102 power and "
            "efficiency require the synchronized vendored CERN harness backend."
        )
    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for a board-side benchmark run."""
    parser = argparse.ArgumentParser(description="Run HIL benchmark on PYNQ/ZCU102.")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--bit", required=True, help="Path to system.bit")
    parser.add_argument("--hwh", default=None, help="Path to system.hwh")
    parser.add_argument("--driver", required=True, help="Path to axi_stream_driver.py")
    parser.add_argument("--manifest", required=True, help="Path to hil_manifest.json")
    parser.add_argument("--inputs", required=True, help="Path to tb_input_features.dat")
    parser.add_argument("--expected", required=True, help="Path to tb_output_predictions.dat")
    parser.add_argument("--model-info", default=None, help="Path to model_info.json (optional)")
    parser.add_argument("--output", required=True, help="Path to write hil_results_<model>.json")
    parser.add_argument("--board-id", default=None)
    parser.add_argument("--remote-user", default=None)
    parser.add_argument("--pipeline-id", default=None)
    parser.add_argument("--commit-sha", default=None)
    parser.add_argument("--warmup-iterations", type=int, default=10)
    parser.add_argument("--latency-iterations", type=int, default=100)
    parser.add_argument("--throughput-duration-s", type=float, default=10.0)
    parser.add_argument("--idle-window-s", type=float, default=5.0)
    parser.add_argument("--power-interval-s", type=float, default=0.5)
    parser.add_argument(
        "--power-coverage",
        choices=("subset", "total"),
        default=None,
        help="Operator-confirmed coverage; defaults to conservative subset coverage",
    )
    return parser.parse_args()


def validate_benchmark_config(args: argparse.Namespace) -> None:
    """Reject invalid iteration counts and durations before board execution."""
    constraints = (
        ("latency_iterations", args.latency_iterations, lambda value: value > 0, "> 0"),
        ("warmup_iterations", args.warmup_iterations, lambda value: value >= 0, ">= 0"),
        ("throughput_duration_s", args.throughput_duration_s, lambda value: value > 0, "> 0"),
        ("power_interval_s", args.power_interval_s, lambda value: value > 0, "> 0"),
        ("idle_window_s", args.idle_window_s, lambda value: value > 0, "> 0"),
    )
    for field, value, predicate, requirement in constraints:
        if not predicate(value):
            option = "--" + field.replace("_", "-")
            raise ValueError(f"{option} must be {requirement}; got {value!r}.")


def _pynq_version() -> str | None:
    try:
        import pynq  # noqa: PLC0415

        return str(getattr(pynq, "__version__", "unknown"))
    except Exception:  # noqa: BLE001
        return None


def _write_result(output_path: Path, result: dict) -> None:
    """Write the per-model JSON atomically (temp file + rename)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(output_path)


def _import_sibling(name: str):
    """Import a HIL helper module whether running in-repo or copied to a board.

    ``ci/hil_run.py`` scp's this file's siblings (``hil_power.py``,
    ``hil_harness.py``) into the same flat remote directory - no ``ci``
    package exists there, so ``import <name>`` resolves via the script's own
    directory on ``sys.path[0]``. Inside this repository/tests, the package
    form resolves first instead.
    """
    try:
        module = __import__(f"ci.{name}", fromlist=[name])
    except ImportError:
        module = __import__(name)
    return module


def build_skeleton_result(model: str, args: argparse.Namespace) -> dict:
    hil_harness = _import_sibling("hil_harness")

    return {
        "schema_version": SCHEMA_VERSION,
        "model": model,
        "hil_status": "fail_inference",
        "board": {
            "platform": "zcu102",
            "board_id": args.board_id,
            "remote_user": args.remote_user,
            "pynq_version": _pynq_version(),
            "privilege_escalation_used": False,
        },
        "correctness": None,
        "latency": None,
        "throughput": None,
        "power": {"status": "unavailable"},
        "energy_efficiency": {"pixels_per_second_per_watt": None, "status": "unavailable"},
        "provenance": {
            "pipeline_id": args.pipeline_id,
            "commit_sha": args.commit_sha,
            "hls4ml_commit": None,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "harness": hil_harness.provenance().as_dict(),
        },
    }


def main() -> int:
    """Run the full HIL benchmark for one model and write its result JSON."""
    # Imported lazily so unit tests can import this module's pure functions
    # (validate_correctness, run_latency_benchmark, ...) without pynq/hwmon
    # present, and so the CI-runner side of the codebase never needs them.
    hil_power = _import_sibling("hil_power")

    args = parse_args()
    validate_benchmark_config(args)
    output_path = Path(args.output)
    result = build_skeleton_result(args.model, args)

    try:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        result["provenance"]["hls4ml_commit"] = manifest.get("hls4ml_commit")
        manifest_dtype = manifest.get("dtype")
        if manifest_dtype != "float32":
            # hls4ml_build.py's write_hil_manifest() only ever writes
            # "float32" today (this pipeline always converts with
            # input_type="float"/output_type="float"); a different value
            # would mean a fixed-point design this driver's encode/decode
            # hooks were never wired up for - fail clearly rather than
            # silently mis-encode the input buffer.
            raise OverlayLoadError(
                f"Unsupported manifest dtype {manifest_dtype!r}; only "
                "float32 AXI payloads are supported."
            )
        dtype = np.float32

        ensure_hwh_for_bit(args.bit, args.hwh)
        driver = load_driver(args.driver)

        x_all, y_all = load_testbench_arrays(args.inputs, args.expected)

        try:
            nn_full = driver.NeuralNetworkOverlay(args.bit, x_all.shape, y_all.shape, dtype=dtype)
        except Exception as exc:  # noqa: BLE001
            raise OverlayLoadError(f"Failed to load overlay (full batch): {exc}") from exc

        try:
            y_hw, _, _ = nn_full.predict(x_all, profile=True)
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(f"Full-batch inference failed: {exc}") from exc

        result["correctness"] = validate_correctness(y_hw, y_all)

        single_x_shape = (1,) + x_all.shape[1:]
        single_y_shape = (1,) + y_all.shape[1:]
        try:
            nn_single = driver.NeuralNetworkOverlay(
                args.bit, single_x_shape, single_y_shape, dtype=dtype
            )
        except Exception as exc:  # noqa: BLE001
            raise OverlayLoadError(f"Failed to load overlay (batch=1): {exc}") from exc

        x_one = x_all[:1]

        def predict_fn(x, profile=False):
            return nn_single.predict(x, profile=profile)

        try:
            result["latency"] = run_latency_benchmark(
                predict_fn,
                x_one,
                warmup_iterations=args.warmup_iterations,
                measured_iterations=args.latency_iterations,
            )
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(f"Latency benchmark failed: {exc}") from exc

        try:
            hil_harness = _import_sibling("hil_harness")
            runtime_dir = Path(__file__).resolve().parent / "cern_harness"

            def throughput_with_markers(marker):
                return run_throughput_benchmark(
                    predict_fn,
                    x_one,
                    duration_s=args.throughput_duration_s,
                    marker=marker,
                )

            result["throughput"], power_summary = hil_harness.measure_synchronized_power(
                runtime_dir,
                idle_window_s=args.idle_window_s,
                throughput_runner=throughput_with_markers,
            )
        except hil_harness.CernPowerError as exc:
            # Power is optional for job survival. Retain the pre-existing generic
            # hwmon implementation only as an explicitly diagnostic fallback.
            print(
                f"WARNING: CERN synchronized power unavailable: {exc}",
                file=sys.stderr,
            )
            power_provider = hil_power.select_power_provider(args.power_coverage)
            idle_samples: list[float] = []
            if power_provider.discover():
                idle_sampler = hil_power.PowerSampler(power_provider, args.power_interval_s)
                idle_sampler.start()
                time.sleep(args.idle_window_s)
                idle_samples = idle_sampler.stop()
            active_sampler = hil_power.PowerSampler(power_provider, args.power_interval_s)
            active_sampler.start()
            try:
                result["throughput"] = run_throughput_benchmark(
                    predict_fn, x_one, duration_s=args.throughput_duration_s
                )
            finally:
                active_samples = active_sampler.stop()
            power_summary = hil_power.summarize_power(idle_samples, active_samples)
            power_summary = attach_power_provenance(
                power_summary, power_provider.provenance()
            )
            power_summary["primary_provider_error"] = str(exc)
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(f"Sustained throughput benchmark failed: {exc}") from exc
        result["power"] = power_summary

        pixels_per_image = pixels_per_image_from_manifest(manifest)
        pixel_metrics = compute_pixel_metrics(
            result["throughput"]["samples_per_second"],
            int(np.prod(x_all.shape[1:])),
            pixels_per_image,
        )
        result["throughput"].update(pixel_metrics)

        result["energy_efficiency"] = compute_energy_efficiency(
            pixel_metrics["pixels_per_second"], power_summary
        )

        result["hil_status"] = "pass"
    except HilBenchError as exc:
        result["hil_status"] = exc.status
        result["fail_reason"] = str(exc)
        result["hil_reason"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        result["hil_status"] = "fail_inference"
        result["fail_reason"] = f"Unclassified failure: {exc}"
        result["hil_reason"] = result["fail_reason"]

    _write_result(output_path, result)
    print(json.dumps({"model": args.model, "hil_status": result["hil_status"]}))
    return 0 if result["hil_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
