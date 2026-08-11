#!/usr/bin/env python3
"""CI-side ZCU102 orchestration: validate, transfer, benchmark, merge, cleanup.

Runs on the GitLab runner (system Python, no conda env - see
``generate_child_pipeline.py``'s ``hil_run`` job), never on the board. For
each model already staged by ``compare_models`` into ``ci_artifacts/<model>/``
this:

1. validates the Stage 3 ``export/`` handoff (``ci/hil_handoff.py``);
2. if incomplete, writes a ``hil_status: "skipped"`` result and moves on;
3. otherwise transfers the handoff + board-side scripts over SSH
   (``ci/hil_ssh.py``), runs ``ci/hil_bench.py`` on the board as a plain
   (non-root) user, and retrieves its per-model result JSON;
4. persists ``ci_artifacts/hil/hil_results_<model>.json`` as soon as it is
   available and continues to the next model;
5. merges every per-model result into ``ci_artifacts/hil/hil_results.json``.

Deliberately never touches ``ci_artifacts/model_comparison.json``: Stage 4
produces HIL results, it does not aggregate them into the final comparison
(that is Stage 5's job - see the README's Stage 4/5 boundary note).

A single unreachable-board/auth failure aborts the remaining *unstarted*
models (each gets a ``fail_infrastructure`` result) rather than hanging or
retrying indefinitely; already-completed per-model results are untouched.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path

try:
    from ci import hil_harness, hil_ssh
    from ci.hil_handoff import validate_handoff
except ImportError:
    # GitLab executes this file as ``python3 ci/hil_run.py``. In that mode
    # sys.path[0] is ci/ rather than the repository root, so import siblings
    # directly. Package imports remain preferable for tests and -m usage.
    import hil_harness
    import hil_ssh
    from hil_handoff import validate_handoff

BOARD_SIDE_SCRIPTS = ("hil_bench.py", "hil_power.py", "hil_harness.py")
SCHEMA_VERSION = 1
REQUIRED_RESULT_FIELDS = (
    "schema_version",
    "model",
    "hil_status",
    "board",
    "correctness",
    "latency",
    "throughput",
    "power",
    "energy_efficiency",
    "provenance",
)


class InfrastructureFailure(Exception):
    """A board/connection-level failure that should stop processing further models."""


@dataclass(frozen=True)
class BenchmarkConfig:
    remote_python: str
    remote_base: str
    warmup_iterations: int
    latency_iterations: int
    throughput_duration_s: float
    idle_window_s: float
    power_interval_s: float
    power_coverage: str | None


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    return float(value) if value else default


def parse_benchmark_config() -> BenchmarkConfig:
    """Parse all operator-controlled benchmark settings before remote work."""
    warmup = _env_int("HIL_WARMUP_ITERATIONS", 10)
    latency = _env_int("HIL_LATENCY_ITERATIONS", 100)
    throughput = _env_float("HIL_THROUGHPUT_DURATION_S", 10.0)
    idle = _env_float("HIL_IDLE_WINDOW_S", 5.0)
    interval = _env_float("HIL_POWER_INTERVAL_S", 0.5)
    coverage = os.environ.get("HIL_POWER_COVERAGE_OVERRIDE", "").strip().lower() or None
    constraints = (
        ("HIL_WARMUP_ITERATIONS", warmup, warmup >= 0, ">= 0"),
        ("HIL_LATENCY_ITERATIONS", latency, latency > 0, "> 0"),
        ("HIL_THROUGHPUT_DURATION_S", throughput, math.isfinite(throughput) and throughput > 0, "finite and > 0"),
        ("HIL_IDLE_WINDOW_S", idle, math.isfinite(idle) and idle > 0, "finite and > 0"),
        ("HIL_POWER_INTERVAL_S", interval, math.isfinite(interval) and interval > 0, "finite and > 0"),
    )
    for name, value, valid, requirement in constraints:
        if not valid:
            raise ValueError(f"{name} must be {requirement}; got {value!r}.")
    if coverage not in (None, "subset", "total"):
        raise ValueError(
            "HIL_POWER_COVERAGE_OVERRIDE must be empty, 'subset', or 'total'; "
            f"got {coverage!r}."
        )
    return BenchmarkConfig(
        remote_python=os.environ.get("ZCU102_REMOTE_PYTHON", "").strip() or "python3",
        remote_base=os.environ.get("ZCU102_REMOTE_BASE", "").strip() or "hls4ml_hil",
        warmup_iterations=warmup,
        latency_iterations=latency,
        throughput_duration_s=throughput,
        idle_window_s=idle,
        power_interval_s=interval,
        power_coverage=coverage,
    )


def skeleton_result(model: str, hil_status: str, **extra) -> dict:
    result = {
        "schema_version": SCHEMA_VERSION,
        "model": model,
        "hil_status": hil_status,
        "board": {
            "platform": "zcu102",
            "board_id": os.environ.get("ZCU102_BOARD_ID"),
            "remote_user": os.environ.get("ZCU102_USER"),
            "pynq_version": None,
            "privilege_escalation_used": False,
        },
        "correctness": None,
        "latency": None,
        "throughput": None,
        "power": {"status": "unavailable"},
        "energy_efficiency": {"pixels_per_second_per_watt": None, "status": "unavailable"},
        "provenance": {
            "pipeline_id": os.environ.get("CI_PIPELINE_ID"),
            "commit_sha": os.environ.get("CI_COMMIT_SHA"),
            "hls4ml_commit": None,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }
    result.update(extra)
    if hil_status != "pass":
        reason = result.get("hil_reason") or result.get("fail_reason") or result.get("skip_reason")
        result["hil_reason"] = reason or "unspecified_hil_failure"
    return result


def write_per_model_result(hil_dir: Path, model: str, result: dict) -> Path:
    """Persist one model's result atomically (temp file + rename)."""
    hil_dir.mkdir(parents=True, exist_ok=True)
    path = hil_dir / f"hil_results_{model}.json"
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return path


def board_credentials_configured() -> bool:
    """Whether enough CI variables are set to even attempt board access.

    A run without these values records HIL as skipped and exits nonzero so the
    generated allow-failure job is visibly yellow rather than falsely green.
    """
    required = ("ZCU102_HOST", "ZCU102_USER", "ZCU102_SSH_KEY")
    return all(os.environ.get(name) for name in required)


def validate_remote_result(result: object, expected_model: str) -> dict:
    """Validate the identity and top-level completeness of a board result."""
    if not isinstance(result, dict):
        raise ValueError("Board-side HIL result must be a JSON object.")
    if result.get("model") != expected_model:
        raise ValueError(
            "Board-side HIL result model mismatch: "
            f"expected {expected_model!r}, got {result.get('model')!r}."
        )
    missing = [field for field in REQUIRED_RESULT_FIELDS if field not in result]
    if missing:
        raise ValueError(
            "Board-side HIL result is missing required fields: " + ", ".join(missing)
        )
    if result["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            "Board-side HIL result schema mismatch: "
            f"expected {SCHEMA_VERSION}, got {result['schema_version']!r}."
        )
    status = result["hil_status"]
    if not isinstance(status, str) or not status:
        raise ValueError("Board-side HIL result hil_status must be a non-empty string.")
    if status == "pass":
        required_nested = {
            "correctness": ("mae", "mse"),
            "latency": ("unit", "mean", "p95", "measured_iterations"),
            "throughput": (
                "observed_duration_s",
                "inferences_per_second",
                "pixels_per_second",
            ),
            "power": ("status",),
            "energy_efficiency": ("status", "pixels_per_second_per_watt"),
        }
        for section, fields in required_nested.items():
            value = result.get(section)
            if not isinstance(value, dict):
                raise ValueError(
                    f"Passing board-side HIL result {section!r} must be a JSON object."
                )
            nested_missing = [field for field in fields if field not in value]
            if nested_missing:
                raise ValueError(
                    f"Passing board-side HIL result {section!r} is missing required "
                    f"fields: {', '.join(nested_missing)}"
                )
        if result["latency"]["unit"] != "us":
            raise ValueError(
                "Passing board-side HIL result latency.unit must be 'us'; got "
                f"{result['latency']['unit']!r}."
            )
    else:
        reason = result.get("hil_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                "Non-passing board-side HIL result must contain a non-empty hil_reason."
            )
    return result


def run_remote_benchmark(
    cfg: hil_ssh.SSHConfig,
    *,
    remote_dir: str,
    model_dir: Path,
    model: str,
    remote_python: str,
    benchmark_config: BenchmarkConfig,
    hil_dir: Path,
) -> dict:
    """Transfer one model's handoff, run the board benchmark, retrieve its JSON.

    Raises:
        InfrastructureFailure: if the SSH connection itself fails (exit 255),
            as opposed to the remote benchmark script failing on its own.
    """
    ci_root = Path(__file__).resolve().parent
    harness_payload = hil_harness.runtime_payload()

    mkdir_result = hil_ssh.run(cfg.ssh_argv(["mkdir", "-p", remote_dir]), check=False)
    if mkdir_result.returncode == 255:
        raise InfrastructureFailure(
            f"SSH connection failed while creating {remote_dir}: {mkdir_result.stderr.strip()}"
        )
    if mkdir_result.returncode != 0:
        raise RuntimeError(f"Failed to create remote directory: {mkdir_result.stderr.strip()}")

    harness_remote_dir = hil_ssh.remote_path_join(remote_dir, "cern_harness")
    harness_mkdir_result = hil_ssh.run(
        cfg.ssh_argv(["mkdir", "-p", harness_remote_dir]), check=False
    )
    if harness_mkdir_result.returncode == 255:
        raise InfrastructureFailure(
            "SSH connection failed while creating the CERN harness runtime "
            f"directory: {harness_mkdir_result.stderr.strip()}"
        )
    if harness_mkdir_result.returncode != 0:
        raise RuntimeError(
            "Failed to create CERN harness runtime directory: "
            f"{harness_mkdir_result.stderr.strip()}"
        )

    handoff_files = [
        model_dir / "system.bit",
        model_dir / "system.hwh",
        model_dir / "axi_stream_driver.py",
        model_dir / "hil_manifest.json",
        model_dir / "tb_input_features.dat",
        model_dir / "tb_output_predictions.dat",
    ]
    model_info = model_dir / "model_info.json"
    if model_info.exists():
        handoff_files.append(model_info)
    for script_name in BOARD_SIDE_SCRIPTS:
        handoff_files.append(ci_root / script_name)

    for local_file in handoff_files:
        scp_result = hil_ssh.run(cfg.scp_to_remote_argv(local_file, remote_dir), check=False)
        if scp_result.returncode == 255:
            raise InfrastructureFailure(
                f"SSH connection failed while transferring {local_file.name}: "
                f"{scp_result.stderr.strip()}"
            )
        if scp_result.returncode != 0:
            raise RuntimeError(
                f"Failed to transfer {local_file.name}: {scp_result.stderr.strip()}"
            )

    for payload_file in harness_payload:
        remote_parent = payload_file.remote_relative_path.rsplit("/", 1)[0]
        remote_destination_dir = hil_ssh.remote_path_join(remote_dir, remote_parent)
        scp_result = hil_ssh.run(
            cfg.scp_to_remote_argv(payload_file.source, remote_destination_dir),
            check=False,
        )
        if scp_result.returncode == 255:
            raise InfrastructureFailure(
                "SSH connection failed while transferring CERN harness file "
                f"{payload_file.source.name}: {scp_result.stderr.strip()}"
            )
        if scp_result.returncode != 0:
            raise RuntimeError(
                f"Failed to transfer CERN harness file {payload_file.source.name}: "
                f"{scp_result.stderr.strip()}"
            )

    remote_output = hil_ssh.remote_path_join(remote_dir, f"hil_results_{model}.json")
    benchmark_argv = [
        remote_python,
        hil_ssh.remote_path_join(remote_dir, "hil_bench.py"),
        "--model", model,
        "--bit", hil_ssh.remote_path_join(remote_dir, "system.bit"),
        "--hwh", hil_ssh.remote_path_join(remote_dir, "system.hwh"),
        "--driver", hil_ssh.remote_path_join(remote_dir, "axi_stream_driver.py"),
        "--manifest", hil_ssh.remote_path_join(remote_dir, "hil_manifest.json"),
        "--inputs", hil_ssh.remote_path_join(remote_dir, "tb_input_features.dat"),
        "--expected", hil_ssh.remote_path_join(remote_dir, "tb_output_predictions.dat"),
        "--output", remote_output,
        "--board-id", os.environ.get("ZCU102_BOARD_ID", ""),
        "--remote-user", cfg.user,
        "--pipeline-id", os.environ.get("CI_PIPELINE_ID", ""),
        "--commit-sha", os.environ.get("CI_COMMIT_SHA", ""),
        "--warmup-iterations", str(benchmark_config.warmup_iterations),
        "--latency-iterations", str(benchmark_config.latency_iterations),
        "--throughput-duration-s", str(benchmark_config.throughput_duration_s),
        "--idle-window-s", str(benchmark_config.idle_window_s),
        "--power-interval-s", str(benchmark_config.power_interval_s),
    ]
    if benchmark_config.power_coverage:
        benchmark_argv += ["--power-coverage", benchmark_config.power_coverage]
    if model_info.exists():
        benchmark_argv += ["--model-info", hil_ssh.remote_path_join(remote_dir, "model_info.json")]

    profiled_command = "source /etc/profile && " + shlex.join(
        ["env", "PYTHONPATH=/home/xilinx", *benchmark_argv]
    )
    remote_argv = ["bash", "-lc", profiled_command]

    run_result = hil_ssh.run(cfg.ssh_argv(remote_argv), check=False)
    print(run_result.stdout)
    if run_result.stderr:
        sys.stderr.write(run_result.stderr)
    if run_result.returncode == 255:
        raise InfrastructureFailure(
            f"SSH connection failed while running the benchmark: {run_result.stderr.strip()}"
        )

    local_result_path = hil_dir / f"hil_results_{model}.json.remote"
    fetch_result = hil_ssh.run(
        cfg.scp_from_remote_argv(remote_output, local_result_path), check=False
    )
    if fetch_result.returncode == 255:
        raise InfrastructureFailure(
            f"SSH connection failed while retrieving results: {fetch_result.stderr.strip()}"
        )
    if fetch_result.returncode != 0 or not local_result_path.exists():
        return skeleton_result(
            model,
            "fail_inference",
            fail_reason=(
                "Board-side benchmark did not produce a result file "
                f"(remote exit={run_result.returncode}); see job log."
            ),
        )

    try:
        result = validate_remote_result(
            json.loads(local_result_path.read_text(encoding="utf-8")), model
        )
        if run_result.returncode != 0 and result["hil_status"] == "pass":
            raise ValueError(
                "Board-side benchmark exited nonzero "
                f"({run_result.returncode}) but returned hil_status='pass'."
            )
        if result["hil_status"] != "pass":
            print(
                json.dumps(
                    {
                        "model": result.get("model"),
                        "hil_status": result.get("hil_status"),
                        "hil_reason": result.get("hil_reason"),
                        "fail_reason": result.get("fail_reason"),
                    }
                )
            )
    finally:
        local_result_path.unlink(missing_ok=True)
    return result


def cleanup_remote_dir(cfg: hil_ssh.SSHConfig, remote_dir: str) -> None:
    """Best-effort remote cleanup as a plain user (no sudo)."""
    try:
        hil_ssh.run(cfg.ssh_argv(["rm", "-rf", remote_dir]), check=False)
    except Exception as exc:  # noqa: BLE001 - cleanup must not hide the primary failure
        sys.stderr.write(f"WARNING: remote cleanup failed for {remote_dir}: {exc}\n")


def main() -> int:
    ci_artifacts = Path("ci_artifacts")
    hil_dir = ci_artifacts / "hil"
    hil_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = ci_artifacts / "model_comparison.json"
    rows = json.loads(comparison_path.read_text(encoding="utf-8"))
    models = [row["model"] for row in rows]

    results: list[dict] = []

    try:
        benchmark_config = parse_benchmark_config()
    except (TypeError, ValueError) as exc:
        reason = f"Invalid HIL benchmark configuration: {exc}"
        for model in models:
            result = skeleton_result(model, "fail_infrastructure", fail_reason=reason)
            write_per_model_result(hil_dir, model, result)
            results.append(result)
        (hil_dir / "hil_results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        print(f"ERROR: {reason}")
        return 1

    if not board_credentials_configured():
        print(
            "ZCU102_HOST/ZCU102_USER/ZCU102_SSH_KEY are not "
            "all set; skipping HIL for every selected model."
        )
        for model in models:
            result = skeleton_result(
                model, "skipped", skip_reason="board_not_configured"
            )
            write_per_model_result(hil_dir, model, result)
            results.append(result)
        (hil_dir / "hil_results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        return 1

    try:
        host = hil_ssh.validate_host(os.environ["ZCU102_HOST"])
        user = hil_ssh.validate_user(os.environ["ZCU102_USER"])
        board_id_env = os.environ.get("ZCU102_BOARD_ID", "").strip()
        if board_id_env:
            hil_ssh.validate_board_id(board_id_env)
        remote_base = hil_ssh.validate_remote_base(benchmark_config.remote_base)
        pipeline_id = hil_ssh.validate_numeric_id(
            os.environ.get("CI_PIPELINE_ID", "0") or "0", "CI_PIPELINE_ID"
        )
        job_id = hil_ssh.validate_numeric_id(
            os.environ.get("CI_JOB_ID", "0") or "0", "CI_JOB_ID"
        )
        credentials = hil_ssh.materialized_credentials(os.environ["ZCU102_SSH_KEY"])
        key_path = credentials.__enter__()
    except Exception as exc:  # noqa: BLE001 - invalid config is a global HIL failure
        infra_failure = (
            f"ZCU102 configuration/credentials invalid; HIL cannot run: {exc}"
        )
        print(f"ERROR: {infra_failure}")
        for model in models:
            result = skeleton_result(model, "fail_infrastructure", fail_reason=infra_failure)
            write_per_model_result(hil_dir, model, result)
            results.append(result)
        (hil_dir / "hil_results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        return 1

    remote_python = benchmark_config.remote_python
    infra_failure = None
    try:
        cfg = hil_ssh.SSHConfig(host, user, key_path)

        for model in models:
            if infra_failure is not None:
                result = skeleton_result(
                    model, "fail_infrastructure", fail_reason=infra_failure
                )
                write_per_model_result(hil_dir, model, result)
                results.append(result)
                continue

            hil_ssh.validate_model_name(model)
            model_dir = ci_artifacts / model
            try:
                validation = validate_handoff(model_dir, model)
            except Exception as exc:  # noqa: BLE001 - malformed handoff is model-local
                result = skeleton_result(
                    model,
                    "skipped",
                    skip_reason=f"invalid_stage3_handoff: {exc}",
                )
                write_per_model_result(hil_dir, model, result)
                results.append(result)
                print(f"Skipping {model}: {result['skip_reason']}")
                continue
            if not validation.ok:
                result = skeleton_result(
                    model,
                    "skipped",
                    skip_reason=validation.reason,
                    missing_files=validation.missing_files,
                )
                write_per_model_result(hil_dir, model, result)
                results.append(result)
                print(f"Skipping {model}: {validation.reason}")
                continue

            remote_dir = hil_ssh.remote_path_join(remote_base, pipeline_id, job_id, model)
            try:
                result = run_remote_benchmark(
                    cfg,
                    remote_dir=remote_dir,
                    model_dir=model_dir,
                    model=model,
                    remote_python=remote_python,
                    benchmark_config=benchmark_config,
                    hil_dir=hil_dir,
                )
            except InfrastructureFailure as exc:
                infra_failure = str(exc)
                result = skeleton_result(model, "fail_infrastructure", fail_reason=infra_failure)
            except Exception as exc:  # noqa: BLE001 - always classify, never crash the loop
                result = skeleton_result(model, "fail_inference", fail_reason=str(exc))
            finally:
                cleanup_remote_dir(cfg, remote_dir)

            write_per_model_result(hil_dir, model, result)
            results.append(result)
    finally:
        credentials.__exit__(None, None, None)

    merged_path = hil_dir / "hil_results.json"
    merged_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {merged_path} ({len(results)} model(s)).")

    all_passed = results and all(
        result.get("hil_status") == "pass" for result in results
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
