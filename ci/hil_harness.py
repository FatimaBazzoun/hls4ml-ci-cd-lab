#!/usr/bin/env python3
"""Stable adapter boundary for the vendored CERN ZCU102 harness.

The immutable upstream snapshot lives below
``vendor/edge-spaice-deployment-scripts/upstream``. This module deliberately
does not turn that script-oriented tree into a project package. This module
owns revision/hash verification, provenance, the explicit board-runtime
payload, native monitor lifecycle, CERN-compatible markers, and synchronized
analysis without taking over model or benchmark responsibilities.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HARNESS_PROJECT = "edge-spaice/deployment-scripts"
HARNESS_PROJECT_URL = "https://gitlab.cern.ch/edge-spaice/deployment-scripts"
HARNESS_PINNED_REVISION = "db976b86e6dc2378630db62958598e75aeab3acd"
VENDOR_DIRECTORY = "edge-spaice-deployment-scripts"

# Explicit allow-list: the repository may retain the recognizable CERN source
# snapshot, but the board receives only files needed by the synchronized power
# backend. The prebuilt ARM64 binary remains optional pending redistribution
# and binary-policy approval; the pinned source is the reproducible default.
_RUNTIME_FILES = (
    ("upstream/power_monitor_og.c", "cern_harness/power_monitor_og.c"),
    ("upstream/power_log_io.py", "cern_harness/power_log_io.py"),
    ("upstream/analyze_synced_power.py", "cern_harness/analyze_synced_power.py"),
    ("harness_provenance.json", "cern_harness/harness_provenance.json"),
)
_MONITOR_BINARY = ("upstream/power_monitor_og", "cern_harness/power_monitor_og")

# Documentary mirror of the pinned C expressions, not a second calculator.
CERN_RAIL_GROUPS = {
    "ps": [
        "VCCPSINTFP", "VCCINTLP", "VCCPSAUX", "VCCPSPLL", "VCCPSDDR",
        "VCCOPS", "VCCOPS3", "VCCPSDDRPLL",
    ],
    "pl": ["VCCINT", "VCCBRAM", "VCCAUX", "VCC1V2", "VCC3V3"],
    "mgt": ["MGTRAVCC", "MGTRAVTT", "MGTAVCC", "MGTAVTT", "VCC3V3"],
}


class HarnessError(RuntimeError):
    """Base class for classifiable vendored-harness failures."""


class HarnessUnavailableError(HarnessError):
    """The vendored harness or a required file is absent."""


class HarnessIntegrityError(HarnessError):
    """Vendored metadata, revision, or file content failed verification."""


@dataclass(frozen=True)
class RuntimePayloadFile:
    """One explicitly allowed local source and its board-relative destination."""

    source: Path
    remote_relative_path: str


@dataclass(frozen=True)
class HarnessProvenance:
    """Machine-readable identity/status embedded in every HIL result."""

    status: str
    revision: str | None
    detail: str | None = None
    project: str = HARNESS_PROJECT
    upstream_url: str = HARNESS_PROJECT_URL
    delivery: str = "vendored_snapshot"
    provider: str = "edge_spaice_deployment_scripts"
    integration_phase: str = "cern_monitor_and_synced_analyzer"
    redistribution_license_status: str = "approval_required_no_license_found"

    def as_dict(self) -> dict:
        return {
            "project": self.project,
            "upstream_url": self.upstream_url,
            "revision": self.revision,
            "delivery": self.delivery,
            "provider": self.provider,
            "status": self.status,
            "integration_phase": self.integration_phase,
            "redistribution_license_status": self.redistribution_license_status,
            "detail": self.detail,
        }


def repository_root() -> Path:
    """Return this repository root without depending on a developer path."""
    return Path(__file__).resolve().parents[1]


def vendor_root(repo_root: Path | None = None) -> Path:
    """Return the repository-relative root of the pinned CERN snapshot."""
    root = repo_root if repo_root is not None else repository_root()
    return root / "vendor" / VENDOR_DIRECTORY


def _load_json_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HarnessUnavailableError(f"Required harness metadata is missing: {path.name}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessIntegrityError(f"Invalid harness metadata {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise HarnessIntegrityError(f"Harness metadata {path.name} must be a JSON object.")
    return value


def _manifest_entries(root: Path) -> dict[str, str]:
    manifest_path = root / "MANIFEST.sha256"
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise HarnessUnavailableError("Required harness metadata is missing: MANIFEST.sha256") from exc
    except OSError as exc:
        raise HarnessIntegrityError(f"Cannot read MANIFEST.sha256: {exc}") from exc

    entries: dict[str, str] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            digest, relative_path = line.split(None, 1)
        except ValueError as exc:
            raise HarnessIntegrityError(
                f"Malformed MANIFEST.sha256 line {line_number}."
            ) from exc
        relative_path = relative_path.strip()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise HarnessIntegrityError(
                f"Invalid SHA-256 on MANIFEST.sha256 line {line_number}."
            )
        candidate = (root / relative_path).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError as exc:
            raise HarnessIntegrityError(
                f"MANIFEST.sha256 path escapes the vendor root: {relative_path!r}."
            ) from exc
        entries[relative_path] = digest
    if not entries:
        raise HarnessIntegrityError("MANIFEST.sha256 contains no vendored files.")
    return entries


def verify_vendor_snapshot(root: Path | None = None) -> dict:
    """Verify pinned revision, required files, and deterministic SHA-256 manifest."""
    snapshot_root = root if root is not None else vendor_root()
    if not snapshot_root.is_dir():
        raise HarnessUnavailableError(f"Vendored CERN harness directory is missing: {snapshot_root}")

    metadata = _load_json_object(snapshot_root / "UPSTREAM.json")
    if metadata.get("project") != HARNESS_PROJECT:
        raise HarnessIntegrityError(
            f"Unexpected harness project {metadata.get('project')!r}; expected {HARNESS_PROJECT!r}."
        )
    revision = metadata.get("revision")
    if revision != HARNESS_PINNED_REVISION:
        raise HarnessIntegrityError(
            f"Vendored harness revision {revision!r} does not match pinned "
            f"revision {HARNESS_PINNED_REVISION!r}."
        )

    for relative_path, expected_digest in _manifest_entries(snapshot_root).items():
        path = snapshot_root / relative_path
        if not path.is_file():
            raise HarnessUnavailableError(f"Vendored harness file is missing: {relative_path}")
        actual_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_digest != expected_digest:
            raise HarnessIntegrityError(
                f"Vendored harness file failed SHA-256 verification: {relative_path}"
            )
    return metadata


def runtime_payload(root: Path | None = None) -> tuple[RuntimePayloadFile, ...]:
    """Return the deterministic, non-recursive board payload allow-list.

    The ARM64 monitor binary is included only when it exists *and* is covered
    by MANIFEST.sha256. Otherwise the pinned C source is compiled inside the
    temporary board workspace; no persistent board installation is required.
    """
    snapshot_root = root if root is not None else vendor_root()
    verify_vendor_snapshot(snapshot_root)
    entries = _manifest_entries(snapshot_root)
    selected = list(_RUNTIME_FILES)
    binary_source, binary_destination = _MONITOR_BINARY
    if binary_source in entries and (snapshot_root / binary_source).is_file():
        selected.append((binary_source, binary_destination))

    payload = []
    for relative_source, remote_destination in selected:
        source = snapshot_root / relative_source
        if not source.is_file():
            raise HarnessUnavailableError(
                f"Allow-listed harness runtime file is missing: {relative_source}"
            )
        payload.append(RuntimePayloadFile(source, remote_destination))
    return tuple(payload)


def provenance() -> HarnessProvenance:
    """Return verified local or staged-runtime harness provenance safely."""
    runtime_metadata = Path(__file__).resolve().parent / "cern_harness/harness_provenance.json"
    try:
        if runtime_metadata.is_file():
            metadata = _load_json_object(runtime_metadata)
            revision = metadata.get("revision")
            if revision != HARNESS_PINNED_REVISION:
                raise HarnessIntegrityError(
                    f"Runtime harness revision {revision!r} does not match pinned revision."
                )
        else:
            metadata = verify_vendor_snapshot()
            revision = metadata["revision"]
        return HarnessProvenance(status="vendored_verified", revision=str(revision))
    except HarnessError as exc:
        return HarnessProvenance(
            status="vendored_unavailable_or_invalid",
            revision=None,
            detail=str(exc),
        )


class CernPowerError(HarnessError):
    """The CERN monitor or synchronized analyzer could not produce a result."""


@dataclass(frozen=True)
class CernAnalysis:
    average_power_w: float
    average_ps_w: float
    average_pl_w: float
    average_mgt_w: float
    n_inferences: int
    n_samples: int


class MarkerWriter:
    """Write the exact CERN ``iteration,phase,t_mono_ns`` marker format."""

    def __init__(self, path: Path, clock_ns: Callable[[], int] = time.perf_counter_ns):
        self.path = Path(path)
        self.clock_ns = clock_ns
        self._file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8", newline="")
        self._file.write("iteration,phase,t_mono_ns\n")
        self._file.flush()
        return self

    def mark(self, iteration: int, phase: str) -> None:
        if self._file is None:
            raise CernPowerError("Marker writer is not open.")
        self._file.write(f"{iteration},{phase},{self.clock_ns()}\n")
        self._file.flush()

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


class PowerMonitorSession:
    """Compile/start/stop the pinned CERN ``power_monitor_og`` implementation."""

    def __init__(
        self,
        runtime_dir: Path,
        power_log: Path,
        *,
        n_samples: int = 10000,
        sampling_rate_s: int = 0,
        run: Callable = subprocess.run,
        popen: Callable = subprocess.Popen,
    ):
        self.runtime_dir = Path(runtime_dir)
        self.power_log = Path(power_log)
        self.n_samples = n_samples
        self.sampling_rate_s = sampling_rate_s
        self._run = run
        self._popen = popen
        self._proc = None

    @property
    def source(self) -> Path:
        return self.runtime_dir / "power_monitor_og.c"

    @property
    def binary(self) -> Path:
        return self.runtime_dir / "power_monitor_og"

    def prepare(self) -> None:
        if self.binary.is_file() and os.access(self.binary, os.X_OK):
            return
        if not self.source.is_file():
            raise CernPowerError(f"Pinned CERN monitor source is missing: {self.source}")
        completed = self._run(
            ["gcc", "-Wall", "-o", str(self.binary), str(self.source)],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "unknown compiler error").strip()
            raise CernPowerError(f"Failed to compile pinned CERN power_monitor_og: {detail}")

    def start(self) -> None:
        self.prepare()
        self.power_log.parent.mkdir(parents=True, exist_ok=True)
        argv = [
            str(self.binary),
            "-n", str(self.n_samples),
            "-o", str(self.power_log),
            "-t", str(self.sampling_rate_s),
        ]
        self._proc = self._popen(
            argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
        )

    def stop(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        self._proc = None
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate()
        if proc.returncode not in (0, -signal.SIGTERM, 143):
            raise CernPowerError(
                f"Pinned CERN power_monitor_og exited with status {proc.returncode}: "
                f"{(stderr or '').strip()}"
            )
        if not self.power_log.is_file():
            raise CernPowerError("Pinned CERN power monitor produced no log file.")


def _load_cern_analyzer(runtime_dir: Path):
    """Load the pinned script with a narrowly scoped sibling-import path."""
    analyzer_path = runtime_dir / "analyze_synced_power.py"
    if not analyzer_path.is_file():
        raise CernPowerError(f"Pinned CERN analyzer is missing: {analyzer_path}")
    previous = list(sys.path)
    module_name = "_vendored_cern_analyze_synced_power"
    previous_analyzer = sys.modules.pop(module_name, None)
    previous_log_io = sys.modules.pop("power_log_io", None)
    try:
        sys.path.insert(0, str(runtime_dir))
        spec = importlib.util.spec_from_file_location(
            module_name, analyzer_path
        )
        if spec is None or spec.loader is None:
            raise CernPowerError(f"Cannot load pinned CERN analyzer: {analyzer_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    except CernPowerError:
        raise
    except Exception as exc:  # noqa: BLE001 - stable adapter error boundary
        raise CernPowerError(f"Cannot import pinned CERN analyzer: {exc}") from exc
    finally:
        sys.path[:] = previous
        sys.modules.pop(module_name, None)
        sys.modules.pop("power_log_io", None)
        if previous_analyzer is not None:
            sys.modules[module_name] = previous_analyzer
        if previous_log_io is not None:
            sys.modules["power_log_io"] = previous_log_io


def analyze_synced(runtime_dir: Path, power_log: Path, markers_file: Path) -> CernAnalysis:
    """Invoke CERN's analyzer and retain its historical logged-Total semantics."""
    analyzer = _load_cern_analyzer(Path(runtime_dir))
    try:
        result = analyzer.analyze_synced(power_log, markers_file)
    except Exception as exc:  # noqa: BLE001 - stable adapter error boundary
        raise CernPowerError(f"Pinned CERN synchronized power analysis failed: {exc}") from exc

    windows = result.windows
    indices = sorted(
        {index for window in windows for index in range(window.i_start, window.i_end)}
    )
    n_samples = len(indices)
    if n_samples <= 0:
        raise CernPowerError("Pinned CERN analyzer returned no synchronized samples.")
    ps, pl, mgt, _total, _timestamps = analyzer.load_power_log(power_log)
    average_ps = sum(float(ps[index]) for index in indices) / n_samples
    average_pl = sum(float(pl[index]) for index in indices) / n_samples
    average_mgt = sum(float(mgt[index]) for index in indices) / n_samples
    average_total = float(result.average_power_w)
    return CernAnalysis(
        average_power_w=average_total,
        average_ps_w=float(average_ps),
        average_pl_w=float(average_pl),
        average_mgt_w=float(average_mgt),
        n_inferences=int(result.n_inferences),
        n_samples=n_samples,
    )


def measure_synchronized_power(
    runtime_dir: Path,
    *,
    idle_window_s: float,
    throughput_runner: Callable[[Callable[[int, str], None]], dict],
    sleep: Callable[[float], None] = time.sleep,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
    session_factory: Callable[..., PowerMonitorSession] = PowerMonitorSession,
) -> tuple[dict, dict]:
    """Measure idle and active windows with CERN monitor/markers/analyzer."""
    runtime_dir = Path(runtime_dir)
    power_log = runtime_dir / "hil_power.txt"
    idle_markers = runtime_dir / "hil_power.idle.markers.csv"
    active_markers = runtime_dir / "hil_power.active.markers.csv"
    session = session_factory(runtime_dir, power_log)
    primary_error = None
    try:
        session.start()
        with MarkerWriter(idle_markers, clock_ns) as idle_writer:
            idle_writer.mark(0, "start")
            sleep(idle_window_s)
            idle_writer.mark(0, "end")
        with MarkerWriter(active_markers, clock_ns) as active_writer:
            active_writer.mark(-1, "benchmark_begin")
            throughput = throughput_runner(active_writer.mark)
            active_writer.mark(-1, "benchmark_end")
    except Exception as exc:
        primary_error = exc
        raise
    finally:
        try:
            session.stop()
        except Exception:
            if primary_error is None:
                raise

    idle = analyze_synced(runtime_dir, power_log, idle_markers)
    active = analyze_synced(runtime_dir, power_log, active_markers)
    return throughput, {
        "status": "measured",
        "provider": "edge_spaice_deployment_scripts",
        "coverage": "cern_zcu102_historical_ps_pl_mgt_aggregate",
        "accepted_for_efficiency": True,
        "active_mean_w": active.average_power_w,
        "idle_mean_w": idle.average_power_w,
        "dynamic_mean_w": active.average_power_w - idle.average_power_w,
        "active_ps_w": active.average_ps_w,
        "active_pl_w": active.average_pl_w,
        "active_mgt_w": active.average_mgt_w,
        "idle_ps_w": idle.average_ps_w,
        "idle_pl_w": idle.average_pl_w,
        "idle_mgt_w": idle.average_mgt_w,
        "active_inference_windows": active.n_inferences,
        "active_power_samples": active.n_samples,
        "idle_power_samples": idle.n_samples,
        "denominator_semantics": "CERN logged Total Power column (PS + PL + MGT)",
        "rail_groups_as_implemented": CERN_RAIL_GROUPS,
        "monitor_sampling_policy": "power_monitor_og -t 0 (historical zero-sleep mode)",
        "total_board_power_confirmed": False,
        "provenance": provenance().as_dict(),
    }
