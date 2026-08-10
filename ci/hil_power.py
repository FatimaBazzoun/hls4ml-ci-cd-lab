#!/usr/bin/env python3
"""Generic Linux hwmon diagnostic fallback for HIL power discovery.

Runs board-side, inside ``ci/hil_bench.py`` under the board's own Python
(PYNQ), not on the CI runner. Deliberately does not assume any specific
sensor exists: :class:`HwmonPowerProvider` only reports rails it can
actually read from ``/sys/class/hwmon`` on *this* board at run time, and
:func:`select_power_provider` falls back to :class:`NullPowerProvider`
(``"status": "unavailable"``) rather than fabricate a number when nothing is
found. The pinned CERN deployment-scripts adapter in ``ci/hil_harness.py`` is
the intended primary ZCU102 backend. Values from this generic fallback are
explicitly diagnostic and must not populate accepted CERN power/efficiency
fields silently.
"""

from __future__ import annotations

import abc
import os
import threading
import time
from pathlib import Path

HWMON_ROOT = Path("/sys/class/hwmon")


class PowerProvider(abc.ABC):
    """A source of instantaneous total-power readings, in watts."""

    @abc.abstractmethod
    def discover(self) -> bool:
        """Return whether this provider found anything usable on this board."""

    @abc.abstractmethod
    def read(self) -> dict[str, float] | None:
        """Return {rail_label: watts} for one instant, or None on read failure."""

    @abc.abstractmethod
    def provenance(self) -> dict:
        """Return provider name, sensor paths, rail labels, and coverage."""


class NullPowerProvider(PowerProvider):
    """Explicit "no power source available" provider - never fabricates a value."""

    def __init__(self, status: str = "unavailable", detail: str | None = None) -> None:
        self._status = status
        self._detail = detail

    def discover(self) -> bool:
        return False

    def read(self) -> dict[str, float] | None:
        return None

    def provenance(self) -> dict:
        return {
            "provider": "none",
            "status": self._status,
            "detail": self._detail,
            "sensor_paths": [],
            "rail_labels": [],
            "coverage": None,
            "privilege_escalation_used": False,
        }


class HwmonPowerProvider(PowerProvider):
    """Reads whatever power-capable rails Linux hwmon actually exposes.

    Supports two hwmon shapes, both standard (see
    ``Documentation/hwmon/sysfs-interface`` in the Linux kernel tree):

    - direct power rails: ``power<N>_input`` (microwatts);
    - derived rails: a ``curr<N>_input`` (milliamps) paired with the
      matching ``in<N>_input`` (millivolts) under the same hwmon device.

    No specific chip/driver name (e.g. "ina226") is assumed - only sysfs
    files that are actually present are used, and each rail's ``coverage``
    is reported as ``"subset"`` unless an operator has explicitly confirmed
    otherwise via ``HIL_POWER_COVERAGE_OVERRIDE=total`` (see
    ``select_power_provider``), since this code has no way to know on its
    own whether the discovered rails cover the whole board.
    """

    def __init__(self, hwmon_root: Path = HWMON_ROOT, coverage: str = "subset") -> None:
        self._hwmon_root = hwmon_root
        self._coverage = coverage
        self._power_files: list[tuple[str, str, Path]] = []
        self._current_voltage_pairs: list[tuple[str, str, Path, Path]] = []
        self._permission_denied = False

    def discover(self) -> bool:
        self._power_files = []
        self._current_voltage_pairs = []
        self._permission_denied = False
        if not self._hwmon_root.is_dir():
            return False

        try:
            for device_dir in sorted(self._hwmon_root.glob("hwmon*")):
                device_name = self._read_text(device_dir / "name") or device_dir.name
                direct_power_indices: set[str] = set()

                for power_file in sorted(device_dir.glob("power*_input")):
                    index = power_file.name[len("power") : -len("_input")]
                    direct_power_indices.add(index)
                    label = self._read_text(device_dir / f"power{index}_label")
                    self._power_files.append(
                        (
                            f"{device_dir.name}:power{index}",
                            label or f"{device_name}_power{index}",
                            power_file,
                        )
                    )

                for curr_file in sorted(device_dir.glob("curr*_input")):
                    index = curr_file.name[len("curr") : -len("_input")]
                    # A direct power reading is authoritative for this hwmon
                    # device/channel. Do not also derive the same channel from
                    # current and voltage, even when their labels differ.
                    if index in direct_power_indices:
                        continue
                    in_file = device_dir / f"in{index}_input"
                    if not in_file.exists():
                        continue
                    label = self._read_text(device_dir / f"curr{index}_label")
                    self._current_voltage_pairs.append(
                        (
                            f"{device_dir.name}:derived{index}",
                            label or f"{device_name}_rail{index}",
                            curr_file,
                            in_file,
                        )
                    )
        except PermissionError:
            self._permission_denied = True
            return False

        return bool(self._power_files or self._current_voltage_pairs)

    def read(self) -> dict[str, float] | None:
        readings: dict[str, float] = {}
        try:
            for identity, _label, path in self._power_files:
                microwatts = int(self._read_text(path) or "")
                readings[identity] = microwatts / 1_000_000.0
            for identity, _label, curr_path, in_path in self._current_voltage_pairs:
                milliamps = int(self._read_text(curr_path) or "")
                millivolts = int(self._read_text(in_path) or "")
                readings[identity] = (milliamps / 1000.0) * (millivolts / 1000.0)
        except PermissionError:
            self._permission_denied = True
            return None
        except (OSError, ValueError):
            return None
        return readings or None

    def provenance(self) -> dict:
        sensor_paths = [str(p) for _, _, p in self._power_files]
        for _, _, current_path, voltage_path in self._current_voltage_pairs:
            sensor_paths.extend((str(current_path), str(voltage_path)))
        rail_labels = [label for _, label, _ in self._power_files] + [
            label for _, label, _, _ in self._current_voltage_pairs
        ]
        channels = [
            {"identity": identity, "label": label, "source": "power_input", "paths": [str(path)]}
            for identity, label, path in self._power_files
        ] + [
            {
                "identity": identity,
                "label": label,
                "source": "current_times_voltage",
                "paths": [str(current_path), str(voltage_path)],
            }
            for identity, label, current_path, voltage_path in self._current_voltage_pairs
        ]
        return {
            "provider": "generic_linux_hwmon_fallback",
            "status": "permission_denied" if self._permission_denied else "ok",
            "sensor_paths": sensor_paths,
            "rail_labels": rail_labels,
            "channels": channels,
            "coverage": self._coverage if (sensor_paths and not self._permission_denied) else None,
            # Reading hwmon power/current/voltage attributes is a normal
            # unprivileged operation on stock permissions; this stays False
            # unless a PermissionError is actually observed, and this
            # provider never escalates privilege to work around one.
            "privilege_escalation_used": False,
        }

    @staticmethod
    def _read_text(path: Path) -> str | None:
        try:
            return path.read_text(encoding="utf-8").strip()
        except PermissionError:
            # Preserve access denial so read()/discover() can report it as
            # permission_denied rather than disguising it as a missing or
            # malformed sensor.
            raise
        except OSError:
            return None


def select_power_provider(coverage_override: str | None = None) -> PowerProvider:
    """Pick the generic diagnostic fallback without inventing a sensor API.

    Phase 2 will select synchronized CERN monitoring through
    ``ci/hil_harness.py`` before this fallback. Until then, any operator
    coverage override remains sensor provenance only; the benchmark adapter
    marks these measurements diagnostic and ineligible for primary efficiency.
    """
    if coverage_override is None:
        coverage_override = os.environ.get("HIL_POWER_COVERAGE_OVERRIDE", "")
    coverage_override = coverage_override.strip().lower()
    coverage = "total" if coverage_override == "total" else "subset"
    provider = HwmonPowerProvider(coverage=coverage)
    if provider.discover():
        return provider
    if provider.provenance()["status"] == "permission_denied":
        return provider
    return NullPowerProvider(detail="no hwmon power/current+voltage rails found")


class PowerSampler:
    """Background sampler that reads a :class:`PowerProvider` at an interval.

    Used to overlap power sampling with a running inference loop: start it
    immediately before the timed region, stop it immediately after, and read
    back ``samples`` (a list of per-rail-summed watt readings) - this is
    what lets ``active_mean_w``/``active_peak_w`` actually describe power
    while inference was happening, not power before/after it.
    """

    def __init__(
        self,
        provider: PowerProvider,
        interval_s: float = 0.5,
        clock: "callable[[], float]" = time.monotonic,
        sleep: "callable[[float], None]" = time.sleep,
    ) -> None:
        self._provider = provider
        self._interval_s = interval_s
        self._clock = clock
        self._sleep = sleep
        self._samples: list[float] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            reading = self._provider.read()
            if reading is not None:
                self._samples.append(sum(reading.values()))
            self._sleep(self._interval_s)

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[float]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval_s * 4 + 1.0)
        return list(self._samples)

    def __enter__(self) -> "PowerSampler":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    @property
    def samples(self) -> list[float]:
        return list(self._samples)


def summarize_power(
    idle_samples: list[float],
    active_samples: list[float],
) -> dict:
    """Reduce idle/active watt-sample windows to the required power fields."""
    if not idle_samples or not active_samples:
        return {"status": "unavailable"}

    idle_mean_w = sum(idle_samples) / len(idle_samples)
    active_mean_w = sum(active_samples) / len(active_samples)
    active_peak_w = max(active_samples)
    dynamic_mean_w = active_mean_w - idle_mean_w
    return {
        "status": "measured",
        "idle_mean_w": idle_mean_w,
        "active_mean_w": active_mean_w,
        "active_peak_w": active_peak_w,
        "dynamic_mean_w": dynamic_mean_w if dynamic_mean_w >= 0 else 0.0,
        "idle_sample_count": len(idle_samples),
        "active_sample_count": len(active_samples),
    }


def pixels_per_second_per_watt(
    pixels_per_second: float | None, watts: float | None
) -> float | None:
    """Energy efficiency, guarding division by zero/None -> null (never inf)."""
    if pixels_per_second is None or watts is None or watts <= 0:
        return None
    return pixels_per_second / watts
