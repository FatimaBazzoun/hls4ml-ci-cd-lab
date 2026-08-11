"""Read, write, and verify staged build metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def write_build_metadata(
    path: Path,
    *,
    model: str,
    output_dir: Path,
    workspace: Path,
    project_name: str,
    csynth_report: Path,
) -> None:
    """Write small Stage 1 path/configuration metadata."""
    report_stat = csynth_report.stat()
    metadata = {
        "model": model,
        "output_dir": str(output_dir),
        "workspace": str(workspace),
        "project_name": project_name,
        "operations": ["csim", "csynth"],
        "csynth_report": str(csynth_report),
        "csynth_report_sha256": sha256_file(csynth_report),
        "csynth_report_mtime_ns": report_stat.st_mtime_ns,
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def write_csim_metadata(
    path: Path,
    *,
    model: str,
    output_dir: Path,
    workspace: Path,
    project_name: str,
    comparison: Path,
) -> None:
    """Record the successfully compared project needed by the C-synthesis job."""
    comparison_result = json.loads(comparison.read_text(encoding="utf-8"))
    if comparison_result.get("passed") is not True:
        raise ValueError("Cannot record successful CSIM metadata for a failed comparison.")
    metadata = {
        "model": model,
        "output_dir": str(output_dir),
        "workspace": str(workspace),
        "project_name": project_name,
        "operations": ["csim"],
        "csim_comparison": str(comparison),
        "csim_comparison_sha256": sha256_file(comparison),
        "csim_passed": True,
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_build_metadata(path: Path) -> dict[str, object]:
    """Load and validate Stage 1 continuation metadata."""
    if not path.exists():
        raise FileNotFoundError(f"Stage 1 build metadata not found: {path}")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid Stage 1 build metadata: {path}") from exc
    required = {
        "model",
        "output_dir",
        "project_name",
        "csynth_report",
        "csynth_report_sha256",
        "csynth_report_mtime_ns",
    }
    missing = sorted(required - metadata.keys())
    if missing:
        raise ValueError(
            f"Stage 1 build metadata is missing required fields: {', '.join(missing)}"
        )
    return metadata


def load_csim_metadata(path: Path) -> dict[str, object]:
    """Load and validate the successful-CSIM handoff metadata."""
    if not path.exists():
        raise FileNotFoundError(f"CSIM metadata not found: {path}")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid CSIM metadata: {path}") from exc
    required = {
        "model",
        "output_dir",
        "workspace",
        "project_name",
        "operations",
        "csim_comparison",
        "csim_comparison_sha256",
        "csim_passed",
    }
    missing = sorted(required - metadata.keys())
    if missing:
        raise ValueError(f"CSIM metadata is missing required fields: {', '.join(missing)}")
    if metadata["operations"] != ["csim"] or metadata["csim_passed"] is not True:
        raise ValueError("CSIM metadata does not confirm a successful CSIM-only job.")
    return metadata


def verify_report_fingerprint(
    report: Path, expected_sha256: str, expected_mtime_ns: int, operation: str
) -> None:
    """Fail on report-content changes and warn on timestamp-only changes."""
    current_sha256 = sha256_file(report)
    current_mtime_ns = report.stat().st_mtime_ns
    print(
        f"{operation}_CSYNTH_REPORT path={report} sha256={current_sha256} "
        f"mtime_ns={current_mtime_ns}"
    )
    if current_sha256 != expected_sha256:
        raise RuntimeError(
            f"C-synthesis report content changed during {operation}; "
            "the continuation may have rerun synthesis."
        )
    if current_mtime_ns != expected_mtime_ns:
        print(
            f"WARNING: C-synthesis report timestamp changed during {operation} "
            "while its checksum remained unchanged."
        )
