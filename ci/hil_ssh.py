#!/usr/bin/env python3
"""Centralized SSH/SCP credential handling and command construction for HIL.

Every board credential (host, user, private key, known-hosts) and every
identifier interpolated into a remote path (pipeline id, job id, model name,
board id) flows through this module so there is exactly one place that
decides how strict the transport is and one place that decides what counts
as a safe identifier. `ci/hil_run.py` never builds an `ssh`/`scp` argv or a
remote shell string on its own.

Design constraints (Issue 5 / Georgios review):
- no ``shell=True`` anywhere - argv lists only, both locally and for the
  command handed to the remote shell;
- ``StrictHostKeyChecking=yes`` with a pinned, CI-supplied known_hosts file -
  never ``StrictHostKeyChecking=no`` / ``UserKnownHostsFile=/dev/null``;
- ``BatchMode=yes`` so a host-key or auth prompt fails fast instead of
  hanging a CI job;
- ``IdentitiesOnly=yes`` so only the supplied CI key is offered, never an
  ambient agent identity;
- bounded connect/keepalive timeouts so an unreachable board fails the job
  instead of hanging it;
- private key and known_hosts material only ever touch disk as 0600/0644
  temp files, cleaned up on every exit path (success, exception, or
  KeyboardInterrupt), and never written to stdout/stderr.
"""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator, Sequence

# --- Identifier validation -------------------------------------------------
#
# Every one of these bounds what can reach a remote shell command or a
# filesystem path built from CI variables. Reject anything that doesn't
# match rather than trying to escape it: a narrow allow-list is the only
# thing that also keeps `resource_group: zcu102-${ZCU102_BOARD_ID}` (see
# ci/generate_child_pipeline.py) safe, since GitLab does not validate that
# value for us.

HOST_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]{0,253}[A-Za-z0-9])?$")
USER_PATTERN = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
BOARD_ID_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?$")
MODEL_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
NUMERIC_ID_PATTERN = re.compile(r"^[0-9]{1,20}$")
REMOTE_BASE_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]{0,126}[A-Za-z0-9_]$")


class InvalidIdentifierError(ValueError):
    """Raised when a value that will reach a remote path/command is unsafe."""


def _validate(value: str, pattern: re.Pattern[str], label: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise InvalidIdentifierError(
            f"{label} {value!r} does not match the required safe format "
            f"{pattern.pattern!r}."
        )
    return value


def validate_host(host: str) -> str:
    """Validate ``ZCU102_HOST`` as a bare hostname or IPv4/hostname literal."""
    return _validate(host, HOST_PATTERN, "ZCU102_HOST")


def validate_user(user: str) -> str:
    """Validate ``ZCU102_USER`` as a POSIX-safe username."""
    return _validate(user, USER_PATTERN, "ZCU102_USER")


def validate_board_id(board_id: str) -> str:
    """Validate ``ZCU102_BOARD_ID``, used verbatim in a CI ``resource_group``."""
    return _validate(board_id, BOARD_ID_PATTERN, "ZCU102_BOARD_ID")


def validate_model_name(model: str) -> str:
    """Validate a model name before it becomes a remote path component."""
    return _validate(model, MODEL_PATTERN, "model name")


def validate_numeric_id(value: str, label: str) -> str:
    """Validate a CI pipeline/job id before it becomes a remote path component."""
    return _validate(value, NUMERIC_ID_PATTERN, label)


def validate_remote_base(value: str) -> str:
    """Validate ``ZCU102_REMOTE_BASE``, the run-directory root under the
    remote user's home directory. Rejects ``..`` path-traversal segments
    even though they would otherwise match the allowed character set.
    """
    _validate(value, REMOTE_BASE_PATTERN, "ZCU102_REMOTE_BASE")
    if ".." in value.split("/"):
        raise InvalidIdentifierError(
            f"ZCU102_REMOTE_BASE {value!r} may not contain a '..' path segment."
        )
    return value


def board_resource_group(board_id: str) -> str:
    """Return the deterministic GitLab ``resource_group`` name for a board.

    Two jobs that read the same (validated) ``ZCU102_BOARD_ID`` always
    resolve to the same string, which is what makes GitLab serialize access
    to the physical board (see ``resource_group:`` on the ``hil_run`` job).
    """
    validate_board_id(board_id)
    return f"zcu102-{board_id}"


# --- Private key handling ---------------------------------------------------


def ensure_private_key_permissions(key_path: Path) -> None:
    """Set the 0600 permissions OpenSSH requires for a private key file."""
    current_mode = stat.S_IMODE(key_path.stat().st_mode)
    required_mode = 0o600
    if current_mode != required_mode:
        key_path.chmod(required_mode)


def normalize_private_key_bytes(raw_key: bytes) -> bytes:
    """Normalize SSH private key bytes from a GitLab CI variable."""
    normalized_key = raw_key.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if b"\n" not in normalized_key and b"\\n" in normalized_key:
        normalized_key = normalized_key.replace(b"\\n", b"\n")
    if not normalized_key.endswith(b"\n"):
        normalized_key += b"\n"
    return normalized_key


def read_private_key_bytes(key_value: str) -> bytes:
    """Read a private key from a path (GitLab file variable) or raw text.

    Never logs ``key_value`` itself: a path is safe to name in an error, raw
    key text is not, and there is no way to tell which one failed without
    printing it, so neither is printed.
    """
    if (
        "\n" in key_value
        or "\\n" in key_value
        or key_value.lstrip().startswith("-----BEGIN ")
    ):
        return key_value.encode("utf-8")

    try:
        return Path(key_value).read_bytes()
    except OSError as exc:
        raise ValueError(
            "ZCU102_SSH_KEY must contain either the path supplied by a GitLab "
            "file variable or the raw OpenSSH private key text."
        ) from exc


def _run_quiet(cmd: Sequence[str]) -> subprocess.CompletedProcess:
    """Run a local subprocess by argv, never through a shell."""
    return subprocess.run(list(cmd), check=False, text=True, capture_output=True)


def validate_private_key(key_path: Path) -> None:
    """Validate that a private key can be parsed by OpenSSH, without printing it."""
    result = _run_quiet(["ssh-keygen", "-y", "-f", str(key_path)])
    if result.returncode != 0:
        raise ValueError(
            "ZCU102_SSH_KEY is not a valid OpenSSH private key after "
            "normalization. Check whether the GitLab file variable contains "
            "the raw private key text, not escaped text, not base64, and not "
            "a truncated copy."
        )


def prepare_private_key(key_value: str) -> Path:
    """Materialize a normalized, 0600, validated temporary copy of the CI key."""
    normalized_key = normalize_private_key_bytes(read_private_key_bytes(key_value))

    fd, sanitized_key_path = tempfile.mkstemp(prefix="zcu102_ssh_key_", text=False)
    os.close(fd)
    sanitized_key = Path(sanitized_key_path)
    try:
        sanitized_key.write_bytes(normalized_key)
        ensure_private_key_permissions(sanitized_key)
        validate_private_key(sanitized_key)
    except BaseException:
        sanitized_key.unlink(missing_ok=True)
        raise
    return sanitized_key


def prepare_known_hosts(known_hosts_value: str) -> Path:
    """Materialize ``ZCU102_KNOWN_HOSTS`` (path or raw content) to a temp file.

    There is no fallback to ``/dev/null``: a run with no pinned host key
    configured is a configuration error, not a reason to disable host
    verification.
    """
    if not known_hosts_value or not known_hosts_value.strip():
        raise ValueError(
            "ZCU102_KNOWN_HOSTS is required (pinned host key content or a "
            "path to it) - StrictHostKeyChecking=yes has nothing to verify "
            "against without it."
        )

    candidate_path = Path(known_hosts_value)
    if "\n" not in known_hosts_value and candidate_path.exists():
        content = candidate_path.read_bytes()
    else:
        content = known_hosts_value.encode("utf-8")
        if not content.endswith(b"\n"):
            content += b"\n"

    fd, path_str = tempfile.mkstemp(prefix="zcu102_known_hosts_")
    os.close(fd)
    path = Path(path_str)
    try:
        path.write_bytes(content)
        path.chmod(0o644)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


@contextlib.contextmanager
def materialized_credentials(
    ssh_key_value: str, known_hosts_value: str
) -> Iterator[tuple[Path, Path]]:
    """Materialize key + known_hosts and guarantee cleanup on every exit path."""
    key_path = prepare_private_key(ssh_key_value)
    try:
        known_hosts_path = prepare_known_hosts(known_hosts_value)
        try:
            yield key_path, known_hosts_path
        finally:
            known_hosts_path.unlink(missing_ok=True)
    finally:
        key_path.unlink(missing_ok=True)


# --- SSH/SCP command construction -------------------------------------------


class SSHConfig:
    """Validated connection parameters shared by every ssh/scp invocation."""

    def __init__(
        self,
        host: str,
        user: str,
        key_path: Path,
        known_hosts_path: Path,
        *,
        connect_timeout: int = 10,
        server_alive_interval: int = 5,
        server_alive_count_max: int = 3,
    ) -> None:
        self.host = validate_host(host)
        self.user = validate_user(user)
        self.key_path = key_path
        self.known_hosts_path = known_hosts_path
        self.connect_timeout = int(connect_timeout)
        self.server_alive_interval = int(server_alive_interval)
        self.server_alive_count_max = int(server_alive_count_max)

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"

    def _shared_options(self) -> list[str]:
        return [
            "-i",
            str(self.key_path),
            "-o",
            "BatchMode=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            f"UserKnownHostsFile={self.known_hosts_path}",
            "-o",
            f"ConnectTimeout={self.connect_timeout}",
            "-o",
            f"ServerAliveInterval={self.server_alive_interval}",
            "-o",
            f"ServerAliveCountMax={self.server_alive_count_max}",
        ]

    def ssh_argv(self, remote_argv: Sequence[str]) -> list[str]:
        """Build a full ``ssh`` argv running ``remote_argv`` on the board.

        ``remote_argv`` is quoted with :func:`shlex.quote` and joined into the
        single command string OpenSSH forwards to the remote shell - this is
        an inherent property of the SSH protocol (it always hands the remote
        shell one string), not a local ``shell=True`` invocation. This
        process never invokes a local shell.
        """
        remote_command = shlex.join(list(remote_argv))
        return ["ssh", *self._shared_options(), self.target, remote_command]

    def scp_to_remote_argv(self, local_path: Path, remote_dir: str) -> list[str]:
        """Build an ``scp`` argv copying ``local_path`` into ``remote_dir``."""
        return [
            "scp",
            *self._shared_options(),
            str(local_path),
            f"{self.target}:{remote_dir}/",
        ]

    def scp_from_remote_argv(self, remote_path: str, local_path: Path) -> list[str]:
        """Build an ``scp`` argv copying ``remote_path`` down to ``local_path``."""
        return [
            "scp",
            *self._shared_options(),
            f"{self.target}:{remote_path}",
            str(local_path),
        ]


def run(cmd: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess:
    """Run a local subprocess by argv (never a shell) and capture its output."""
    return subprocess.run(list(cmd), check=check, text=True, capture_output=True)


def remote_path_join(*components: str) -> str:
    """Join validated path components into a POSIX remote path."""
    return "/".join(components)
