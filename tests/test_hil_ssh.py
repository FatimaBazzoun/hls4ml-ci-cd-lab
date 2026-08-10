from __future__ import annotations

import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import hil_ssh


class HilSshTests(unittest.TestCase):
    def test_identifier_validation_accepts_expected_values(self) -> None:
        self.assertEqual(hil_ssh.validate_host("zcu102.example.cern.ch"), "zcu102.example.cern.ch")
        self.assertEqual(hil_ssh.validate_user("hls4ml-ci"), "hls4ml-ci")
        self.assertEqual(hil_ssh.validate_model_name("fashion_cnn_8_bit"), "fashion_cnn_8_bit")
        self.assertEqual(hil_ssh.validate_board_id("zcu102-01"), "zcu102-01")
        self.assertEqual(hil_ssh.validate_numeric_id("12345", "pipeline"), "12345")
        self.assertEqual(hil_ssh.validate_remote_base("runs/hil_1"), "runs/hil_1")

    def test_identifier_validation_rejects_unsafe_values(self) -> None:
        invalid_calls = (
            (hil_ssh.validate_host, "-oProxyCommand=evil"),
            (hil_ssh.validate_host, "host name"),
            (hil_ssh.validate_user, "root;id"),
            (hil_ssh.validate_user, "UpperCase"),
            (hil_ssh.validate_model_name, "../../model"),
            (hil_ssh.validate_model_name, "model name"),
            (hil_ssh.validate_board_id, "board/one"),
            (hil_ssh.validate_remote_base, "../runs"),
            (hil_ssh.validate_remote_base, "/absolute/path"),
        )
        for function, value in invalid_calls:
            with self.subTest(function=function.__name__, value=value):
                with self.assertRaises(hil_ssh.InvalidIdentifierError):
                    function(value)
        with self.assertRaises(hil_ssh.InvalidIdentifierError):
            hil_ssh.validate_numeric_id("1;id", "pipeline")

    def test_board_resource_group_is_deterministic_and_non_secret(self) -> None:
        self.assertEqual(hil_ssh.board_resource_group("zcu102-01"), "zcu102-zcu102-01")
        with self.assertRaises(hil_ssh.InvalidIdentifierError):
            hil_ssh.board_resource_group("user:key@host")

    def test_prepare_private_key_normalizes_permissions_and_content(self) -> None:
        with mock.patch.object(hil_ssh, "validate_private_key") as validate:
            path = hil_ssh.prepare_private_key("line-one\\nline-two")
        try:
            self.assertEqual(path.read_bytes(), b"line-one\nline-two\n")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            validate.assert_called_once_with(path)
        finally:
            path.unlink(missing_ok=True)

    def test_prepare_private_key_cleans_up_when_validation_fails(self) -> None:
        created: list[Path] = []
        real_mkstemp = tempfile.mkstemp

        def recording_mkstemp(*args, **kwargs):
            fd, name = real_mkstemp(*args, **kwargs)
            created.append(Path(name))
            return fd, name

        with mock.patch.object(hil_ssh.tempfile, "mkstemp", side_effect=recording_mkstemp), mock.patch.object(
            hil_ssh, "validate_private_key", side_effect=ValueError("invalid")
        ):
            with self.assertRaisesRegex(ValueError, "invalid"):
                hil_ssh.prepare_private_key("not-a-key\n")
        self.assertEqual(len(created), 1)
        self.assertFalse(created[0].exists())

    def test_prepare_known_hosts_supports_content_and_path(self) -> None:
        content = "zcu102 ssh-ed25519 AAAATEST"
        materialized = hil_ssh.prepare_known_hosts(content)
        try:
            self.assertEqual(materialized.read_text(encoding="utf-8"), content + "\n")
            self.assertEqual(stat.S_IMODE(materialized.stat().st_mode), 0o644)
        finally:
            materialized.unlink(missing_ok=True)

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "known_hosts"
            source.write_text(content + "\n", encoding="utf-8")
            materialized = hil_ssh.prepare_known_hosts(str(source))
            try:
                self.assertEqual(materialized.read_bytes(), source.read_bytes())
            finally:
                materialized.unlink(missing_ok=True)

    def test_materialized_credentials_cleanup_on_success_and_exception(self) -> None:
        with mock.patch.object(hil_ssh, "validate_private_key"):
            with hil_ssh.materialized_credentials(
                "private-key\n", "zcu102 ssh-ed25519 AAAATEST"
            ) as (key_path, known_hosts_path):
                self.assertTrue(key_path.exists())
                self.assertTrue(known_hosts_path.exists())
            self.assertFalse(key_path.exists())
            self.assertFalse(known_hosts_path.exists())

            with self.assertRaisesRegex(RuntimeError, "body failed"):
                with hil_ssh.materialized_credentials(
                    "private-key\n", "zcu102 ssh-ed25519 AAAATEST"
                ) as (failed_key, failed_hosts):
                    raise RuntimeError("body failed")
            self.assertFalse(failed_key.exists())
            self.assertFalse(failed_hosts.exists())

    def test_materialized_credentials_cleans_key_if_known_hosts_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            key_path = Path(directory) / "key"
            key_path.write_text("private-key\n", encoding="utf-8")
            with mock.patch.object(hil_ssh, "prepare_private_key", return_value=key_path):
                with self.assertRaises(ValueError):
                    with hil_ssh.materialized_credentials("ignored", ""):
                        self.fail("context body must not run")
            self.assertFalse(key_path.exists())

    def test_ssh_and_scp_argv_use_strict_options_and_quoted_remote_command(self) -> None:
        cfg = hil_ssh.SSHConfig(
            "zcu102.example", "hls4ml-ci", Path("/tmp/key"), Path("/tmp/known_hosts")
        )
        ssh = cfg.ssh_argv(["python3", "runs/model name/script.py", "--value", "a;b"])
        joined = " ".join(ssh)
        for option in (
            "BatchMode=yes",
            "IdentitiesOnly=yes",
            "StrictHostKeyChecking=yes",
            "UserKnownHostsFile=/tmp/known_hosts",
            "ConnectTimeout=10",
            "ServerAliveInterval=5",
            "ServerAliveCountMax=3",
        ):
            self.assertIn(option, ssh)
        self.assertNotIn("StrictHostKeyChecking=no", joined)
        self.assertNotIn("UserKnownHostsFile=/dev/null", joined)
        self.assertEqual(ssh[-2], "hls4ml-ci@zcu102.example")
        self.assertEqual(ssh[-1], "python3 'runs/model name/script.py' --value 'a;b'")

        upload = cfg.scp_to_remote_argv(Path("local file"), "runs/1/model")
        download = cfg.scp_from_remote_argv("runs/1/model/result.json", Path("result file"))
        self.assertEqual(upload[-2:], ["local file", "hls4ml-ci@zcu102.example:runs/1/model/"])
        self.assertEqual(
            download[-2:],
            ["hls4ml-ci@zcu102.example:runs/1/model/result.json", "result file"],
        )

    def test_run_uses_argv_without_shell(self) -> None:
        completed = subprocess.CompletedProcess(["ssh"], 0, "", "")
        with mock.patch.object(hil_ssh.subprocess, "run", return_value=completed) as run:
            self.assertIs(hil_ssh.run(["ssh", "target"], check=False), completed)
        run.assert_called_once_with(
            ["ssh", "target"], check=False, text=True, capture_output=True
        )


if __name__ == "__main__":
    unittest.main()
