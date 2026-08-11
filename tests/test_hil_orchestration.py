from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import hil_run, hil_ssh


VALID_SHA = "a" * 40
REQUIRED_HANDOFF_FILES = (
    "system.bit",
    "system.hwh",
    "axi_stream_driver.py",
    "hil_manifest.json",
    "tb_input_features.dat",
    "tb_output_predictions.dat",
)


def completed(argv, returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(argv, returncode, stdout, stderr)


class FakeBoardTransport:
    """Interpret real SSHConfig argv without starting ssh/scp processes."""

    def __init__(self, behavior: dict[str, dict] | None = None) -> None:
        self.behavior = behavior or {}
        self.calls: list[list[str]] = []
        self.cleanup_models: list[str] = []
        self.started_models: list[str] = []
        self.transferred_models: list[str] = []

    @staticmethod
    def _model_from_remote_path(path: str) -> str:
        return path.rstrip("/").split("/")[-1]

    @staticmethod
    def valid_result(model: str) -> dict:
        return {
            "schema_version": 1,
            "model": model,
            "hil_status": "pass",
            "board": {"platform": "zcu102"},
            "correctness": {"mae": 0.0, "mse": 0.0},
            "latency": {
                "mean": 10.0,
                "p95": 12.0,
                "unit": "us",
                "measured_iterations": 100,
            },
            "throughput": {
                "observed_duration_s": 10.0,
                "inferences_per_second": 100.0,
                "pixels_per_second": None,
            },
            "power": {"status": "unavailable"},
            "energy_efficiency": {
                "pixels_per_second_per_watt": None,
                "status": "unavailable",
            },
            "provenance": {"pipeline_id": "101"},
        }

    @staticmethod
    def benchmark_argv(remote: list[str]) -> list[str]:
        if remote[:2] != ["bash", "-lc"] or len(remote) != 3:
            raise AssertionError(f"unexpected benchmark command: {remote}")
        return shlex.split(remote[2])

    def __call__(self, argv, *, check=True):
        argv = list(argv)
        self.calls.append(argv)
        if argv[0] == "ssh":
            remote = shlex.split(argv[-1])
            if remote[:2] == ["mkdir", "-p"]:
                model = self._model_from_remote_path(remote[2])
                action = self.behavior.get(model, {}).get("mkdir", "ok")
                if action == "disconnect":
                    return completed(argv, 255, stderr="connection lost")
                if action == "fail":
                    return completed(argv, 1, stderr="mkdir failed")
                return completed(argv)
            if remote[:2] == ["rm", "-rf"]:
                model = self._model_from_remote_path(remote[2])
                self.cleanup_models.append(model)
                cleanup_action = self.behavior.get(model, {}).get("cleanup")
                if cleanup_action == "raise":
                    raise OSError("cleanup transport failed")
                if cleanup_action == "fail":
                    return completed(argv, 1, stderr="cleanup failed")
                return completed(argv)

            benchmark_argv = self.benchmark_argv(remote)
            model = benchmark_argv[benchmark_argv.index("--model") + 1]
            self.started_models.append(model)
            action = self.behavior.get(model, {}).get("benchmark", "ok")
            if action == "disconnect":
                return completed(argv, 255, stderr="connection lost")
            if action == "fail":
                return completed(argv, 2, stdout="benchmark failed\n")
            return completed(argv, stdout=json.dumps({"model": model, "hil_status": "pass"}) + "\n")

        self.assert_scp_argv(argv)
        if argv[-2].startswith("hls4ml-ci@zcu102.example:"):
            remote_path = argv[-2].split(":", 1)[1]
            model = Path(remote_path).stem.removeprefix("hil_results_")
            action = self.behavior.get(model, {}).get("retrieve", "ok")
            if action == "disconnect":
                return completed(argv, 255, stderr="connection lost")
            if action == "fail":
                return completed(argv, 1, stderr="result retrieval failed")
            if action == "missing":
                return completed(argv)

            result = self.valid_result(model)
            if action == "malformed":
                payload = "{not json"
            elif action == "wrong_model":
                result["model"] = "different-model"
                payload = json.dumps(result)
            elif action == "incomplete":
                payload = json.dumps({"model": model, "hil_status": "pass"})
            elif action == "incomplete_nested":
                result["latency"].pop("unit")
                payload = json.dumps(result)
            elif action == "failure_without_reason":
                result["hil_status"] = "fail_inference"
                payload = json.dumps(result)
            elif action == "failure_with_reason":
                result["hil_status"] = "fail_driver_import"
                result["hil_reason"] = "No module named 'pynq'"
                result["fail_reason"] = "No module named 'pynq'"
                payload = json.dumps(result)
            else:
                payload = json.dumps(result)
            Path(argv[-1]).write_text(payload, encoding="utf-8")
            return completed(argv)

        destination = argv[-1].split(":", 1)[1]
        model = self._model_from_remote_path(destination)
        self.transferred_models.append(model)
        action = self.behavior.get(model, {}).get("scp", "ok")
        if action == "disconnect":
            return completed(argv, 255, stderr="connection lost")
        if action == "fail":
            return completed(argv, 1, stderr="transfer failed")
        return completed(argv)

    def assert_scp_argv(self, argv: list[str]) -> None:
        if argv[0] != "scp":
            raise AssertionError(f"unexpected command: {argv}")


class HilOrchestrationTests(unittest.TestCase):
    def test_generated_script_invocation_can_import_ci_siblings(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "ci_artifacts"
            artifacts.mkdir()
            (artifacts / "model_comparison.json").write_text("[]\n", encoding="utf-8")
            environment = dict(os.environ)
            for name in (
                "ZCU102_HOST",
                "ZCU102_USER",
                "ZCU102_SSH_KEY",
            ):
                environment.pop(name, None)
            result = subprocess.run(
                [sys.executable, str(repository / "ci/hil_run.py")],
                cwd=root,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertNotIn("ModuleNotFoundError", result.stderr)

    def make_handoff(self, artifacts: Path, model: str, *, complete: bool = True) -> None:
        model_dir = artifacts / model
        model_dir.mkdir(parents=True)
        for name in REQUIRED_HANDOFF_FILES:
            (model_dir / name).write_text("placeholder\n", encoding="utf-8")
        (model_dir / "tb_input_features.dat").write_text("1 2\n3 4\n", encoding="utf-8")
        (model_dir / "tb_output_predictions.dat").write_text(
            "0.1 0.9\n0.8 0.2\n", encoding="utf-8"
        )
        manifest = {
            "model_name": model,
            "x_shape": [2, 2],
            "y_shape": [2, 2],
            "pixels_per_image": 2,
            "pixel_semantics": "input_elements_per_inference",
            "dtype": "float32",
            "ip_instance_name": "demo_project_axi_stream_1",
            "bindto": "xilinx.com:hls:demo_project_axi_stream:1.0",
            "batch_size_register_offset": "0x10",
            "hls4ml_commit": VALID_SHA,
        }
        (model_dir / "hil_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if not complete:
            (model_dir / "system.bit").unlink()

    def run_main(
        self,
        models: list[str],
        transport: FakeBoardTransport,
        *,
        incomplete: set[str] | None = None,
        malformed_manifest: set[str] | None = None,
        environment_overrides: dict[str, str] | None = None,
    ) -> tuple[int, Path, str, str, list[Path]]:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        artifacts = root / "ci_artifacts"
        artifacts.mkdir()
        (artifacts / "model_comparison.json").write_text(
            json.dumps([{"model": model} for model in models]), encoding="utf-8"
        )
        for model in models:
            self.make_handoff(artifacts, model, complete=model not in (incomplete or set()))
            if model in (malformed_manifest or set()):
                manifest_path = artifacts / model / "hil_manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["x_shape"] = None
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        environment = {
            "ZCU102_HOST": "zcu102.example",
            "ZCU102_USER": "hls4ml-ci",
            "ZCU102_SSH_KEY": "TEST-PRIVATE-KEY\n",
            "ZCU102_BOARD_ID": "board-01",
            "CI_PIPELINE_ID": "101",
            "CI_JOB_ID": "202",
            "CI_COMMIT_SHA": VALID_SHA,
        }
        environment.update(environment_overrides or {})
        stdout = io.StringIO()
        stderr = io.StringIO()
        old_cwd = Path.cwd()
        try:
            os.chdir(root)
            with mock.patch.dict(os.environ, environment, clear=False), mock.patch.object(
                hil_ssh, "validate_private_key"
            ), mock.patch.object(hil_ssh, "run", side_effect=transport), contextlib.redirect_stdout(
                stdout
            ), contextlib.redirect_stderr(stderr):
                returncode = hil_run.main()
        finally:
            os.chdir(old_cwd)

        credential_paths: list[Path] = []
        for argv in transport.calls:
            if "-i" in argv:
                credential_paths.append(Path(argv[argv.index("-i") + 1]))
        return returncode, artifacts, stdout.getvalue(), stderr.getvalue(), credential_paths

    @staticmethod
    def merged_results(artifacts: Path) -> list[dict]:
        return json.loads(
            (artifacts / "hil/hil_results.json").read_text(encoding="utf-8")
        )

    def test_successful_model_lifecycle_and_credential_cleanup(self) -> None:
        transport = FakeBoardTransport()
        returncode, artifacts, stdout, stderr, credential_paths = self.run_main(
            ["model-a"], transport
        )
        self.assertEqual(returncode, 0)
        self.assertEqual(self.merged_results(artifacts)[0]["hil_status"], "pass")
        per_model_result = json.loads(
            (artifacts / "hil/hil_results_model-a.json").read_text(encoding="utf-8")
        )
        self.assertEqual(per_model_result, self.merged_results(artifacts)[0])
        self.assertEqual(transport.started_models, ["model-a"])
        self.assertEqual(transport.cleanup_models, ["model-a"])
        self.assertTrue(credential_paths)
        self.assertTrue(all(not path.exists() for path in credential_paths))
        self.assertNotIn("TEST-PRIVATE-KEY", stdout + stderr)
        for argv in transport.calls:
            self.assertIsInstance(argv, list)
            self.assertNotIn("TEST-PRIVATE-KEY", " ".join(argv))
        remote_argv = next(
            shlex.split(argv[-1])
            for argv in transport.calls
            if argv[0] == "ssh" and "--model" in argv[-1]
        )
        benchmark_argv = transport.benchmark_argv(remote_argv)
        self.assertEqual(remote_argv[:2], ["bash", "-lc"])
        self.assertEqual(
            benchmark_argv[:6],
            [
                "source",
                "/etc/profile",
                "&&",
                "env",
                "PYTHONPATH=/home/xilinx",
                "python3",
            ],
        )
        self.assertNotIn("sudo", benchmark_argv)
        self.assertEqual(
            benchmark_argv[benchmark_argv.index("--idle-window-s") + 1], "5.0"
        )
        self.assertEqual(
            benchmark_argv[benchmark_argv.index("--power-interval-s") + 1], "0.5"
        )
        harness_scp_sources = {
            Path(argv[-2]).name
            for argv in transport.calls
            if argv[0] == "scp"
            and argv[-1].endswith(":hls4ml_hil/101/202/model-a/cern_harness/")
        }
        self.assertEqual(
            harness_scp_sources,
            {
                "power_monitor_og.c",
                "power_log_io.py",
                "analyze_synced_power.py",
                "harness_provenance.json",
            },
        )
        self.assertNotIn("README.md", harness_scp_sources)
        self.assertNotIn("power_monitor_og", harness_scp_sources)

    def test_one_model_failure_does_not_stop_later_models(self) -> None:
        transport = FakeBoardTransport({"model-b": {"scp": "fail"}})
        returncode, artifacts, _, _, _ = self.run_main(
            ["model-a", "model-b", "model-c"], transport
        )
        self.assertEqual(returncode, 1)
        by_model = {entry["model"]: entry for entry in self.merged_results(artifacts)}
        self.assertEqual(by_model["model-a"]["hil_status"], "pass")
        self.assertEqual(by_model["model-b"]["hil_status"], "fail_inference")
        self.assertIn("transfer failed", by_model["model-b"]["fail_reason"])
        self.assertEqual(by_model["model-c"]["hil_status"], "pass")
        self.assertEqual(transport.started_models, ["model-a", "model-c"])
        self.assertEqual(transport.cleanup_models, ["model-a", "model-b", "model-c"])

    def test_exit_255_marks_current_and_unstarted_models_as_infrastructure_failure(self) -> None:
        transport = FakeBoardTransport({"model-b": {"mkdir": "disconnect"}})
        returncode, artifacts, _, _, _ = self.run_main(
            ["model-a", "model-b", "model-c"], transport
        )
        results = self.merged_results(artifacts)
        self.assertEqual([entry["hil_status"] for entry in results], [
            "pass", "fail_infrastructure", "fail_infrastructure"
        ])
        self.assertEqual(returncode, 1)
        self.assertEqual(transport.started_models, ["model-a"])
        self.assertEqual(transport.cleanup_models, ["model-a", "model-b"])

    def test_cleanup_is_best_effort_at_each_failure_point(self) -> None:
        cases = (
            {"mkdir": "fail", "cleanup": "fail"},
            {"scp": "fail", "cleanup": "fail"},
            {"benchmark": "fail", "retrieve": "missing", "cleanup": "fail"},
            {"retrieve": "fail", "cleanup": "fail"},
            {"retrieve": "malformed", "cleanup": "fail"},
            {"scp": "fail", "cleanup": "raise"},
        )
        for behavior in cases:
            with self.subTest(behavior=behavior):
                transport = FakeBoardTransport({"model-a": behavior})
                returncode, artifacts, _, _, credential_paths = self.run_main(
                    ["model-a"], transport
                )
                self.assertEqual(returncode, 1)
                result = self.merged_results(artifacts)[0]
                self.assertEqual(result["hil_status"], "fail_inference")
                self.assertEqual(transport.cleanup_models, ["model-a"])
                self.assertNotIn("cleanup failed", result.get("fail_reason", ""))
                self.assertTrue(all(not path.exists() for path in credential_paths))

    def test_missing_malformed_wrong_identity_and_incomplete_results_are_structured_failures(self) -> None:
        for action in (
            "missing",
            "malformed",
            "wrong_model",
            "incomplete",
            "incomplete_nested",
        ):
            with self.subTest(action=action):
                transport = FakeBoardTransport({"model-a": {"retrieve": action}})
                _, artifacts, _, _, _ = self.run_main(["model-a"], transport)
                result = self.merged_results(artifacts)[0]
                self.assertEqual(result["model"], "model-a")
                self.assertEqual(result["hil_status"], "fail_inference")
                self.assertIn("fail_reason", result)
                self.assertEqual(transport.cleanup_models, ["model-a"])

    def test_incomplete_handoff_skips_without_transport_and_later_model_runs(self) -> None:
        transport = FakeBoardTransport()
        returncode, artifacts, _, _, _ = self.run_main(
            ["model-a", "model-b"], transport, incomplete={"model-a"}
        )
        self.assertEqual(returncode, 1)
        results = self.merged_results(artifacts)
        self.assertEqual(results[0]["hil_status"], "skipped")
        self.assertEqual(results[0]["skip_reason"], "missing_stage3_artifact")
        self.assertEqual(results[1]["hil_status"], "pass")
        self.assertNotIn("model-a", transport.transferred_models)
        self.assertNotIn("model-a", transport.cleanup_models)
        self.assertEqual(transport.started_models, ["model-b"])

    def test_malformed_handoff_skips_and_later_model_runs(self) -> None:
        transport = FakeBoardTransport()
        _, artifacts, _, _, _ = self.run_main(
            ["model-a", "model-b"], transport, malformed_manifest={"model-a"}
        )
        results = self.merged_results(artifacts)
        self.assertEqual(results[0]["hil_status"], "skipped")
        self.assertIn("invalid_manifest", results[0]["hil_reason"])
        self.assertEqual(results[1]["hil_status"], "pass")
        self.assertEqual(transport.started_models, ["model-b"])

    def test_nonzero_remote_exit_cannot_become_pass(self) -> None:
        transport = FakeBoardTransport({"model-a": {"benchmark": "fail"}})
        returncode, artifacts, _, _, _ = self.run_main(["model-a"], transport)
        self.assertEqual(returncode, 1)
        result = self.merged_results(artifacts)[0]
        self.assertEqual(result["hil_status"], "fail_inference")
        self.assertIn("exited nonzero", result["hil_reason"])

    def test_nonpassing_remote_result_requires_reason(self) -> None:
        transport = FakeBoardTransport(
            {"model-a": {"retrieve": "failure_without_reason"}}
        )
        _, artifacts, _, _, _ = self.run_main(["model-a"], transport)
        result = self.merged_results(artifacts)[0]
        self.assertEqual(result["hil_status"], "fail_inference")
        self.assertIn("hil_reason", result["fail_reason"])

    def test_remote_failure_reason_is_printed_to_ci_log(self) -> None:
        transport = FakeBoardTransport(
            {"model-a": {"retrieve": "failure_with_reason"}}
        )
        returncode, _, stdout, _, _ = self.run_main(["model-a"], transport)
        self.assertEqual(returncode, 1)
        self.assertIn('"hil_status": "fail_driver_import"', stdout)
        self.assertIn('"hil_reason": "No module named \'pynq\'"', stdout)
        self.assertIn('"fail_reason": "No module named \'pynq\'"', stdout)

    def test_invalid_benchmark_config_makes_no_remote_calls(self) -> None:
        invalid_values = {
            "HIL_WARMUP_ITERATIONS": "-1",
            "HIL_LATENCY_ITERATIONS": "0",
            "HIL_THROUGHPUT_DURATION_S": "nan",
            "HIL_IDLE_WINDOW_S": "0",
            "HIL_POWER_INTERVAL_S": "-0.1",
            "HIL_POWER_COVERAGE_OVERRIDE": "whole-board",
        }
        for variable, value in invalid_values.items():
            with self.subTest(variable=variable):
                transport = FakeBoardTransport()
                returncode, artifacts, _, _, _ = self.run_main(
                    ["model-a"], transport, environment_overrides={variable: value}
                )
                self.assertEqual(returncode, 1)
                self.assertEqual(transport.calls, [])
                result = self.merged_results(artifacts)[0]
                self.assertEqual(result["hil_status"], "fail_infrastructure")
                self.assertTrue(result["hil_reason"])

    def test_empty_optional_remote_values_use_defaults(self) -> None:
        transport = FakeBoardTransport()
        self.run_main(
            ["model-a"],
            transport,
            environment_overrides={
                "ZCU102_REMOTE_PYTHON": "",
                "ZCU102_REMOTE_BASE": "",
            },
        )
        mkdir_argv = next(
            shlex.split(argv[-1])
            for argv in transport.calls
            if argv[0] == "ssh" and shlex.split(argv[-1])[:2] == ["mkdir", "-p"]
        )
        remote_argv = next(
            shlex.split(argv[-1])
            for argv in transport.calls
            if argv[0] == "ssh" and "--model" in argv[-1]
        )
        benchmark_argv = transport.benchmark_argv(remote_argv)
        self.assertTrue(mkdir_argv[2].startswith("hls4ml_hil/"))
        self.assertEqual(benchmark_argv[5], "python3")

    def test_remote_python_override_is_safely_quoted_inside_login_shell(self) -> None:
        transport = FakeBoardTransport()
        interpreter = "/opt/pynq env/bin/python3; echo unsafe"
        self.run_main(
            ["model-a"],
            transport,
            environment_overrides={"ZCU102_REMOTE_PYTHON": interpreter},
        )
        ssh_argv = next(
            argv
            for argv in transport.calls
            if argv[0] == "ssh" and "--model" in argv[-1]
        )
        remote_argv = shlex.split(ssh_argv[-1])
        benchmark_argv = transport.benchmark_argv(remote_argv)
        self.assertEqual(remote_argv[:2], ["bash", "-lc"])
        self.assertEqual(benchmark_argv[5], interpreter)
        self.assertEqual(benchmark_argv.count(interpreter), 1)
        self.assertNotIn("sudo", benchmark_argv)


if __name__ == "__main__":
    unittest.main()
