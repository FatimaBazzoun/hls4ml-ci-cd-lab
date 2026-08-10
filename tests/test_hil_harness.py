from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ci import hil_harness


class HilHarnessTests(unittest.TestCase):
    def make_vendor(self, root: Path) -> Path:
        vendor = root / "vendor"
        upstream = vendor / "upstream"
        upstream.mkdir(parents=True)
        metadata = {
            "project": hil_harness.HARNESS_PROJECT,
            "upstream_url": hil_harness.HARNESS_PROJECT_URL,
            "revision": hil_harness.HARNESS_PINNED_REVISION,
        }
        (vendor / "UPSTREAM.json").write_text(json.dumps(metadata), encoding="utf-8")
        runtime_provenance = dict(metadata, delivery="vendored_snapshot")
        (vendor / "harness_provenance.json").write_text(
            json.dumps(runtime_provenance), encoding="utf-8"
        )
        sources = {
            "power_monitor_og.c": "/* monitor */\n",
            "power_log_io.py": "# log loader\n",
            "analyze_synced_power.py": "# analyzer\n",
        }
        manifest_lines = []
        for name, content in sources.items():
            path = upstream / name
            path.write_text(content, encoding="utf-8")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest_lines.append(f"{digest}  upstream/{name}")
        (vendor / "MANIFEST.sha256").write_text(
            "\n".join(manifest_lines) + "\n", encoding="utf-8"
        )
        return vendor

    def test_real_vendored_revision_and_hashes_verify(self) -> None:
        metadata = hil_harness.verify_vendor_snapshot()
        self.assertEqual(metadata["revision"], hil_harness.HARNESS_PINNED_REVISION)
        result = hil_harness.provenance().as_dict()
        self.assertEqual(result["revision"], hil_harness.HARNESS_PINNED_REVISION)
        self.assertEqual(result["provider"], "edge_spaice_deployment_scripts")
        self.assertEqual(result["delivery"], "vendored_snapshot")

    def test_wrong_revision_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vendor = self.make_vendor(Path(directory))
            metadata_path = vendor / "UPSTREAM.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["revision"] = "0" * 40
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(hil_harness.HarnessIntegrityError, "does not match"):
                hil_harness.verify_vendor_snapshot(vendor)

    def test_missing_vendor_directory_and_required_file_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            with self.assertRaises(hil_harness.HarnessUnavailableError):
                hil_harness.verify_vendor_snapshot(missing)

            vendor = self.make_vendor(Path(directory))
            (vendor / "upstream/power_log_io.py").unlink()
            with self.assertRaisesRegex(hil_harness.HarnessUnavailableError, "missing"):
                hil_harness.runtime_payload(vendor)

    def test_corrupted_manifested_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vendor = self.make_vendor(Path(directory))
            (vendor / "upstream/power_log_io.py").write_text(
                "# corrupted\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(hil_harness.HarnessIntegrityError, "SHA-256"):
                hil_harness.verify_vendor_snapshot(vendor)

    def test_runtime_payload_is_explicit_deterministic_and_non_recursive(self) -> None:
        payload = hil_harness.runtime_payload()
        destinations = [entry.remote_relative_path for entry in payload]
        self.assertEqual(
            destinations,
            [
                "cern_harness/power_monitor_og.c",
                "cern_harness/power_log_io.py",
                "cern_harness/analyze_synced_power.py",
                "cern_harness/harness_provenance.json",
            ],
        )
        source_names = {entry.source.name for entry in payload}
        self.assertNotIn("README.md", source_names)
        self.assertNotIn("log_run.txt", source_names)
        self.assertFalse(any("power_logs" in str(entry.source) for entry in payload))
        self.assertFalse(any(".git" in str(entry.source) for entry in payload))
        self.assertFalse(any("benchmark_repo" in str(entry.source) for entry in payload))
        self.assertTrue(all(not Path(entry.remote_relative_path).is_absolute() for entry in payload))

    def test_marker_writer_uses_cern_monotonic_csv_format(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "markers.csv"
            ticks = iter([101, 202])
            with hil_harness.MarkerWriter(path, lambda: next(ticks)) as writer:
                writer.mark(7, "start")
                writer.mark(7, "end")
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "iteration,phase,t_mono_ns\n7,start,101\n7,end,202\n",
            )

    def test_pinned_cern_analyzer_is_actually_used_with_logged_total(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            power_log = root / "power.txt"
            markers = root / "power.markers.csv"
            power_log.write_text(
                "PS Power, PL Power, MGT Power, Total Power, t_mono_ns\n"
                "1.0, 2.0, 3.0, 6.0, 100\n"
                "2.0, 3.0, 4.0, 9.0, 200\n"
                "99.0, 99.0, 99.0, 297.0, 300\n",
                encoding="utf-8",
            )
            markers.write_text(
                "iteration,phase,t_mono_ns\n0,start,100\n0,end,200\n",
                encoding="utf-8",
            )
            result = hil_harness.analyze_synced(
                hil_harness.vendor_root() / "upstream", power_log, markers
            )
            self.assertEqual(result.n_inferences, 1)
            self.assertEqual(result.n_samples, 2)
            self.assertEqual(result.average_power_w, 7.5)
            self.assertEqual(result.average_ps_w, 1.5)
            self.assertEqual(result.average_pl_w, 2.5)
            self.assertEqual(result.average_mgt_w, 3.5)

    def test_monitor_compiles_and_launches_pinned_c_source_with_argv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "power_monitor_og.c"
            source.write_text("/* pinned monitor */\n", encoding="utf-8")
            binary = root / "power_monitor_og"
            calls = []

            def fake_run(argv, **kwargs):
                calls.append((argv, kwargs))
                binary.write_text("binary", encoding="utf-8")
                binary.chmod(0o700)
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            class FakeProcess:
                returncode = 0

                def poll(self):
                    return 0

                def communicate(self):
                    return "", ""

            popen_calls = []

            def fake_popen(argv, **kwargs):
                popen_calls.append((argv, kwargs))
                (root / "power.txt").write_text("log", encoding="utf-8")
                return FakeProcess()

            session = hil_harness.PowerMonitorSession(
                root, root / "power.txt", run=fake_run, popen=fake_popen
            )
            session.start()
            session.stop()
            self.assertEqual(calls[0][0][:4], ["gcc", "-Wall", "-o", str(binary)])
            self.assertEqual(calls[0][0][4], str(source))
            self.assertEqual(
                popen_calls[0][0],
                [str(binary), "-n", "10000", "-o", str(root / "power.txt"), "-t", "0"],
            )
            self.assertNotIn("shell", popen_calls[0][1])

    def test_synchronized_measurement_runs_monitor_markers_and_cern_analyzer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            upstream = hil_harness.vendor_root() / "upstream"
            shutil.copyfile(upstream / "power_log_io.py", runtime / "power_log_io.py")
            shutil.copyfile(
                upstream / "analyze_synced_power.py", runtime / "analyze_synced_power.py"
            )
            lifecycle = []

            class FakeSession:
                def __init__(self, _runtime, power_log):
                    self.power_log = power_log

                def start(self):
                    lifecycle.append("start")

                def stop(self):
                    lifecycle.append("stop")
                    self.power_log.write_text(
                        "PS Power, PL Power, MGT Power, Total Power, t_mono_ns\n"
                        "1.0, 2.0, 3.0, 6.0, 150\n"
                        "2.0, 3.0, 4.0, 9.0, 350\n"
                        "0.0, 0.0, 0.0, 0.0, 500\n",
                        encoding="utf-8",
                    )

            ticks = iter([100, 200, 250, 300, 400, 450])

            def throughput_runner(mark):
                mark(0, "start")
                mark(0, "end")
                return {"samples_per_second": 12.0}

            throughput, power = hil_harness.measure_synchronized_power(
                runtime,
                idle_window_s=1.0,
                throughput_runner=throughput_runner,
                sleep=lambda _duration: None,
                clock_ns=lambda: next(ticks),
                session_factory=FakeSession,
            )
            self.assertEqual(lifecycle, ["start", "stop"])
            self.assertEqual(throughput["samples_per_second"], 12.0)
            self.assertEqual(power["idle_mean_w"], 6.0)
            self.assertEqual(power["active_mean_w"], 9.0)
            self.assertEqual(power["dynamic_mean_w"], 3.0)
            self.assertEqual(power["active_ps_w"], 2.0)
            self.assertEqual(power["active_pl_w"], 3.0)
            self.assertEqual(power["active_mgt_w"], 4.0)
            self.assertTrue(power["accepted_for_efficiency"])
            self.assertFalse(power["total_board_power_confirmed"])

    def test_obsolete_placeholder_interfaces_are_absent(self) -> None:
        self.assertFalse(hasattr(hil_harness, "OverlayProvider"))
        self.assertFalse(hasattr(hil_harness, "LocalDriverProvider"))


if __name__ == "__main__":
    unittest.main()
