from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import vitis_tools


class VitisToolsTests(unittest.TestCase):
    def test_require_tool_rejects_missing_executable(self) -> None:
        with mock.patch.object(vitis_tools.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Required Vitis executable"):
                vitis_tools.require_tool("v++")

    def test_run_command_preserves_argv_cwd_and_check(self) -> None:
        cwd = Path("build/work")
        command = ["v++", "-c", "--mode", "hls"]
        with mock.patch.object(vitis_tools.subprocess, "run") as run:
            vitis_tools.run_command(command, cwd, "C synthesis")
        run.assert_called_once_with(command, cwd=cwd, check=True)

    def test_generated_top_reads_trimmed_syn_top(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "hls.cfg"
            config.write_text("other=value\n syn.top = demo_axi \n", encoding="utf-8")
            self.assertEqual(vitis_tools.generated_top(config), "demo_axi")

    def test_generated_top_rejects_missing_or_empty_syn_top(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "hls.cfg"
            config.write_text("syn.top =   \nother=value\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "has no syn.top value"):
                vitis_tools.generated_top(config)

    def test_verify_fifo_sizing_disabled_accepts_false(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "hls.cfg"
            config.write_text("cosim.enable_fifo_sizing=false\n", encoding="utf-8")
            vitis_tools.verify_fifo_sizing_disabled(config)

    def test_verify_fifo_sizing_disabled_rejects_missing_file_and_value(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "hls.cfg"
            with self.assertRaises(FileNotFoundError):
                vitis_tools.verify_fifo_sizing_disabled(config)
            config.write_text("cosim.enable_fifo_sizing=true\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must contain"):
                vitis_tools.verify_fifo_sizing_disabled(config)

    def test_write_fifo_depth_artifact_preserves_validated_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "fifo_depths.json"
            artifact = root / "fifo_depth.json"
            native.write_text(
                json.dumps({"fifo_a": {"optimized": 7}, "fifo_b": {"optimized": 0}}),
                encoding="utf-8",
            )
            result = vitis_tools.write_fifo_depth_artifact(native, artifact)
            self.assertEqual(result, {"fifo_a": 7, "fifo_b": 0})
            self.assertEqual(json.loads(artifact.read_text()), result)

    def test_write_fifo_depth_artifact_rejects_invalid_reports(self) -> None:
        invalid_reports = (
            "not json",
            "[]",
            json.dumps({"fifo": {"optimized": True}}),
            json.dumps({"fifo": {"optimized": -1}}),
            json.dumps({"fifo": {"optimized": "7"}}),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "fifo_depths.json"
            artifact = root / "fifo_depth.json"
            for payload in invalid_reports:
                with self.subTest(payload=payload):
                    native.write_text(payload, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        vitis_tools.write_fifo_depth_artifact(native, artifact)


if __name__ == "__main__":
    unittest.main()
