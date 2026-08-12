from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from ci.check_artifact_size import curated_artifact_size_bytes, main


class ArtifactSizeTests(unittest.TestCase):
    @staticmethod
    def _write(path: Path, size: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)

    def _build_project(self, root: Path) -> None:
        # One representative file per COSIM_ARTIFACT_KEEP_GLOBS entry - 13
        # files of 100 bytes each, so a correct sum is exactly 1300 bytes.
        kept = [
            "export/axi_stream_driver.py",
            "tb_data/tb_input_features.dat",
            "firmware/myproject.h",
            "myproject_test.cpp",
            "hls_kernel_config.cfg",
            "vitis_workspace/system_link/link_system.sh",
            "vitis_workspace/proj/vitis-comp.json",
            "vitis_workspace/proj/vitis_unified_project/top.xo",
            "vitis_workspace/proj/vitis_unified_project/hls/syn/report/csynth.rpt",
            "vitis_workspace/proj/vitis_unified_project/hls/sim/report/cosim.rpt",
            "vitis_workspace/proj/vitis_unified_project/logs/v++.log",
            "vitis_workspace/proj/vitis_unified_project/reports/hls_compile.rpt",
            "vitis_workspace/proj/vitis_unified_project/link_summary",
        ]
        for relative in kept:
            self._write(root / relative, 100)

        # Should never be counted: the *.backup.log exclude, and Vitis
        # build scratch the keep-list is deliberately anchored to skip -
        # including the nested hls/impl/*/hls_files/hls/... copy Vitis
        # embeds inside the packaged IP, which a loosely-anchored pattern
        # would have swept back in.
        skipped = [
            "vitis_workspace/proj/vitis_unified_project/logs/v++.backup.log",
            "vitis_workspace/proj/vitis_unified_project/hls/.autopilot/db/a.mon",
            "vitis_workspace/proj/vitis_unified_project/hls/sim/wrapc/wrapc.cpp",
            "vitis_workspace/proj/vitis_unified_project/hls/impl/ip/hls_files/"
            "hls/syn/report/csynth.rpt",
        ]
        for relative in skipped:
            self._write(root / relative, 100_000)

    def test_curated_size_matches_keep_list_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._build_project(root)
            self.assertEqual(curated_artifact_size_bytes(root), 1300)

    def test_main_passes_under_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._build_project(root)
            with mock.patch(
                "sys.argv", ["check_artifact_size.py", "--project-dir", str(root)]
            ):
                self.assertEqual(main(), 0)

    def test_main_fails_over_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._build_project(root)
            with mock.patch(
                "sys.argv", ["check_artifact_size.py", "--project-dir", str(root)]
            ), mock.patch(
                "ci.check_artifact_size.COSIM_ARTIFACT_SIZE_BUDGET_MB", 0
            ):
                self.assertEqual(main(), 1)

    def test_warn_only_passes_over_recursive_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write(root / "large/scratch.bin", 100)
            captured = io.StringIO()
            with mock.patch(
                "sys.argv",
                [
                    "check_artifact_size.py",
                    "--project-dir",
                    str(root),
                    "--recursive",
                    "--warn-only",
                ],
            ), mock.patch(
                "ci.check_artifact_size.FIFO_ARTIFACT_WARNING_MB", 0
            ), redirect_stdout(captured):
                self.assertEqual(main(), 0)
            self.assertIn("WARNING:", captured.getvalue())
            self.assertIn("upload will continue", captured.getvalue())

    def test_warn_only_reports_recursive_size_under_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write(root / "small/artifact.bin", 100)
            captured = io.StringIO()
            with mock.patch(
                "sys.argv",
                [
                    "check_artifact_size.py",
                    "--project-dir",
                    str(root),
                    "--recursive",
                    "--warn-only",
                ],
            ), mock.patch(
                "ci.check_artifact_size.FIFO_ARTIFACT_WARNING_MB", 1
            ), redirect_stdout(captured):
                self.assertEqual(main(), 0)
            self.assertIn("recursive FIFO artifact size", captured.getvalue())
            self.assertNotIn("WARNING:", captured.getvalue())

    def test_failure_output_names_the_largest_offenders(self) -> None:
        # GitLab doesn't upload artifacts from a failed job (artifacts:when
        # defaults to on_success), so this log is the only diagnostic a
        # tripped budget leaves behind - it must name real files.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._build_project(root)
            self._write(
                root / "vitis_workspace/proj/vitis_unified_project/top.xo", 5000
            )
            captured = io.StringIO()
            with mock.patch(
                "sys.argv", ["check_artifact_size.py", "--project-dir", str(root)]
            ), mock.patch(
                "ci.check_artifact_size.COSIM_ARTIFACT_SIZE_BUDGET_MB", 0
            ), redirect_stdout(captured):
                self.assertEqual(main(), 1)
            output = captured.getvalue()
            self.assertIn("Largest files counted against the budget:", output)
            self.assertIn("vitis_unified_project/top.xo", output)


if __name__ == "__main__":
    unittest.main()
