from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ci.project_restore import (
    config_referenced_paths,
    relocate_text_file,
    validate_continuation_project,
)


class ProjectRestoreTests(unittest.TestCase):
    def make_continuation_project(self, root: Path, project: str = "demo_project") -> Path:
        output = root / "hls4ml_project_demo_unified"
        workspace = output / "vitis_workspace"
        hls_work_dir = workspace / project
        for name in (
            "hls_kernel_config.cfg",
            "hls_kernel_config_csim.cfg",
            "hls_kernel_config_cosim.cfg",
            "myproject_test.cpp",
        ):
            (output / name).parent.mkdir(parents=True, exist_ok=True)
            (output / name).write_text("fixture\n", encoding="utf-8")
        for directory in (
            output / "firmware",
            output / "tb_data",
            hls_work_dir / "vitis_unified_project",
            workspace / "zcu102/tcl_scripts",
            output / "export",
            workspace / "system_link",
        ):
            directory.mkdir(parents=True, exist_ok=True)
        (hls_work_dir / "vitis-comp.json").write_text("{}\n", encoding="utf-8")
        (workspace / "system_link/link_system.sh").write_text("fixture\n", encoding="utf-8")
        (workspace / "system_link/link_system.cfg").write_text("fixture\n", encoding="utf-8")
        (output / "export/axi_stream_driver.py").write_text("fixture\n", encoding="utf-8")
        return output

    def test_relocate_text_file_replaces_only_recorded_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_root = root / "old"
            new_root = root / "new"
            config = root / "config.cfg"
            config.write_text(
                f"syn.file={old_root}/firmware/top.cpp\nother=/unrelated/old/path\n",
                encoding="utf-8",
            )
            relocate_text_file(config, old_root, new_root)
            self.assertEqual(
                config.read_text(encoding="utf-8"),
                f"syn.file={new_root}/firmware/top.cpp\nother=/unrelated/old/path\n",
            )

    def test_relocate_text_file_equal_roots_leaves_content_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.cfg"
            path.write_text("syn.file=/same/top.cpp\n", encoding="utf-8")
            relocate_text_file(path, Path("/same"), Path("/same"))
            self.assertEqual(path.read_text(encoding="utf-8"), "syn.file=/same/top.cpp\n")

    def test_relocate_text_file_requires_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.cfg"
            with self.assertRaisesRegex(FileNotFoundError, "Required generated configuration"):
                relocate_text_file(missing, Path("/old"), Path("/new"))

    def test_config_referenced_paths_parses_supported_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / name for name in ("syn.cpp", "syn_flags.cpp", "tb.cpp", "tb_flags.cpp")]
            config = root / "config.cfg"
            config.write_text(
                "\n# comment\n"
                f"syn.file={paths[0]}\n"
                f"syn.file_cflags={paths[1]},-std=c++0x\n"
                f"tb.file={paths[2]}\n"
                f"tb.file_cflags={paths[3]},-O2\n"
                "syn.top=demo\n"
                "unrelated=value\n",
                encoding="utf-8",
            )
            self.assertEqual(config_referenced_paths(config), paths)

    def test_missing_referenced_file_remains_detectable_by_caller(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "existing.cpp"
            missing = root / "missing.cpp"
            existing.write_text("fixture\n", encoding="utf-8")
            config = root / "config.cfg"
            config.write_text(
                f"syn.file={existing}\ntb.file={missing}\n", encoding="utf-8"
            )
            missing_references = [
                path for path in config_referenced_paths(config) if not path.exists()
            ]
            self.assertEqual(missing_references, [missing])

    def test_validate_continuation_project_returns_stage_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.make_continuation_project(Path(directory))
            hls_work_dir, hls_exec_dir, linker_dir = validate_continuation_project(
                output, "demo_project"
            )
            self.assertEqual(hls_work_dir, output / "vitis_workspace/demo_project")
            self.assertEqual(hls_exec_dir, hls_work_dir / "vitis_unified_project")
            self.assertEqual(linker_dir, output / "vitis_workspace/system_link")

    def test_validate_continuation_project_reports_missing_structure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.make_continuation_project(Path(directory))
            missing = output / "vitis_workspace/system_link/link_system.cfg"
            missing.unlink()
            with self.assertRaisesRegex(FileNotFoundError, str(missing)):
                validate_continuation_project(output, "demo_project")


if __name__ == "__main__":
    unittest.main()
