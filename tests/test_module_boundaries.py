from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
CI_DIR = REPO_ROOT / "ci"
ROOT_BUILD = REPO_ROOT / "hls4ml_build.py"

STAGE_ENTRYPOINTS = {
    "csynth_stage.py": "CSYNTH_CMD",
    "fifo_opt_stage.py": "FIFO_OPT_CMD",
    "cosim_stage.py": "PACKAGE_COSIM_CMD",
    "implement_stage.py": "IMPLEMENTATION_CMD",
}

EXTRACTED_HELPERS = {
    "build_metadata.py",
    "hil_export.py",
    "model_graph.py",
    "project_restore.py",
    "report_parsers.py",
    "testbench_data.py",
    "vitis_tools.py",
}


def parsed(path: Path) -> ast.Module:
    """Parse one repository Python module."""
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def top_level_functions(path: Path) -> set[str]:
    """Return functions directly owned by one module."""
    return {
        node.name
        for node in parsed(path).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def imported_modules(path: Path) -> set[str]:
    """Return absolute module names imported by one module."""
    modules: set[str] = set()
    for node in ast.walk(parsed(path)):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


class ModuleBoundaryTests(unittest.TestCase):
    def test_root_owns_only_stage1_functions(self) -> None:
        self.assertEqual(
            top_level_functions(ROOT_BUILD),
            {"configure_common", "parse_args", "stage1_tolerances", "main"},
        )
        source = ROOT_BUILD.read_text(encoding="utf-8")
        for removed_flag in (
            "--csynth-from-csim",
            "--fifo-opt-after-synth",
            "--package-cosim-after-synth",
            "--implement-after-cosim",
        ):
            self.assertNotIn(removed_flag, source)

    def test_no_ci_production_module_imports_root(self) -> None:
        for path in sorted(CI_DIR.glob("*.py")):
            with self.subTest(module=path.name):
                imports = imported_modules(path)
                self.assertNotIn("hls4ml_build", imports)
                self.assertFalse(
                    any(module.startswith("hls4ml_build.") for module in imports)
                )

    def test_stage_entrypoints_have_main_and_depend_only_downward(self) -> None:
        for filename in STAGE_ENTRYPOINTS:
            path = CI_DIR / filename
            with self.subTest(module=filename):
                self.assertIn("main", top_level_functions(path))
                imports = imported_modules(path)
                self.assertNotIn("hls4ml_build", imports)
                self.assertFalse(
                    any(module.startswith("ci.") and module.endswith("_stage") for module in imports)
                )

    def test_extracted_helpers_are_not_stage_entrypoints(self) -> None:
        stage_modules = {f"ci.{Path(name).stem}" for name in STAGE_ENTRYPOINTS}
        for filename in EXTRACTED_HELPERS:
            path = CI_DIR / filename
            with self.subTest(module=filename):
                self.assertNotIn("main", top_level_functions(path))
                self.assertTrue(imported_modules(path).isdisjoint(stage_modules))

    def test_generated_pipeline_owns_each_stage_explicitly(self) -> None:
        source = (CI_DIR / "generate_child_pipeline.py").read_text(encoding="utf-8")
        expected_commands = {
            "CSIM_CMD": "../../hls4ml_build.py --csim",
            "CSYNTH_CMD": "../../ci/csynth_stage.py",
            "FIFO_OPT_CMD": "../../ci/fifo_opt_stage.py",
            "PACKAGE_COSIM_CMD": "../../ci/cosim_stage.py",
            "IMPLEMENTATION_CMD": "../../ci/implement_stage.py",
        }
        for constant, command in expected_commands.items():
            with self.subTest(constant=constant):
                self.assertIn(constant, source)
                self.assertIn(command, source)
        self.assertIn('"  when: always",', source)


if __name__ == "__main__":
    unittest.main()
