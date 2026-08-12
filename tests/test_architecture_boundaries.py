from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
CI_DIR = REPO_ROOT / "ci"
ROOT_BUILD = REPO_ROOT / "hls4ml_build.py"
PIPELINE_GENERATOR = CI_DIR / "generate_child_pipeline.py"

STAGE_ENTRYPOINTS = {
    "csynth_stage.py",
    "fifo_opt_stage.py",
    "cosim_stage.py",
    "implement_stage.py",
}

HELPERS = {
    "vitis_tools.py",
    "testbench_data.py",
    "build_metadata.py",
    "project_restore.py",
    "model_graph.py",
    "hil_export.py",
    "report_parsers.py",
    "hil_handoff.py",
    "hil_ssh.py",
    "runtime_config.py",
}


def parsed(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def functions(path: Path) -> set[str]:
    return {
        node.name
        for node in parsed(path).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def imports(path: Path) -> set[str]:
    result: set[str] = set()
    for node in ast.walk(parsed(path)):
        if isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            result.add(node.module)
    return result


def literal_assignments(path: Path) -> dict[str, object]:
    result: dict[str, object] = {}
    for node in parsed(path).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            result[target.id] = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
    return result


class ArchitectureBoundaryTests(unittest.TestCase):
    def test_root_owns_only_stage1_functions(self) -> None:
        self.assertEqual(
            functions(ROOT_BUILD),
            {"configure_common", "parse_args", "stage1_tolerances", "main"},
        )
        source = ROOT_BUILD.read_text(encoding="utf-8")
        for obsolete_symbol in (
            "synthesize_after_csim",
            "optimize_fifos_after_synth",
            "package_and_cosim_after_synth",
            "implement_after_cosim",
        ):
            self.assertNotIn(obsolete_symbol, source)
        for obsolete_flag in (
            "--csynth-from-csim",
            "--fifo-opt-after-synth",
            "--package-cosim-after-synth",
            "--implement-after-cosim",
        ):
            self.assertNotIn(obsolete_flag, source)

    def test_no_ci_module_imports_root(self) -> None:
        for path in sorted(CI_DIR.glob("*.py")):
            with self.subTest(module=path.name):
                imported = imports(path)
                self.assertNotIn("hls4ml_build", imported)
                self.assertFalse(
                    any(name.startswith("hls4ml_build.") for name in imported)
                )

    def test_stage_entrypoints_exist_and_define_main(self) -> None:
        stage_modules = {f"ci.{Path(name).stem}" for name in STAGE_ENTRYPOINTS}
        for filename in STAGE_ENTRYPOINTS:
            path = CI_DIR / filename
            with self.subTest(module=filename):
                self.assertTrue(path.is_file())
                self.assertIn("main", functions(path))
                self.assertTrue(imports(path).isdisjoint(stage_modules))

    def test_helpers_have_no_cli_main_or_argparse(self) -> None:
        stage_modules = {f"ci.{Path(name).stem}" for name in STAGE_ENTRYPOINTS}
        for filename in HELPERS:
            path = CI_DIR / filename
            with self.subTest(module=filename):
                self.assertNotIn("main", functions(path))
                self.assertNotIn("argparse", imports(path))
                self.assertTrue(imports(path).isdisjoint(stage_modules))

    def test_generated_pipeline_command_ownership(self) -> None:
        assignments = literal_assignments(PIPELINE_GENERATOR)
        self.assertIn("../../hls4ml_build.py --csim", assignments["CSIM_CMD"])
        self.assertEqual(assignments["CSYNTH_CMD"], "python3 -u ../../ci/csynth_stage.py")
        self.assertEqual(assignments["FIFO_OPT_CMD"], "python3 -u ../../ci/fifo_opt_stage.py")
        self.assertEqual(assignments["PACKAGE_COSIM_CMD"], "python3 -u ../../ci/cosim_stage.py")
        self.assertEqual(
            assignments["IMPLEMENTATION_CMD"],
            "python3 -u ../../ci/implement_stage.py",
        )
        source = PIPELINE_GENERATOR.read_text(encoding="utf-8")
        compare_start = source.index('"compare_models:"')
        compare_end = source.index('"hil_run:"', compare_start)
        self.assertIn('"  when: always"', source[compare_start:compare_end])

    def test_cleaned_ci_import_graph_has_no_cycles(self) -> None:
        cleaned = STAGE_ENTRYPOINTS | HELPERS
        graph: dict[str, set[str]] = {}
        for filename in cleaned:
            module = f"ci.{Path(filename).stem}"
            graph[module] = {
                imported
                for imported in imports(CI_DIR / filename)
                if imported in {f"ci.{Path(name).stem}" for name in cleaned}
            }

        def visit(module: str, active: set[str], complete: set[str]) -> None:
            if module in active:
                self.fail(f"Circular ci import involving {module}")
            if module in complete:
                return
            active.add(module)
            for dependency in graph[module]:
                visit(dependency, active, complete)
            active.remove(module)
            complete.add(module)

        complete: set[str] = set()
        for module in graph:
            visit(module, set(), complete)


if __name__ == "__main__":
    unittest.main()
