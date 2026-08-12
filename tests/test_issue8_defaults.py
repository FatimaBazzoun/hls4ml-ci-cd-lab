from __future__ import annotations

import ast
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
ISSUE8_VARIABLES = {
    "TEST_MODELS",
    "REUSE_FACTOR",
    "CLOCK_PERIOD_NS",
    "SKIP_COSIM",
    "SKIP_HIL",
    "TARGET_BOARD",
    "PROFILING_FIFO_DEPTH",
}


class Issue8DefaultBehaviorTests(unittest.TestCase):
    def generated_pipeline(self) -> dict:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ci_artifacts").mkdir()
            (root / "ci_artifacts/models_to_test.txt").write_text(
                "models/demo.h5\n", encoding="utf-8"
            )
            env = {key: value for key, value in os.environ.items() if key not in ISSUE8_VARIABLES}
            subprocess.run(
                ["python3", str(ROOT / "ci/generate_child_pipeline.py")],
                cwd=root,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            return yaml.safe_load(
                (root / "ci_artifacts/model-child-pipeline.yml").read_text(
                    encoding="utf-8"
                )
            )

    def test_default_pipeline_commands_dependencies_and_failure_policy(self) -> None:
        pipeline = self.generated_pipeline()
        jobs = {
            "csim_demo": "hls4ml_build.py --csim",
            "csynth_demo": "ci/csynth_stage.py",
            "fifo_opt_demo": "ci/fifo_opt_stage.py",
            "cosim_demo": "ci/cosim_stage.py",
            "implementation_demo": "ci/implement_stage.py",
        }
        for job_name, command in jobs.items():
            self.assertIn(command, "\n".join(pipeline[job_name]["script"]))
        self.assertEqual(pipeline["csynth_demo"]["needs"][-1]["job"], "csim_demo")
        self.assertEqual(pipeline["fifo_opt_demo"]["needs"][-1]["job"], "csynth_demo")
        self.assertEqual(pipeline["cosim_demo"]["needs"][-1]["job"], "fifo_opt_demo")
        self.assertEqual(
            pipeline["implementation_demo"]["needs"][-1]["job"], "cosim_demo"
        )
        self.assertNotIn("allow_failure", pipeline["csim_demo"])
        self.assertNotIn("allow_failure", pipeline["csynth_demo"])
        self.assertNotIn("allow_failure", pipeline["fifo_opt_demo"])
        self.assertTrue(pipeline["cosim_demo"]["allow_failure"])
        self.assertTrue(pipeline["implementation_demo"]["allow_failure"])
        self.assertEqual(pipeline["compare_models"]["when"], "always")
        self.assertEqual(pipeline["hil_run"]["script"], ["python3 ci/hil_run.py"])

    def test_default_artifact_handoffs_remain_present(self) -> None:
        pipeline = self.generated_pipeline()
        self.assertIn("results/demo/", pipeline["fifo_opt_demo"]["artifacts"]["paths"])
        self.assertTrue(
            any(path.endswith("vitis_unified_project/*.xo") for path in pipeline["cosim_demo"]["artifacts"]["paths"])
        )
        self.assertIn(
            "results/demo/hls4ml_project_demo_unified/export/",
            pipeline["implementation_demo"]["artifacts"]["paths"],
        )
        self.assertEqual(
            pipeline["hil_run"]["needs"],
            [{"job": "compare_models", "artifacts": True}],
        )

    def test_current_configuration_defaults_are_locked(self) -> None:
        build_source = (ROOT / "hls4ml_build.py").read_text(encoding="utf-8")
        fifo_source = (ROOT / "ci/fifo_opt_stage.py").read_text(encoding="utf-8")
        tree = ast.parse(build_source)
        literals = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)]
        self.assertIn("board = target_board()", build_source)
        self.assertIn("clock_period=clock_period_text()", build_source)
        self.assertIn('config["Model"]["ReuseFactor"] = reuse_factor()', build_source)
        self.assertIn("profiling_fifo_depth=profiling_fifo_depth()", fifo_source)


if __name__ == "__main__":
    unittest.main()
