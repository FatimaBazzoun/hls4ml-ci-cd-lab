from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
import re

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR = REPO_ROOT / "ci/generate_child_pipeline.py"


class PipelineGenerationTests(unittest.TestCase):
    def generate(self, models: list[str]) -> tuple[str, dict]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "ci_artifacts"
            artifacts.mkdir()
            (artifacts / "models_to_test.txt").write_text(
                "\n".join(models) + "\n", encoding="utf-8"
            )
            subprocess.run(
                ["python3", str(GENERATOR)],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            text = (artifacts / "model-child-pipeline.yml").read_text(
                encoding="utf-8"
            )
            return text, yaml.safe_load(text)

    def test_four_models_create_four_parallel_chains(self) -> None:
        models = [
            "models/fashion_dense_8_bit.h5",
            "models/fashion_cnn_8_bit_a.h5",
            "models/fashion_cnn_8_bit_b.h5",
            "models/fashion_skip_8_bit.h5",
        ]
        _, pipeline = self.generate(models)
        self.assertEqual(
            pipeline["stages"], ["stage1", "build", "compare", "hil", "results"]
        )
        for model_path in models:
            stub = Path(model_path).stem
            stage1 = pipeline[f"stage1_{stub}"]
            build = pipeline[f"build_{stub}"]
            self.assertEqual(stage1["stage"], "stage1")
            self.assertEqual(build["stage"], "build")
            self.assertEqual(
                stage1["needs"],
                [
                    {
                        "pipeline": "$PARENT_PIPELINE_ID",
                        "job": "check",
                        "artifacts": True,
                    }
                ],
            )
            self.assertEqual(
                build["needs"],
                [{"job": f"stage1_{stub}", "artifacts": True}],
            )

    def test_arbitrary_name_is_sanitized(self) -> None:
        _, pipeline = self.generate(["models/a-model.v2.keras"])
        self.assertIn("stage1_a_model_v2", pipeline)
        self.assertIn("build_a_model_v2", pipeline)

    def test_stage1_flags_and_artifacts(self) -> None:
        text, pipeline = self.generate(["models/example.h5"])
        job = pipeline["stage1_example"]
        command_text = "\n".join(job["script"])
        self.assertIn("--csim --synth", command_text)
        self.assertIn('--csim-atol "$CSIM_ATOL"', command_text)
        self.assertIn('--csim-rtol "$CSIM_RTOL"', command_text)
        self.assertIn("CSIM_ATOL is required", command_text)
        self.assertIn("CSIM_RTOL is required", command_text)
        self.assertIsNone(
            re.search(r"--csim-(?:a|r)tol[= ]+[0-9]", command_text)
        )
        self.assertIn("python3 ../../ci/model_metadata.py", command_text)
        for forbidden in ("--cosim", "--export", "--bitfile"):
            self.assertNotIn(forbidden, command_text)
        self.assertNotIn("allow_failure", job)
        self.assertEqual(job["artifacts"]["expire_in"], "2 days")
        self.assertIn("results/example/stage1_artifacts/", job["artifacts"]["paths"])
        self.assertIn("results/example/model_info.json", job["artifacts"]["paths"])
        self.assertIn(
            "results/example/hls4ml_project_example_unified/vitis_workspace/*/vitis_unified_project/",
            job["artifacts"]["paths"],
        )

    def test_stage2_continues_without_synthesis(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        job = pipeline["build_example"]
        command_text = "\n".join(job["script"])
        self.assertIn("--continue-after-synth", command_text)
        self.assertNotIn("--synth", command_text)
        self.assertNotIn("--csim", command_text)
        self.assertNotIn("--cosim", command_text)
        self.assertNotIn("model_metadata.py", command_text)
        self.assertEqual(
            job["needs"], [{"job": "stage1_example", "artifacts": True}]
        )

    def test_downstream_full_flow_jobs_are_reachable(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        self.assertIn("compare_models", pipeline)
        self.assertIn("hil_run", pipeline)
        self.assertIn("render_results", pipeline)
        self.assertEqual(
            pipeline["compare_models"]["needs"],
            [{"job": "build_example", "optional": True}],
        )
        self.assertEqual(
            pipeline["hil_run"]["script"], ["python3 ci/hil_run.py"]
        )
        self.assertIn(
            "python3 ci/render_dashboard.py",
            pipeline["render_results"]["script"][0],
        )


if __name__ == "__main__":
    unittest.main()
