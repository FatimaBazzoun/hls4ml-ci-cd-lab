from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


class ArtifactSelectionTests(unittest.TestCase):
    def test_generated_job_uploads_only_curated_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ci_artifacts").mkdir()
            (root / "ci_artifacts/models_to_test.txt").write_text(
                "models/demo.h5\n", encoding="utf-8"
            )
            subprocess.run(
                ["python3", str(REPO_ROOT / "ci/generate_child_pipeline.py")],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            pipeline = yaml.safe_load(
                (root / "ci_artifacts/model-child-pipeline.yml").read_text(
                    encoding="utf-8"
                )
            )
            paths = pipeline["csynth_demo"]["artifacts"]["paths"]
            self.assertNotIn("ci_artifacts/base_env.tar.gz", paths)
            self.assertNotIn("results/demo/demo.h5", paths)
            self.assertIn("results/demo/stage1_artifacts/", paths)
            self.assertIn("results/demo/model_info.json", paths)
            self.assertIn(
                "results/demo/hls4ml_project_demo_unified/vitis_workspace/*/vitis_unified_project/",
                paths,
            )
            self.assertIn(
                "results/demo/hls4ml_project_demo_unified/vitis_workspace/system_link/link_system.sh",
                paths,
            )
            self.assertIn(
                "results/demo/hls4ml_project_demo_unified/export/axi_stream_driver.py",
                paths,
            )
            self.assertIn(
                "results/demo/hls4ml_project_demo_unified/vitis_workspace/zcu102/tcl_scripts/",
                paths,
            )
            forbidden = (
                "*.o",
                "__pycache__",
                "implementation",
                "system.bit",
                "system.hwh",
            )
            self.assertFalse(any(item in str(paths) for item in forbidden))


if __name__ == "__main__":
    unittest.main()
