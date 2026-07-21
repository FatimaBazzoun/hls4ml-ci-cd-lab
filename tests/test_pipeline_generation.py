from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
import re
import shlex

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR = REPO_ROOT / "ci/generate_child_pipeline.py"
BUILD_SCRIPT = REPO_ROOT / "hls4ml_build.py"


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
            self.assertEqual(stage1["artifacts"]["expire_in"], "2 days")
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
                [
                    {
                        "pipeline": "$PARENT_PIPELINE_ID",
                        "job": "check",
                        "artifacts": True,
                    },
                    {"job": f"stage1_{stub}", "artifacts": True},
                ],
            )
            project_assignment = next(
                command
                for command in stage1["script"]
                if command.startswith("project_dir=")
            )
            self.assertEqual(
                shlex.split(project_assignment)[0].split("=", 1)[1],
                f"hls4ml_project_{stub}_unified",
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
        paths = job["artifacts"]["paths"]
        self.assertNotIn("ci_artifacts/base_env.tar.gz", paths)
        self.assertNotIn("results/example/example.h5", paths)
        self.assertIn("results/example/stage1_artifacts/", paths)
        self.assertIn("results/example/model_info.json", paths)
        self.assertIn(
            "results/example/hls4ml_project_example_unified/vitis_workspace/*/vitis_unified_project/",
            paths,
        )

    def test_cleanup_is_ordered_and_scoped_to_generated_project(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        script = pipeline["stage1_example"]["script"]
        build_index = next(
            index
            for index, command in enumerate(script)
            if "hls4ml_build.py --csim --synth" in command
        )
        cleanup = script[build_index + 1 :]
        self.assertEqual(cleanup[0], "project_dir=hls4ml_project_example_unified")
        self.assertEqual(cleanup[1], 'test -d "$project_dir"')
        self.assertTrue(all('"$project_dir"' in command for command in cleanup[2:]))
        self.assertTrue(
            any("vitis_unified_project/hls/csim" in command for command in cleanup)
        )
        self.assertTrue(any("-name '*.log'" in command for command in cleanup))
        self.assertTrue(any("-name '*.jou'" in command for command in cleanup))
        self.assertTrue(any("-name tmp.cache" in command for command in cleanup))
        self.assertFalse(any("model_stub[:8]" in command for command in cleanup))

    def test_required_stage1_artifact_paths_remain(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        paths = pipeline["stage1_example"]["artifacts"]["paths"]
        project = "results/example/hls4ml_project_example_unified"
        required = {
            "results/example/stage1_artifacts/",
            "results/example/model_info.json",
            f"{project}/hls_kernel_config.cfg",
            f"{project}/hls_kernel_config_csim.cfg",
            f"{project}/hls_kernel_config_cosim.cfg",
            f"{project}/firmware/",
            f"{project}/myproject_test.cpp",
            f"{project}/tb_data/",
            f"{project}/vitis_workspace/*/vitis-comp.json",
            f"{project}/vitis_workspace/*/vitis_unified_project/",
            f"{project}/vitis_workspace/system_link/link_system.sh",
            f"{project}/vitis_workspace/system_link/link_system.cfg",
            f"{project}/vitis_workspace/zcu102/tcl_scripts/",
        }
        self.assertTrue(required.issubset(paths))

    def test_cleanup_follows_completed_stage1_flow(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        script = pipeline["stage1_example"]["script"]
        build_index = next(
            index
            for index, command in enumerate(script)
            if "hls4ml_build.py --csim --synth" in command
        )
        cleanup_index = next(
            index
            for index, command in enumerate(script)
            if command.startswith("project_dir=")
        )
        self.assertGreater(cleanup_index, build_index)

        build_source = BUILD_SCRIPT.read_text(encoding="utf-8")
        ordered_markers = (
            "STAGE1_CSIM_COMPLETE",
            "STAGE1_COMPARISON_COMPLETE",
            "STAGE1_CSYNTH_COMPLETE",
            "parse_and_preserve(",
            "write_build_metadata(",
        )
        positions = [build_source.rindex(marker) for marker in ordered_markers]
        self.assertEqual(positions, sorted(positions))

    def test_numerical_and_build_invariants_are_unchanged(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        stage1_script = "\n".join(pipeline["stage1_example"]["script"])
        stage2_script = "\n".join(pipeline["build_example"]["script"])
        self.assertIn(
            'python3 -u ../../hls4ml_build.py --csim --synth '
            '--csim-atol "$CSIM_ATOL" --csim-rtol "$CSIM_RTOL" '
            '--model example.h5 --inputs ../../models/X_test_example.npy',
            stage1_script,
        )
        self.assertIn(
            "python3 -u ../../hls4ml_build.py --continue-after-synth",
            stage2_script,
        )

        build_source = BUILD_SCRIPT.read_text(encoding="utf-8")
        for invariant in (
            '"fixed<8,4,RND,SAT>"',
            '"fixed<16,6,RND,SAT>"',
            '"fixed<8,4>"',
            '"fixed<20,8>"',
            'config["LayerName"]["softmax"]["TableSize"] = 16384',
            '"vitis-run",\n                    "--mode",\n                    "hls",\n                    "--csim"',
            '"v++",\n                    "-c",\n                    "--mode",\n                    "hls"',
            '"vitis-run",\n            "--mode",\n            "hls",\n            "--package"',
            '"vitis-run",\n            "--mode",\n            "hls",\n            "--cosim"',
            'run_command(["./link_system.sh"]',
        ):
            self.assertIn(invariant, build_source)

    def test_model_derived_shell_values_are_literal(self) -> None:
        malicious_models = (
            "models/evil$(touch MALFORMED_MARKER).h5",
            "models/evil`touch BACKTICK_MARKER`.h5",
            "models/model with spaces.h5",
            "models/semi;touch SEMICOLON_MARKER.h5",
            "models/single'quote.h5",
            'models/double"quote.h5',
            "models/star*question?.h5",
            "models/-leading-dash.h5",
            "models/../relative-parent.h5",
        )
        marker_names = (
            "MALFORMED_MARKER",
            "BACKTICK_MARKER",
            "SEMICOLON_MARKER",
        )

        for model_path in malicious_models:
            with self.subTest(model_path=model_path), tempfile.TemporaryDirectory(
                prefix="pipeline-shell-quoting-"
            ) as directory:
                root = Path(directory)
                artifacts = root / "ci_artifacts"
                artifacts.mkdir()
                (artifacts / "models_to_test.txt").write_text(
                    model_path + "\n", encoding="utf-8"
                )
                subprocess.run(
                    ["python3", str(GENERATOR)],
                    cwd=root,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                pipeline = yaml.safe_load(
                    (artifacts / "model-child-pipeline.yml").read_text(
                        encoding="utf-8"
                    )
                )
                stage1 = next(
                    job
                    for job in pipeline.values()
                    if isinstance(job, dict) and job.get("stage") == "stage1"
                )
                stage2 = next(
                    job
                    for job in pipeline.values()
                    if isinstance(job, dict) and job.get("stage") == "build"
                )
                full_script = root / "generated-stage1.sh"
                full_script.write_text(
                    "\n".join(stage1["script"]) + "\n", encoding="utf-8"
                )
                subprocess.run(["bash", "-n", str(full_script)], check=True)

                model_stub = Path(model_path).stem
                model_filename = Path(model_path).name
                run_dir = f"results/{model_stub}"
                model_copy = f"{run_dir}/{model_filename}"
                project_dir = f"hls4ml_project_{model_stub}_unified"
                input_path = f"../../models/X_test_{model_stub}.npy"
                labels_path = f"../../models/labels_test_{model_stub}.npy"
                commands = stage1["script"]
                run_assignment = next(
                    command for command in commands if command.startswith("run_dir=")
                )
                project_assignment = next(
                    command
                    for command in commands
                    if command.startswith("project_dir=")
                )
                cleanup = [
                    command
                    for command in commands
                    if command.startswith('find "$project_dir"')
                ]
                self.assertEqual(len(cleanup), 3)
                self.assertTrue(all('"$project_dir"' in command for command in cleanup))
                self.assertTrue(all(" -L " not in command for command in cleanup))

                cp_command = next(
                    command for command in commands if command.startswith("cp ")
                )
                self.assertEqual(
                    shlex.split(cp_command), ["cp", model_path, model_copy]
                )
                metadata_command = next(
                    command for command in commands if "model_metadata.py" in command
                )
                metadata_args = shlex.split(metadata_command)
                self.assertEqual(
                    metadata_args[metadata_args.index("--model") + 1], model_filename
                )
                self.assertEqual(
                    metadata_args[metadata_args.index("--inputs") + 1], input_path
                )
                self.assertEqual(
                    metadata_args[metadata_args.index("--labels") + 1], labels_path
                )
                build_command = next(
                    command
                    for command in commands
                    if "hls4ml_build.py --csim --synth" in command
                )
                build_args = shlex.split(build_command)
                self.assertEqual(
                    build_args[build_args.index("--model") + 1], model_filename
                )
                self.assertEqual(
                    build_args[build_args.index("--inputs") + 1], input_path
                )
                stage2_cd = next(
                    command for command in stage2["script"] if command.startswith("cd ")
                )
                self.assertEqual(shlex.split(stage2_cd), ["cd", run_dir])

                intended_project = root / project_dir
                intended_project.mkdir(parents=True)
                (intended_project / "remove.log").write_text("remove", encoding="utf-8")
                outside = root / "outside.log"
                outside.write_text("keep", encoding="utf-8")
                harness = root / "assignment-cleanup-harness.sh"
                harness.write_text(
                    "set -euo pipefail\n"
                    + run_assignment
                    + "\n"
                    + project_assignment
                    + "\n"
                    + 'test -d "$project_dir"\n'
                    + "\n".join(cleanup)
                    + "\n"
                    + 'printf "%s\\n%s\\n" "$run_dir" "$project_dir"\n',
                    encoding="utf-8",
                )
                subprocess.run(["bash", "-n", str(harness)], check=True)
                result = subprocess.run(
                    ["bash", str(harness)],
                    cwd=root,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.stdout.splitlines(), [run_dir, project_dir])
                self.assertFalse((intended_project / "remove.log").exists())
                self.assertTrue(outside.exists())
                for marker_name in marker_names:
                    self.assertFalse((root / marker_name).exists())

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
            job["needs"],
            [
                {
                    "pipeline": "$PARENT_PIPELINE_ID",
                    "job": "check",
                    "artifacts": True,
                },
                {"job": "stage1_example", "artifacts": True},
            ],
        )
        self.assertIn(
            "tar -xzf ci_artifacts/base_env.tar.gz -C /opt/conda/envs/",
            job["script"],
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
