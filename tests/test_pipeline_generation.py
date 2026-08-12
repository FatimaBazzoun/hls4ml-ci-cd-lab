from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
import re
import shlex
import os

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR = REPO_ROOT / "ci/generate_child_pipeline.py"
BUILD_SCRIPT = REPO_ROOT / "hls4ml_build.py"
CSYNTH_SCRIPT = REPO_ROOT / "ci/csynth_stage.py"
COSIM_SCRIPT = REPO_ROOT / "ci/cosim_stage.py"
IMPLEMENT_SCRIPT = REPO_ROOT / "ci/implement_stage.py"
ROOT_PIPELINE = REPO_ROOT / ".gitlab-ci.yml"
ISSUE8_VARIABLES = {
    "TEST_MODELS",
    "REUSE_FACTOR",
    "CLOCK_PERIOD_NS",
    "SKIP_COSIM",
    "SKIP_HIL",
    "TARGET_BOARD",
    "PROFILING_FIFO_DEPTH",
}
PREEXISTING_CHILD_VARIABLES = {
    "VITIS_IMAGE",
    "HLS4ML_RUNNER_TAG",
    "CSIM_ATOL",
    "CSIM_RTOL",
    "SOFTMAX_TABLE_SIZE",
    "FIFO_ARTIFACT_WARN_MB",
    "DASHBOARD_PUBLIC_BASE_URL",
    "DASHBOARD_UPLOAD_BASE_URL",
    "ZCU102_HOST",
    "ZCU102_USER",
    "ZCU102_SSH_KEY",
    "ZCU102_BOARD_ID",
    "ZCU102_REMOTE_PYTHON",
    "ZCU102_REMOTE_BASE",
    "HIL_WARMUP_ITERATIONS",
    "HIL_LATENCY_ITERATIONS",
    "HIL_THROUGHPUT_DURATION_S",
    "HIL_IDLE_WINDOW_S",
    "HIL_POWER_INTERVAL_S",
    "HIL_POWER_COVERAGE_OVERRIDE",
}
GITLAB_PREDEFINED_CHILD_VARIABLES = {
    "CI_COMMIT_SHA",
    "CI_COMMIT_SHORT_SHA",
}


class PipelineGenerationTests(unittest.TestCase):
    def generate(self, models: list[str], env: dict[str, str] | None = None) -> tuple[str, dict]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "ci_artifacts"
            artifacts.mkdir()
            (artifacts / "models_to_test.txt").write_text(
                "\n".join(models) + "\n", encoding="utf-8"
            )
            clean_env = {
                key: value
                for key, value in os.environ.items()
                if key not in ISSUE8_VARIABLES
            }
            subprocess.run(
                ["python3", str(GENERATOR)],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
                env={**clean_env, **(env or {})},
            )
            text = (artifacts / "model-child-pipeline.yml").read_text(
                encoding="utf-8"
            )
            return text, yaml.safe_load(text)

    def test_issue8_variables_are_declared_and_forwarded(self) -> None:
        pipeline = yaml.safe_load(ROOT_PIPELINE.read_text(encoding="utf-8"))
        names = ISSUE8_VARIABLES
        self.assertTrue(names <= pipeline["variables"].keys())
        self.assertEqual(pipeline["variables"]["CLOCK_PERIOD_NS"], "5")
        self.assertEqual(pipeline["variables"]["PROFILING_FIFO_DEPTH"], "100000")
        self.assertEqual(pipeline["variables"]["TARGET_BOARD"], "zcu102")
        self.assertEqual(pipeline["variables"]["SKIP_COSIM"], "false")
        self.assertEqual(pipeline["variables"]["SKIP_HIL"], "false")
        trigger_job = pipeline["run_model_pipeline"]
        self.assertEqual(
            set(trigger_job["inherit"]["variables"]),
            names | PREEXISTING_CHILD_VARIABLES,
        )
        self.assertEqual(
            trigger_job["variables"], {"PARENT_PIPELINE_ID": "$CI_PIPELINE_ID"}
        )
        self.assertTrue(trigger_job["trigger"]["forward"]["yaml_variables"])
        self.assertTrue(trigger_job["trigger"]["forward"]["pipeline_variables"])
        for value in trigger_job["variables"].values():
            self.assertNotIn(value, {f"${name}" for name in names})

    def test_child_variable_references_are_covered_by_trigger_contract(self) -> None:
        _, child_pipeline = self.generate(["models/demo.h5"])
        root_pipeline = yaml.safe_load(ROOT_PIPELINE.read_text(encoding="utf-8"))
        trigger_job = root_pipeline["run_model_pipeline"]
        inherited = set(trigger_job["inherit"]["variables"])
        explicitly_supplied = set(trigger_job.get("variables", {}))

        def strings(value: object):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for key, item in value.items():
                    yield from strings(key)
                    yield from strings(item)
            elif isinstance(value, list):
                for item in value:
                    yield from strings(item)

        references = {
            match.group(1) or match.group(2)
            for value in strings(child_pipeline)
            for match in re.finditer(
                r"\$\{([A-Z][A-Z0-9_]*)[^}]*\}|\$([A-Z][A-Z0-9_]*)",
                value,
            )
        }
        covered = inherited | explicitly_supplied | GITLAB_PREDEFINED_CHILD_VARIABLES
        self.assertEqual(references - covered, set())
        self.assertTrue(
            {"VITIS_IMAGE", "HLS4ML_RUNNER_TAG", "CSIM_ATOL", "CSIM_RTOL"}
            <= references
        )
        self.assertTrue(ISSUE8_VARIABLES <= inherited)

    def test_issue8_defaults_are_concrete_not_literal_references(self) -> None:
        pipeline = yaml.safe_load(ROOT_PIPELINE.read_text(encoding="utf-8"))
        for name in ISSUE8_VARIABLES:
            self.assertNotEqual(pipeline["variables"][name], f"${name}")

    def test_test_models_default_and_explicit_selection(self) -> None:
        root_pipeline = yaml.safe_load(ROOT_PIPELINE.read_text(encoding="utf-8"))
        shell_block = root_pipeline["check"]["script"][1].splitlines()
        start = shell_block.index("python3 - <<'PY'") + 1
        end = shell_block.index("PY", start)
        selection_script = "\n".join(shell_block[start:end])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            for name in ("b.keras", "a.h5", "ignored.txt"):
                (root / "models" / name).write_text("fixture", encoding="utf-8")
            (root / "ci_artifacts").mkdir()
            default_env = {
                key: value
                for key, value in os.environ.items()
                if key not in ISSUE8_VARIABLES
            }
            subprocess.run(
                ["python3", "-c", selection_script], cwd=root, check=True,
                env=default_env,
            )
            selected = (root / "ci_artifacts/models_to_test.txt").read_text().splitlines()
            self.assertEqual(selected, ["models/a.h5", "models/b.keras"])
            subprocess.run(
                ["python3", "-c", selection_script], cwd=root, check=True,
                env={**default_env, "TEST_MODELS": "b.keras,a.h5"},
            )
            selected = (root / "ci_artifacts/models_to_test.txt").read_text().splitlines()
            self.assertEqual(selected, ["models/b.keras", "models/a.h5"])

    def test_skip_hil_uses_gitlab_rule_and_keeps_dashboard(self) -> None:
        _, pipeline = self.generate(["models/demo.h5"], {"SKIP_HIL": "true"})
        self.assertEqual(pipeline["hil_run"]["rules"], [{"when": "never"}])
        self.assertEqual(
            pipeline["render_results"]["needs"],
            [{"job": "compare_models", "artifacts": True}],
        )

    def test_skip_cosim_bypasses_only_cosim(self) -> None:
        _, pipeline = self.generate(["models/demo.h5"], {"SKIP_COSIM": "true"})
        self.assertEqual(pipeline["cosim_demo"]["rules"], [{"when": "never"}])
        self.assertEqual(
            pipeline["implementation_demo"]["needs"][-1],
            {"job": "fifo_opt_demo", "artifacts": True},
        )
        self.assertIn("results/demo/", pipeline["fifo_opt_demo"]["artifacts"]["paths"])

    def test_invalid_runtime_pipeline_values_fail_generation(self) -> None:
        for env in ({"SKIP_HIL": "yes"}, {"SKIP_COSIM": "1"}, {"TARGET_BOARD": "other"}):
            with self.subTest(env=env), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "ci_artifacts").mkdir()
                (root / "ci_artifacts/models_to_test.txt").write_text("models/demo.h5\n")
                result = subprocess.run(
                    ["python3", str(GENERATOR)], cwd=root,
                    env={
                        **{
                            key: value
                            for key, value in os.environ.items()
                            if key not in ISSUE8_VARIABLES
                        },
                        **env,
                    },
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)

    def test_root_pipeline_has_no_model_name_length_precheck(self) -> None:
        pipeline = yaml.safe_load(ROOT_PIPELINE.read_text(encoding="utf-8"))
        self.assertNotIn("validate_model_name", pipeline)
        self.assertNotIn("ci/validate_model_name.py", ROOT_PIPELINE.read_text(encoding="utf-8"))

    def test_four_models_create_four_parallel_chains(self) -> None:
        models = [
            "models/fashion_dense_8_bit.h5",
            "models/fashion_cnn_8_bit_a.h5",
            "models/fashion_cnn_8_bit_b.h5",
            "models/fashion_skip_8_bit.h5",
        ]
        _, pipeline = self.generate(models)
        self.assertEqual(
            pipeline["stages"],
            [
                "csim",
                "csynth",
                "fifo_opt",
                "cosim",
                "implementation",
                "terminal",
                "compare",
                "hil",
                "results",
            ],
        )
        for model_path in models:
            stub = Path(model_path).stem
            csim = pipeline[f"csim_{stub}"]
            csynth = pipeline[f"csynth_{stub}"]
            fifo_opt = pipeline[f"fifo_opt_{stub}"]
            cosim = pipeline[f"cosim_{stub}"]
            implementation = pipeline[f"implementation_{stub}"]
            terminal = pipeline[f"model_terminal_{stub}"]
            self.assertEqual(csim["stage"], "csim")
            self.assertEqual(csynth["stage"], "csynth")
            self.assertEqual(fifo_opt["stage"], "fifo_opt")
            self.assertEqual(cosim["stage"], "cosim")
            self.assertEqual(implementation["stage"], "implementation")
            self.assertEqual(terminal["stage"], "terminal")
            self.assertEqual(terminal["when"], "always")
            self.assertEqual(csim["artifacts"]["expire_in"], "2 days")
            self.assertEqual(csynth["artifacts"]["expire_in"], "2 days")
            self.assertEqual(fifo_opt["artifacts"]["expire_in"], "2 days")
            self.assertEqual(cosim["artifacts"]["expire_in"], "2 days")
            self.assertEqual(implementation["artifacts"]["expire_in"], "2 days")
            self.assertEqual(
                terminal["artifacts"]["paths"],
                implementation["artifacts"]["paths"],
            )
            self.assertEqual(
                csim["needs"],
                [
                    {
                        "pipeline": "$PARENT_PIPELINE_ID",
                        "job": "check",
                        "artifacts": True,
                    }
                ],
            )
            self.assertEqual(
                csynth["needs"],
                [
                    {
                        "pipeline": "$PARENT_PIPELINE_ID",
                        "job": "check",
                        "artifacts": True,
                    },
                    {"job": f"csim_{stub}", "artifacts": True},
                ],
            )
            self.assertEqual(
                fifo_opt["needs"],
                [
                    {
                        "pipeline": "$PARENT_PIPELINE_ID",
                        "job": "check",
                        "artifacts": True,
                    },
                    {"job": f"csynth_{stub}", "artifacts": True},
                ],
            )
            self.assertEqual(
                cosim["needs"],
                [
                    {
                        "pipeline": "$PARENT_PIPELINE_ID",
                        "job": "check",
                        "artifacts": True,
                    },
                    {"job": f"fifo_opt_{stub}", "artifacts": True},
                ],
            )
            self.assertEqual(
                implementation["needs"],
                [
                    {
                        "pipeline": "$PARENT_PIPELINE_ID",
                        "job": "check",
                        "artifacts": True,
                    },
                    {"job": f"cosim_{stub}", "artifacts": True},
                ],
            )
            project_assignment = next(
                command
                for command in csynth["script"]
                if command.startswith("project_dir=")
            )
            self.assertEqual(
                shlex.split(project_assignment)[0].split("=", 1)[1],
                f"hls4ml_project_{stub}_unified",
            )

    def test_arbitrary_name_is_sanitized(self) -> None:
        _, pipeline = self.generate(["models/a-model.v2.keras"])
        self.assertIn("csim_a_model_v2", pipeline)
        self.assertIn("csynth_a_model_v2", pipeline)
        self.assertIn("fifo_opt_a_model_v2", pipeline)
        self.assertIn("cosim_a_model_v2", pipeline)
        self.assertIn("implementation_a_model_v2", pipeline)

    def test_csim_flags_and_artifacts(self) -> None:
        text, pipeline = self.generate(["models/example.h5"])
        job = pipeline["csim_example"]
        command_text = "\n".join(job["script"])
        self.assertIn("hls4ml_build.py --csim ", command_text)
        self.assertNotIn("--synth", command_text)
        self.assertNotIn("--csynth-from-csim", command_text)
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
        self.assertIn("results/example/stage1_artifacts/csim_comparison.json", paths)
        self.assertIn("results/example/stage1_artifacts/csim_metadata.json", paths)
        self.assertIn("results/example/stage1_artifacts/model_graph.fml", paths)
        self.assertIn("results/example/model_info.json", paths)
        self.assertIn("results/example/validation_inputs.npy", paths)
        self.assertIn("results/example/keras_reference_predictions.npy", paths)
        self.assertIn(
            "results/example/hls4ml_project_example_unified/",
            paths,
        )

    def test_cleanup_is_ordered_and_scoped_to_generated_project(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        script = pipeline["csynth_example"]["script"]
        build_index = next(
            index
            for index, command in enumerate(script)
            if "ci/csynth_stage.py" in command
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

    def test_required_csynth_artifact_paths_remain(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        paths = pipeline["csynth_example"]["artifacts"]["paths"]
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
        script = pipeline["csynth_example"]["script"]
        build_index = next(
            index
            for index, command in enumerate(script)
            if "ci/csynth_stage.py" in command
        )
        cleanup_index = next(
            index
            for index, command in enumerate(script)
            if command.startswith("project_dir=")
        )
        self.assertGreater(cleanup_index, build_index)

        build_source = BUILD_SCRIPT.read_text(encoding="utf-8")
        csynth_source = CSYNTH_SCRIPT.read_text(encoding="utf-8")
        csim_markers = (
            "STAGE1_CSIM_COMPLETE",
            "STAGE1_COMPARISON_COMPLETE",
            "write_csim_metadata(",
        )
        csynth_markers = (
            "STAGE1_CSYNTH_COMPLETE",
            "parse_and_preserve(",
            "write_build_metadata(",
        )
        for source, markers in (
            (build_source, csim_markers),
            (csynth_source, csynth_markers),
        ):
            positions = [source.rindex(marker) for marker in markers]
            self.assertEqual(positions, sorted(positions))

    def test_numerical_and_build_invariants_are_unchanged(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        csim_script = "\n".join(pipeline["csim_example"]["script"])
        csynth_script = "\n".join(pipeline["csynth_example"]["script"])
        cosim_script = "\n".join(pipeline["cosim_example"]["script"])
        implementation_script = "\n".join(
            pipeline["implementation_example"]["script"]
        )
        self.assertIn(
            'python3 -u ../../hls4ml_build.py --csim '
            '--csim-atol "$CSIM_ATOL" --csim-rtol "$CSIM_RTOL" '
            '--model example.h5 --inputs ../../models/X_test_example.npy',
            csim_script,
        )
        self.assertIn("python3 -u ../../ci/csynth_stage.py", csynth_script)
        self.assertNotIn("hls4ml_build.py", csynth_script)
        self.assertIn("hls4ml_build.py --csim", csim_script)
        self.assertIn(
            "python3 -u ../../ci/fifo_opt_stage.py",
            "\n".join(pipeline["fifo_opt_example"]["script"]),
        )
        self.assertIn(
            "python3 -u ../../ci/cosim_stage.py",
            cosim_script,
        )
        self.assertNotIn("hls4ml_build.py", cosim_script)
        self.assertIn("python3 -u ../../ci/implement_stage.py", implementation_script)
        self.assertNotIn("hls4ml_build.py", implementation_script)

        build_source = BUILD_SCRIPT.read_text(encoding="utf-8")
        for invariant in (
            '"fixed<8,4,RND,SAT>"',
            '"fixed<16,6,RND,SAT>"',
            '"fixed<8,4>"',
            '"fixed<20,8>"',
            'os.getenv("SOFTMAX_TABLE_SIZE", "16384")',
            '"vitis-run",\n                "--mode",\n                "hls",\n                "--csim"',
        ):
            self.assertIn(invariant, build_source)
        self.assertIn(
            'run_command(["./link_system.sh"]',
            IMPLEMENT_SCRIPT.read_text(encoding="utf-8"),
        )
        cosim_source = COSIM_SCRIPT.read_text(encoding="utf-8")
        self.assertIn(
            '"vitis-run",\n            "--mode",\n            "hls",\n            "--package"',
            cosim_source,
        )
        self.assertIn(
            '"vitis-run",\n            "--mode",\n            "hls",\n            "--cosim"',
            cosim_source,
        )
        self.assertIn(
            '"v++",\n            "-c",\n            "--mode",\n            "hls"',
            CSYNTH_SCRIPT.read_text(encoding="utf-8"),
        )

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
                csim = next(
                    job
                    for job in pipeline.values()
                    if isinstance(job, dict) and job.get("stage") == "csim"
                )
                csynth = next(
                    job
                    for job in pipeline.values()
                    if isinstance(job, dict) and job.get("stage") == "csynth"
                )
                cosim = next(
                    job
                    for job in pipeline.values()
                    if isinstance(job, dict) and job.get("stage") == "cosim"
                )
                implementation = next(
                    job
                    for job in pipeline.values()
                    if isinstance(job, dict) and job.get("stage") == "implementation"
                )
                full_script = root / "generated-csim.sh"
                full_script.write_text(
                    "\n".join(csim["script"]) + "\n", encoding="utf-8"
                )
                subprocess.run(["bash", "-n", str(full_script)], check=True)

                model_stub = Path(model_path).stem
                model_filename = Path(model_path).name
                run_dir = f"results/{model_stub}"
                model_copy = f"{run_dir}/{model_filename}"
                project_dir = f"hls4ml_project_{model_stub}_unified"
                input_path = f"../../models/X_test_{model_stub}.npy"
                labels_path = f"../../models/labels_test_{model_stub}.npy"
                commands = csim["script"]
                run_assignment = next(
                    command for command in commands if command.startswith("run_dir=")
                )
                project_assignment = next(
                    command
                    for command in csynth["script"]
                    if command.startswith("project_dir=")
                )
                cleanup = [
                    command
                    for command in csynth["script"]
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
                    if "hls4ml_build.py --csim " in command
                )
                build_args = shlex.split(build_command)
                self.assertEqual(
                    build_args[build_args.index("--model") + 1], model_filename
                )
                self.assertEqual(
                    build_args[build_args.index("--inputs") + 1], input_path
                )
                csynth_cd = next(
                    command for command in csynth["script"] if command.startswith("cd ")
                )
                cosim_cd = next(
                    command
                    for command in cosim["script"]
                    if command.startswith("cd ")
                )
                implementation_cd = next(
                    command
                    for command in implementation["script"]
                    if command.startswith("cd ")
                )
                self.assertEqual(shlex.split(csynth_cd), ["cd", run_dir])
                self.assertEqual(shlex.split(cosim_cd), ["cd", run_dir])
                self.assertEqual(shlex.split(implementation_cd), ["cd", run_dir])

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

    def test_csynth_restores_without_conversion_or_csim(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        job = pipeline["csynth_example"]
        command_text = "\n".join(job["script"])
        self.assertIn("python3 -u ../../ci/csynth_stage.py", command_text)
        self.assertNotIn("--model", command_text)
        self.assertNotIn("--inputs", command_text)
        self.assertNotIn("--csim ", command_text)
        self.assertNotIn("model_metadata.py", command_text)
        self.assertEqual(
            job["needs"],
            [
                {
                    "pipeline": "$PARENT_PIPELINE_ID",
                    "job": "check",
                    "artifacts": True,
                },
                {"job": "csim_example", "artifacts": True},
            ],
        )

    def test_cosim_packages_and_cosimulates(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        job = pipeline["cosim_example"]
        command_text = "\n".join(job["script"])
        self.assertIn("python3 -u ../../ci/cosim_stage.py", command_text)
        self.assertNotIn("hls4ml_build.py", command_text)
        self.assertNotIn("--synth", command_text)
        self.assertNotIn("--csim", command_text)
        self.assertNotIn("--implement-after-cosim", command_text)
        self.assertNotIn("model_metadata.py", command_text)
        self.assertEqual(
            job["needs"],
            [
                {
                    "pipeline": "$PARENT_PIPELINE_ID",
                    "job": "check",
                    "artifacts": True,
                },
                {"job": "fifo_opt_example", "artifacts": True},
            ],
        )
        self.assertIn(
            "tar -xzf ci_artifacts/base_env.tar.gz -C /opt/conda/envs/",
            job["script"],
        )
        self.assertNotIn("after_script", job)

    def test_implementation_runs_after_cosim(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        job = pipeline["implementation_example"]
        command_text = "\n".join(job["script"])
        self.assertIn("python3 -u ../../ci/implement_stage.py", command_text)
        self.assertNotIn("hls4ml_build.py", command_text)
        self.assertNotIn("--synth", command_text)
        self.assertNotIn("--csim", command_text)
        self.assertNotIn("--package-cosim-after-synth", command_text)
        self.assertNotIn("model_metadata.py", command_text)
        self.assertEqual(
            job["needs"],
            [
                {
                    "pipeline": "$PARENT_PIPELINE_ID",
                    "job": "check",
                    "artifacts": True,
                },
                {"job": "cosim_example", "artifacts": True},
            ],
        )
        self.assertIn(
            "tar -xzf ci_artifacts/base_env.tar.gz -C /opt/conda/envs/",
            job["script"],
        )

    def test_fifo_job_restores_model_graph_once_and_limits_cleanup(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        job = pipeline["fifo_opt_example"]
        command_text = "\n".join(job["script"])
        self.assertEqual(command_text.count("python3 -u ../../ci/fifo_opt_stage.py"), 1)
        self.assertNotIn("hls4ml_build.py", command_text)
        for forbidden in (
            "--model",
            "--inputs",
            "--csim ",
            "model_metadata.py",
            "keras",
            "convert",
        ):
            self.assertNotIn(forbidden, command_text)
        self.assertEqual(job["artifacts"]["expire_in"], "2 days")
        self.assertIn("results/example/", job["artifacts"]["paths"])
        cleanup = [line for line in job["script"] if line.startswith('find "$project_dir"')]
        self.assertEqual(cleanup, [])
        self.assertIn(
            "profiling_dir=hls4ml_project_example_unified/vitis_workspace/"
            "example_project/vitis_unified_project/hls",
            job["script"],
        )
        cleanup = [
            line for line in job["script"] if line.startswith('find "$profiling_dir"')
        ]
        self.assertEqual(len(cleanup), 2)
        self.assertIn("*.vcd", cleanup[0])
        self.assertIn("*.wdb", cleanup[0])
        self.assertIn("xsim.dir", cleanup[1])
        self.assertTrue(all('"$profiling_dir"' in line for line in cleanup))
        self.assertNotIn("*.log", command_text)
        self.assertIn(
            "python3 ../../ci/check_artifact_size.py "
            "--project-dir . --recursive --warn-only",
            job["script"],
        )
        self.assertEqual(job["artifacts"]["paths"], ["results/example/"])

    def test_cosim_job_prunes_simulation_scratch(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        job = pipeline["cosim_example"]
        # cosim_<model> runs RTL cosim the same way fifo_opt_<model> does
        # internally for FIFO profiling, so it produces the same simulation
        # scratch under vitis_unified_project/hls/. The curated
        # artifacts:paths keep-list (COSIM_ARTIFACT_KEEP_GLOBS) already
        # excludes this scratch from the upload; it's pruned from disk here
        # too so it doesn't needlessly inflate the job's own workspace.
        self.assertIn(
            "profiling_dir=hls4ml_project_example_unified/vitis_workspace/"
            "example_project/vitis_unified_project/hls",
            job["script"],
        )
        cleanup = [
            line for line in job["script"] if line.startswith('find "$profiling_dir"')
        ]
        self.assertEqual(len(cleanup), 2)
        self.assertIn("*.vcd", cleanup[0])
        self.assertIn("*.wdb", cleanup[0])
        self.assertIn("*.wcfg", cleanup[0])
        self.assertIn(".Xil", cleanup[1])
        self.assertIn("xsim.dir", cleanup[1])
        self.assertIn("tmp.cache", cleanup[1])
        self.assertTrue(all('"$profiling_dir"' in line for line in cleanup))

    def test_downstream_full_flow_jobs_are_reachable(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        self.assertIn("compare_models", pipeline)
        self.assertIn("hil_run", pipeline)
        self.assertIn("render_results", pipeline)
        self.assertEqual(
            pipeline["compare_models"]["dependencies"],
            ["model_terminal_example"],
        )
        self.assertNotIn("needs", pipeline["compare_models"])
        self.assertEqual(pipeline["compare_models"]["when"], "always")
        self.assertEqual(
            pipeline["hil_run"]["script"], ["python3 ci/hil_run.py"]
        )
        self.assertTrue(pipeline["hil_run"]["allow_failure"])
        self.assertEqual(
            pipeline["hil_run"]["needs"],
            [{"job": "compare_models", "artifacts": True}],
        )
        self.assertIn(
            "python3 ci/render_dashboard.py",
            pipeline["render_results"]["script"][0],
        )

    def test_early_failure_cannot_release_compare_while_siblings_run(self) -> None:
        models = [
            "models/model_a.h5",
            "models/model_b.h5",
            "models/model_c.h5",
        ]
        _, pipeline = self.generate(models)
        job = pipeline["compare_models"]

        self.assertEqual(job["stage"], "compare")
        self.assertEqual(job["when"], "always")
        self.assertNotIn("needs", job)
        self.assertEqual(
            job["dependencies"],
            [
                "model_terminal_model_a",
                "model_terminal_model_b",
                "model_terminal_model_c",
            ],
        )
        self.assertLess(
            pipeline["stages"].index("terminal"),
            pipeline["stages"].index("compare"),
        )
        for model in ("model_a", "model_b", "model_c"):
            terminal = pipeline[f"model_terminal_{model}"]
            self.assertEqual(terminal["when"], "always")
            self.assertEqual(
                terminal["needs"],
                [{"job": f"implementation_{model}", "artifacts": True}],
            )
            self.assertEqual(terminal["artifacts"]["when"], "always")
            self.assertIn(
                f"results/{model}/hls4ml_project_{model}_unified/final_reports/",
                terminal["artifacts"]["paths"],
            )
        self.assertIn(
            "ci_artifacts/model_comparison.json", job["artifacts"]["paths"]
        )

        forbidden_prefixes = (
            "csim_",
            "csynth_",
            "fifo_opt_",
            "cosim_",
            "implementation_",
        )
        self.assertFalse(
            any(
                dependency.startswith(forbidden_prefixes)
                for dependency in job["dependencies"]
            )
        )

    def test_skip_cosim_terminal_barrier_waits_for_implementation(self) -> None:
        _, pipeline = self.generate(
            ["models/model_a.h5", "models/model_b.h5"],
            {"SKIP_COSIM": "true"},
        )

        for model in ("model_a", "model_b"):
            self.assertEqual(
                pipeline[f"model_terminal_{model}"]["needs"],
                [{"job": f"implementation_{model}", "artifacts": True}],
            )
        self.assertEqual(
            pipeline["compare_models"]["dependencies"],
            ["model_terminal_model_a", "model_terminal_model_b"],
        )
        self.assertNotIn("needs", pipeline["compare_models"])

    def test_hil_job_serializes_access_to_named_board(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        self.assertEqual(
            pipeline["hil_run"]["resource_group"],
            "zcu102-${ZCU102_BOARD_ID}",
        )
        lock = pipeline["hil_run"]["resource_group"]
        self.assertNotIn("ZCU102_HOST", lock)
        self.assertNotIn("ZCU102_USER", lock)
        self.assertNotIn("ZCU102_SSH_KEY", lock)

    def test_hil_and_results_jobs_preserve_stage4_json_artifacts(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        hil_job = pipeline["hil_run"]
        self.assertEqual(
            hil_job["artifacts"]["paths"],
            [
                "ci_artifacts/hil/hil_results.json",
                "ci_artifacts/hil/hil_results_*.json",
            ],
        )
        self.assertEqual(hil_job["artifacts"]["when"], "always")
        self.assertEqual(hil_job["artifacts"]["expire_in"], "2 days")
        self.assertTrue(hil_job["allow_failure"])

        render_job = pipeline["render_results"]
        self.assertEqual(
            render_job["needs"],
            [
                {"job": "compare_models", "artifacts": True},
                {"job": "hil_run", "artifacts": True},
            ],
        )
        self.assertIn("--hil ci_artifacts/hil/hil_results.json", render_job["script"][0])

    def test_cosim_allowlist_covers_everything_implementation_restores(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        artifacts = pipeline["cosim_example"]["artifacts"]
        cosim_paths = artifacts["paths"]
        project = "results/example/hls4ml_project_example_unified"
        # Mirrors validate_continuation_project()'s required paths plus the
        # build_metadata.json load_build_metadata() reads - everything
        # ci/implement_stage.py needs to restore before it can run. The
        # three hls_kernel_config*.cfg files are covered by "*.cfg" and
        # link_system.sh/.cfg by the "vitis_workspace/system_link/" directory
        # entry (see COSIM_ARTIFACT_KEEP_GLOBS).
        required = {
            "results/example/stage1_artifacts/build_metadata.json",
            f"{project}/*.cfg",
            f"{project}/firmware/",
            f"{project}/myproject_test.cpp",
            f"{project}/tb_data/",
            f"{project}/vitis_workspace/system_link/",
            f"{project}/vitis_workspace/*/vitis-comp.json",
            f"{project}/vitis_workspace/*/vitis_unified_project/*.xo",
            f"{project}/vitis_workspace/zcu102/tcl_scripts/",
            f"{project}/export/",
        }
        self.assertTrue(required.issubset(cosim_paths))
        # The old wholesale sweep is gone - it's what dragged ~245 MB of
        # Vitis build scratch (.autopilot, sim/, impl/) into the artifact.
        self.assertNotIn(
            f"{project}/vitis_workspace/*/vitis_unified_project/", cosim_paths
        )
        self.assertIn(
            f"{project}/vitis_workspace/*/vitis_unified_project/logs/*.backup.log",
            artifacts["exclude"],
        )

    def test_cosim_and_implementation_allowlists_are_distinct(self) -> None:
        _, pipeline = self.generate(["models/example.h5"])
        cosim_paths = set(pipeline["cosim_example"]["artifacts"]["paths"])
        implementation_paths = set(pipeline["implementation_example"]["artifacts"]["paths"])
        self.assertNotEqual(cosim_paths, implementation_paths)
        # implementation_<model> is the only job that has run link_system.sh,
        # so none of its Vivado-produced deliverables should already be
        # sitting in cosim_<model>'s handoff. cosim_<model>'s "export/" entry
        # only has axi_stream_driver.py under it at this stage - it's written
        # at project-write time (before cosim even runs) and cosim_<model>
        # must carry it forward so export/ exists for link_system.sh to
        # write system.bit/system.hwh into.
        implementation_only_paths = (
            "export/system.bit",
            "export/system.hwh",
            "final_reports/",
        )
        self.assertFalse(
            any(
                path.endswith(suffix)
                for path in cosim_paths
                for suffix in implementation_only_paths
            )
        )


if __name__ == "__main__":
    unittest.main()
