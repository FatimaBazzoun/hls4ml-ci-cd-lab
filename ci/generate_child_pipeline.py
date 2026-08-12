#!/usr/bin/env python3
"""
Generate staged per-model builds followed by comparison, HIL, and results.
"""

from pathlib import Path
import os
import re
import shlex

from project_naming import derive_project_name
from runtime_config import boolean, target_board

VITIS_IMAGE = "$VITIS_IMAGE"
CSIM_CMD = (
    'python3 -u ../../hls4ml_build.py --csim '
    '--csim-atol "$CSIM_ATOL" --csim-rtol "$CSIM_RTOL"'
)
CSYNTH_CMD = "python3 -u ../../ci/csynth_stage.py"
FIFO_OPT_CMD = "python3 -u ../../ci/fifo_opt_stage.py"
PACKAGE_COSIM_CMD = "python3 -u ../../ci/cosim_stage.py"
IMPLEMENTATION_CMD = "python3 -u ../../ci/implement_stage.py"

# What implementation_<model> actually restores from cosim_<model> (mirrors
# validate_continuation_project()'s `required` list in ci/project_restore.py) plus
# the packaged kernel object link_system.sh needs. hls4ml's
# VitisUnifiedWriter._get_xo_file_path() bakes {KERNEL_XO} into
# link_system.sh as a path *relative to vitis_workspace/system_link/*
# (literally "../<project_name>/vitis_unified_project/<top>.xo") at the
# time cosim_<model> packages the project - implementation_<model>, a
# different job, links this exact file; it does not regenerate it. This
# only works because both vitis_workspace/system_link/ and
# vitis_workspace/<project_name>/vitis_unified_project/ are restored
# together, as siblings, from cosim_<model>'s artifact - not because of
# anything about the runner's absolute build directory. If the .xo keep
# pattern below and the system_link/ entry ever get scoped independently
# (e.g. into separate jobs/artifacts), this relative path breaks silently
# until v++ -l fails with a file-not-found error that doesn't say why.
#
# Deliberately a keep-list, not a delete-list: vitis_unified_project/ also
# contains ~245 MB of Vitis build scratch (.autopilot, sim/, impl/) that
# nothing downstream reads. Enumerating what to delete loses that race every
# time Vitis adds a build step; enumerating what to keep doesn't.
#
# Written as Python glob patterns (consumed directly by check_artifact_size.py)
# and translated to GitLab `artifacts:paths` syntax by _gitlab_artifact_path().
# The hls/.../report entries are anchored immediately after
# "vitis_unified_project" (no wildcard there) because Vitis embeds a full
# nested copy of the HLS project - including its own hls/syn, hls/sim, and
# .autopilot - under vitis_unified_project/hls/impl/*/hls_files/hls/. A
# loosely-anchored pattern like "**/hls/syn/report/**" would match that
# nested copy too and silently re-import the scratch this list exists to drop.
COSIM_ARTIFACT_KEEP_GLOBS = [
    "export/**/*",
    "tb_data/**/*",
    "firmware/**/*",
    "myproject_test.cpp",
    "*.cfg",
    "vitis_workspace/system_link/**/*",
    "vitis_workspace/zcu102/tcl_scripts/**/*",
    "vitis_workspace/*/vitis-comp.json",
    "vitis_workspace/*/vitis_unified_project/*.xo",
    "vitis_workspace/*/vitis_unified_project/hls/syn/report/**/*",
    "vitis_workspace/*/vitis_unified_project/hls/sim/report/**/*",
    "vitis_workspace/*/vitis_unified_project/logs/*.log",
    "vitis_workspace/*/vitis_unified_project/reports/*.rpt",
    "vitis_workspace/*/vitis_unified_project/*_summary",
]
# *.backup.log are byte-for-byte duplicates of the live logs matched above;
# "logs/*.log" alone would also catch them.
COSIM_ARTIFACT_EXCLUDE_GLOBS = [
    "vitis_workspace/*/vitis_unified_project/logs/*.backup.log",
]
# Configurable via the COSIM_ARTIFACT_MAX_MB CI/environment variable,
# defaulting to 75 MB when unset. 75 MB gives headroom over real curated
# sizes - fashion_de_project_axi_stream.xo alone is ~24.35 MB uncompressed,
# and it's just one file on the keep-list - while still catching a Vitis
# scratch tree matching the keep-list too broadly (the original overshoot
# this list replaced was ~245 MB). A rule that silently stops matching
# produces no error on its own, so this is the signal - same role
# verify_saved_model_graph() plays for the FIFO fix.
#
# Measured in UNCOMPRESSED on-disk bytes (path.stat().st_size summed over the
# keep-list matches), not the compressed size of the .zip GitLab actually
# stores as the job artifact. The two diverge substantially - the Vitis
# scratch tree compresses at roughly 6:1, and that same fashion_de_project
# .xo is ~16.55 MiB compressed vs. ~24.35 MB uncompressed - so treat this
# budget as a proxy for what's being kept, not a prediction of the uploaded
# artifact's size.
COSIM_ARTIFACT_SIZE_BUDGET_MB = int(os.environ.get("COSIM_ARTIFACT_MAX_MB", "75"))


def _gitlab_artifact_path(glob: str) -> str:
    """Translate a COSIM_ARTIFACT_KEEP_GLOBS entry to `artifacts:paths` syntax.

    GitLab's artifacts globbing has no direct equivalent of pathlib's
    trailing "**/*"; a directory path with a trailing slash already means
    "this directory, recursively" there.
    """
    suffix = "/**/*"
    if glob.endswith(suffix):
        return glob[: -len(suffix)] + "/"
    return glob


def slug(value: str) -> str:
    """Return a GitLab-safe job-name fragment.

    Args:
        value: Arbitrary model name.

    Returns:
        Name containing only ASCII letters, digits, and underscores.
    """
    return re.sub(r"[^a-zA-Z0-9_]", "_", value)


def main() -> None:
    """Generate the child GitLab pipeline for selected models."""
    target_board()
    skip_cosim = boolean("SKIP_COSIM")
    skip_hil = boolean("SKIP_HIL")
    models_file = Path("ci_artifacts/models_to_test.txt")
    out_file = Path("ci_artifacts/model-child-pipeline.yml")

    models = [m.strip() for m in models_file.read_text(encoding="utf-8").splitlines() if m.strip()]
    if not models:
        raise SystemExit("No models selected.")

    lines: list[str] = []
    lines.extend(
        [
            "stages:",
            "  - csim",
            "  - csynth",
            "  - fifo_opt",
            "  - cosim",
            "  - implementation",
            "  - terminal",
            "  - compare",
            "  - hil",
            "  - results",
            "",
        ]
    )

    all_implementation_jobs: list[str] = []
    all_terminal_jobs: list[str] = []

    for model_path in models:
        model_stub = Path(model_path).stem
        model_slug = slug(model_stub)
        csim_job = f"csim_{model_slug}"
        csynth_job = f"csynth_{model_slug}"
        fifo_opt_job = f"fifo_opt_{model_slug}"
        cosim_job = f"cosim_{model_slug}"
        implementation_job = f"implementation_{model_slug}"
        terminal_job = f"model_terminal_{model_slug}"
        all_implementation_jobs.append(implementation_job)
        all_terminal_jobs.append(terminal_job)
        model_filename = Path(model_path).name
        project_dir = f"hls4ml_project_{model_stub}_unified"
        project_name = derive_project_name(model_stub)
        profiling_dir = (
            f"{project_dir}/vitis_workspace/{project_name}/"
            "vitis_unified_project/hls"
        )
        run_dir = f"results/{model_stub}"
        model_copy = f"{run_dir}/{model_filename}"
        input_path = f"../../models/X_test_{model_stub}.npy"
        labels_path = f"../../models/labels_test_{model_stub}.npy"

        lines.append(f"{csim_job}:")
        lines.append("  stage: csim")
        lines.append(f"  image: {VITIS_IMAGE}")
        lines.append("  tags:")
        lines.append("    - ${HLS4ML_RUNNER_TAG}")
        lines.append("  needs:")
        lines.append("    - pipeline: $PARENT_PIPELINE_ID")
        lines.append("      job: check")
        lines.append("      artifacts: true")
        lines.append("  script:")
        lines.append("    - set -euo pipefail")
        lines.append("    - source /opt/conda/etc/profile.d/conda.sh")
        lines.append("    - mkdir -p ci_artifacts")
        lines.append("    - tar -xzf ci_artifacts/base_env.tar.gz -C /opt/conda/envs/")
        lines.append(f"    - run_dir={shlex.quote(run_dir)}")
        lines.append(f"    - mkdir -p \"$run_dir\"")
        lines.append(
            f"    - cp {shlex.quote(model_path)} {shlex.quote(model_copy)}"
        )
        lines.append("    - cd \"$run_dir\"")
        lines.append("    - conda activate hls4ml-base")
        lines.append(
            "    - ': \"${CSIM_ATOL:?CSIM_ATOL is required; set it for this pipeline run}\"'"
        )
        lines.append(
            "    - ': \"${CSIM_RTOL:?CSIM_RTOL is required; set it for this pipeline run}\"'"
        )
        lines.append(
            "    - python3 ../../ci/model_metadata.py "
            f"--model {shlex.quote(model_filename)} --output model_info.json "
            f"--inputs {shlex.quote(input_path)} --labels {shlex.quote(labels_path)}"
        )
        lines.append(
            f"    - {CSIM_CMD} --model {shlex.quote(model_filename)} "
            f"--inputs {shlex.quote(input_path)}"
        )
        lines.append("  artifacts:")
        lines.append("    when: always")
        lines.append("    expire_in: 2 days")
        lines.append("    paths:")
        lines.append(f"      - results/{model_stub}/model_info.json")
        lines.append(f"      - results/{model_stub}/validation_inputs.npy")
        lines.append(f"      - results/{model_stub}/keras_reference_predictions.npy")
        lines.append(f"      - results/{model_stub}/fifo_profile_inputs.npy")
        lines.append(f"      - results/{model_stub}/fifo_profile_predictions.npy")
        lines.append(f"      - results/{model_stub}/{project_dir}/")
        lines.append(f"      - results/{model_stub}/stage1_artifacts/csim_comparison.json")
        lines.append(f"      - results/{model_stub}/stage1_artifacts/csim_metadata.json")
        lines.append(f"      - results/{model_stub}/stage1_artifacts/model_graph.fml")
        lines.append("")

        lines.append(f"{csynth_job}:")
        lines.append("  stage: csynth")
        lines.append(f"  image: {VITIS_IMAGE}")
        lines.append("  tags:")
        lines.append("    - ${HLS4ML_RUNNER_TAG}")
        lines.append("  needs:")
        lines.append("    - pipeline: $PARENT_PIPELINE_ID")
        lines.append("      job: check")
        lines.append("      artifacts: true")
        lines.append(f"    - job: {csim_job}")
        lines.append("      artifacts: true")
        lines.append("  script:")
        lines.append("    - set -euo pipefail")
        lines.append("    - source /opt/conda/etc/profile.d/conda.sh")
        lines.append("    - tar -xzf ci_artifacts/base_env.tar.gz -C /opt/conda/envs/")
        lines.append(f"    - cd {shlex.quote(run_dir)}")
        lines.append("    - conda activate hls4ml-base")
        lines.append(f"    - {CSYNTH_CMD}")
        lines.append(f"    - project_dir={shlex.quote(project_dir)}")
        lines.append('    - test -d "$project_dir"')
        lines.append(
            "    - find \"$project_dir\" -type d -path "
            "'*/vitis_unified_project/hls/csim' -prune -exec rm -rf -- {} +"
        )
        lines.append(
            "    - find \"$project_dir\" -type f "
            "\\( -name '*.log' -o -name '*.jou' \\) -delete"
        )
        lines.append(
            "    - find \"$project_dir\" -type d -name tmp.cache "
            "-prune -exec rm -rf -- {} +"
        )
        lines.append("  artifacts:")
        lines.append("    when: always")
        lines.append("    expire_in: 2 days")
        lines.append("    paths:")
        lines.append(f"      - results/{model_stub}/model_info.json")
        lines.append(f"      - results/{model_stub}/{project_dir}/hls_kernel_config.cfg")
        lines.append(f"      - results/{model_stub}/{project_dir}/hls_kernel_config_csim.cfg")
        lines.append(f"      - results/{model_stub}/{project_dir}/hls_kernel_config_cosim.cfg")
        lines.append(f"      - results/{model_stub}/{project_dir}/firmware/")
        lines.append(f"      - results/{model_stub}/{project_dir}/myproject_test.cpp")
        lines.append(f"      - results/{model_stub}/{project_dir}/tb_data/")
        lines.append(
            f"      - results/{model_stub}/{project_dir}/export/axi_stream_driver.py"
        )
        lines.append(
            f"      - results/{model_stub}/{project_dir}/vitis_workspace/*/vitis-comp.json"
        )
        lines.append(
            f"      - results/{model_stub}/{project_dir}/vitis_workspace/*/vitis_unified_project/"
        )
        lines.append(
            f"      - results/{model_stub}/{project_dir}/vitis_workspace/system_link/link_system.sh"
        )
        lines.append(
            f"      - results/{model_stub}/{project_dir}/vitis_workspace/system_link/link_system.cfg"
        )
        lines.append(
            f"      - results/{model_stub}/{project_dir}/vitis_workspace/zcu102/tcl_scripts/"
        )
        lines.append(f"      - results/{model_stub}/stage1_artifacts/")
        lines.append("")

        lines.append(f"{fifo_opt_job}:")
        lines.append("  stage: fifo_opt")
        lines.append(f"  image: {VITIS_IMAGE}")
        lines.append("  tags:")
        lines.append("    - ${HLS4ML_RUNNER_TAG}")
        lines.append("  needs:")
        lines.append("    - pipeline: $PARENT_PIPELINE_ID")
        lines.append("      job: check")
        lines.append("      artifacts: true")
        lines.append(f"    - job: {csynth_job}")
        lines.append("      artifacts: true")
        lines.append("  script:")
        lines.append("    - set -euo pipefail")
        lines.append("    - source /opt/conda/etc/profile.d/conda.sh")
        lines.append("    - tar -xzf ci_artifacts/base_env.tar.gz -C /opt/conda/envs/")
        lines.append(f"    - cd {shlex.quote(run_dir)}")
        lines.append("    - conda activate hls4ml-base")
        lines.append(f"    - {FIFO_OPT_CMD}")
        lines.append(f"    - project_dir={shlex.quote(project_dir)}")
        lines.append('    - test -d "$project_dir"')
        lines.append(f"    - profiling_dir={shlex.quote(profiling_dir)}")
        lines.append('    - test -d "$profiling_dir"')
        lines.append(
            "    - find \"$profiling_dir\" -type f "
            "\\( -name '*.vcd' -o -name '*.wdb' -o -name '*.wcfg' \\) -delete"
        )
        lines.append(
            "    - find \"$profiling_dir\" -type d "
            "\\( -name '.Xil' -o -name 'xsim.dir' -o -name tmp.cache \\) "
            "-prune -exec rm -rf -- {} +"
        )
        lines.append(
            "    - python3 ../../ci/check_artifact_size.py "
            "--project-dir . --recursive --warn-only"
        )
        lines.append("  artifacts:")
        lines.append("    when: always")
        lines.append("    expire_in: 2 days")
        lines.append("    paths:")
        lines.append(f"      - results/{model_stub}/")
        lines.append("")

        lines.append(f"{cosim_job}:")
        lines.append("  stage: cosim")
        lines.append(f"  image: {VITIS_IMAGE}")
        lines.append("  tags:")
        lines.append("    - ${HLS4ML_RUNNER_TAG}")
        lines.append("  allow_failure: true")
        if skip_cosim:
            lines.append("  rules:")
            lines.append("    - when: never")
        lines.append("  needs:")
        lines.append("    - pipeline: $PARENT_PIPELINE_ID")
        lines.append("      job: check")
        lines.append("      artifacts: true")
        lines.append(f"    - job: {fifo_opt_job}")
        lines.append("      artifacts: true")
        lines.append("  script:")
        lines.append("    - set -euo pipefail")
        lines.append("    - source /opt/conda/etc/profile.d/conda.sh")
        lines.append("    - tar -xzf ci_artifacts/base_env.tar.gz -C /opt/conda/envs/")
        lines.append(f"    - cd {shlex.quote(run_dir)}")
        lines.append("    - conda activate hls4ml-base")
        lines.append(f"    - {PACKAGE_COSIM_CMD}")
        lines.append(f"    - project_dir={shlex.quote(project_dir)}")
        lines.append('    - test -d "$project_dir"')
        lines.append(f"    - profiling_dir={shlex.quote(profiling_dir)}")
        lines.append('    - test -d "$profiling_dir"')
        lines.append(
            "    - find \"$profiling_dir\" -type f "
            "\\( -name '*.vcd' -o -name '*.wdb' -o -name '*.wcfg' \\) -delete"
        )
        lines.append(
            "    - find \"$profiling_dir\" -type d "
            "\\( -name '.Xil' -o -name 'xsim.dir' -o -name tmp.cache \\) "
            "-prune -exec rm -rf -- {} +"
        )
        lines.append(
            "    - python3 ../../ci/check_artifact_size.py "
            '--project-dir "$project_dir"'
        )
        lines.append("  artifacts:")
        lines.append("    when: always")
        lines.append("    expire_in: 2 days")
        lines.append("    paths:")
        # Source-level state implementation_<model> needs to restore and
        # continue from - the same category of files csynth_job already
        # hands to fifo_opt_job - curated to a keep-list (see
        # COSIM_ARTIFACT_KEEP_GLOBS) rather than the whole vitis_unified_project/
        # tree, which is ~99.5% Vitis build scratch nothing downstream reads.
        lines.append(f"      - results/{model_stub}/model_info.json")
        lines.append(f"      - results/{model_stub}/stage1_artifacts/build_metadata.json")
        for glob in COSIM_ARTIFACT_KEEP_GLOBS:
            lines.append(
                f"      - results/{model_stub}/{project_dir}/{_gitlab_artifact_path(glob)}"
            )
        lines.append("    exclude:")
        for glob in COSIM_ARTIFACT_EXCLUDE_GLOBS:
            lines.append(f"      - results/{model_stub}/{project_dir}/{glob}")
        lines.append("")

        lines.append(f"{implementation_job}:")
        lines.append("  stage: implementation")
        lines.append(f"  image: {VITIS_IMAGE}")
        lines.append("  tags:")
        lines.append("    - ${HLS4ML_RUNNER_TAG}")
        lines.append("  allow_failure: true")
        lines.append("  needs:")
        lines.append("    - pipeline: $PARENT_PIPELINE_ID")
        lines.append("      job: check")
        lines.append("      artifacts: true")
        lines.append(f"    - job: {fifo_opt_job if skip_cosim else cosim_job}")
        lines.append("      artifacts: true")
        lines.append("  script:")
        lines.append("    - set -euo pipefail")
        lines.append("    - source /opt/conda/etc/profile.d/conda.sh")
        lines.append("    - tar -xzf ci_artifacts/base_env.tar.gz -C /opt/conda/envs/")
        lines.append(f"    - cd {shlex.quote(run_dir)}")
        lines.append("    - conda activate hls4ml-base")
        lines.append(f"    - {IMPLEMENTATION_CMD}")
        lines.append("  after_script:")
        lines.append("    - set -euo pipefail")
        lines.append(f"    - run_dir={shlex.quote(run_dir)}")
        lines.append('    - cd "$run_dir"')
        # Reads only final_reports/, which link_system.sh already populated
        # during the main script step, so this is independent of the _x/
        # cleanup below; it still runs first, and its failure is swallowed
        # (not `set -e` fatal), so a parsing bug can never skip that cleanup.
        lines.append(
            "    - 'python3 ../../ci/parse_impl_report.py --model-dir \"$(pwd)\" "
            "|| echo \"WARNING: Stage 3 report parsing failed; see output above.\"'"
        )
        lines.append(f"    - project_dir={shlex.quote(project_dir)}")
        # runme.log only exists here: it's written by v++ -l inside this
        # job's own link_system.sh run, never by cosim_<model>.
        lines.append(
            '    - impl_run_dir="$project_dir/vitis_workspace/system_link/_x/'
            'link/vivado/vpl/prj/prj.runs/impl_1"'
        )
        lines.append('    - final_reports_dir="$project_dir/final_reports"')
        lines.append(
            '    - if [ -f "$impl_run_dir/runme.log" ]; then '
            'mkdir -p "$final_reports_dir"; '
            'cp -p "$impl_run_dir/runme.log" "$final_reports_dir/impl_1_runme.log"; '
            "fi"
        )
        lines.append('    - rm -rf "$project_dir/vitis_workspace/system_link/_x"')
        lines.append("  artifacts:")
        lines.append("    when: always")
        lines.append("    expire_in: 2 days")
        lines.append("    paths:")
        lines.append(f"      - results/{model_stub}/model_info.json")
        # export/ is the complete, self-contained Stage 4 handoff
        # finalize_hil_export() assembles: system.bit, system.hwh,
        # axi_stream_driver.py, the three tb_data test-vector files it
        # copies forward, and hil_manifest.json.
        lines.append(f"      - results/{model_stub}/{project_dir}/export/")
        lines.append(f"      - results/{model_stub}/{project_dir}/final_reports/")
        lines.append(f"      - results/{model_stub}/reports/{model_stub}_impl_report.json")
        lines.append("")

        lines.append(f"{terminal_job}:")
        lines.append("  stage: terminal")
        lines.append(f"  image: {VITIS_IMAGE}")
        lines.append("  tags:")
        lines.append("    - ${HLS4ML_RUNNER_TAG}")
        lines.append("  when: always")
        lines.append("  needs:")
        chain_jobs = [csim_job, csynth_job, fifo_opt_job]
        if not skip_cosim:
            chain_jobs.append(cosim_job)
        chain_jobs.append(implementation_job)
        for chain_job in chain_jobs:
            lines.append(f"    - job: {chain_job}")
            lines.append("      artifacts: false")
        lines.append("  script:")
        lines.append(f"    - echo 'Model chain {model_stub} is terminal.'")
        lines.append("")

    lines.extend(
        [
            "compare_models:",
            "  stage: compare",
            "  image: $VITIS_IMAGE",
            "  tags:",
            "    - ${HLS4ML_RUNNER_TAG}",
            "  when: always",
            "  needs:",
        ]
    )
    for job in all_terminal_jobs:
        lines.append("    - job: " + job)
        lines.append("      artifacts: false")
    for job in all_implementation_jobs:
        lines.append("    - job: " + job)
        lines.append("      optional: true")
    lines.extend(
        [
            "  script:",
            "    - mkdir -p ci_artifacts",
            "    - python3 ci/compare_models.py",
            "  artifacts:",
            "    when: always",
            "    paths:",
            "      - ci_artifacts/model_comparison.json",
            "      - ci_artifacts/*/",
            "",
            "hil_run:",
            "  stage: hil",
            "  image: $VITIS_IMAGE",
            "  tags:",
            "    - ${HLS4ML_RUNNER_TAG}",
            "  allow_failure: true",
            # The ZCU102 is a single shared physical board: this makes GitLab
            # serialize hil_run jobs across concurrent pipelines that target
            # the same board, instead of two pipelines racing to program it.
            # ZCU102_BOARD_ID is a non-secret board identifier (validated by
            # ci/hil_ssh.py's validate_board_id() at run time), never the
            # credentials used to reach it - resource_group names must stay
            # deterministic and must not depend on secrets.
            "  resource_group: zcu102-${ZCU102_BOARD_ID}",
            "  needs:",
            "    - job: compare_models",
            "      artifacts: true",
            "  script:",
            "    - python3 ci/hil_run.py",
            "  artifacts:",
            "    when: always",
            "    expire_in: 2 days",
            "    paths:",
            "      - ci_artifacts/hil/hil_results.json",
            "      - ci_artifacts/hil/hil_results_*.json",
            "",
            "render_results:",
            "  stage: results",
            "  image: $VITIS_IMAGE",
            "  tags:",
            "    - ${HLS4ML_RUNNER_TAG}",
            "  needs:",
            "    - job: compare_models",
            "      artifacts: true",
            "    - job: hil_run",
            "      artifacts: true",
            "  script:",
            "    - python3 ci/render_dashboard.py --input ci_artifacts/model_comparison.json --hil ci_artifacts/hil/hil_results.json --template ci/dashboard_template.html --output ci_artifacts/dashboard.html",
            "    - dash_date=\"$(date -u +%d.%m.%Y)\"",
            "    - dash_hash=\"$(printf '%s' \"${CI_COMMIT_SHORT_SHA:-$CI_COMMIT_SHA}\" | cut -c1-8)\"",
            "    - dash_name=\"${dash_date}_${dash_hash}.html\"",
            "    - mv ci_artifacts/dashboard.html \"ci_artifacts/${dash_name}\"",
            "    - report_url=\"\"",
            "    - |",
            "      if [ -n \"${DASHBOARD_PUBLIC_BASE_URL:-}\" ]; then",
            "        report_url=\"${DASHBOARD_PUBLIC_BASE_URL%/}/${dash_name}\"",
            "      fi",
            "    - printf \"REPORT_FILE=%s\\nREPORT_URL=%s\\nREPORT_UPLOAD_STATUS=pending\\n\" \"${dash_name}\" \"${report_url}\" > ci_artifacts/report.env",
            "    - |",
            "      if [ -n \"${DASHBOARD_UPLOAD_BASE_URL:-}\" ]; then",
            "        upload_url=\"${DASHBOARD_UPLOAD_BASE_URL%/}/${dash_name}\"",
            "        if curl -f -T \"ci_artifacts/${dash_name}\" -X PUT \"${upload_url}\"; then",
            "          printf \"REPORT_FILE=%s\\nREPORT_URL=%s\\nREPORT_UPLOAD_STATUS=uploaded\\n\" \"${dash_name}\" \"${report_url}\" > ci_artifacts/report.env",
            "        else",
            "          echo \"WARNING: dashboard upload failed; keeping HTML as a job artifact.\"",
            "          printf \"REPORT_FILE=%s\\nREPORT_URL=%s\\nREPORT_UPLOAD_STATUS=failed\\n\" \"${dash_name}\" \"${report_url}\" > ci_artifacts/report.env",
            "        fi",
            "      else",
            "        echo \"Dashboard upload disabled; keeping HTML as a job artifact.\"",
            "        printf \"REPORT_FILE=%s\\nREPORT_URL=%s\\nREPORT_UPLOAD_STATUS=skipped\\n\" \"${dash_name}\" \"${report_url}\" > ci_artifacts/report.env",
            "      fi",
            "  artifacts:",
            "    when: always",
            "    reports:",
            "      dotenv: ci_artifacts/report.env",
            "    paths:",
            "      - ci_artifacts/model_comparison.json",
            "      - ci_artifacts/*.html",
            "",
        ]
    )
    if skip_hil:
        insert_at = lines.index("  resource_group: zcu102-${ZCU102_BOARD_ID}")
        lines[insert_at:insert_at] = ["  rules:", "    - when: never"]
        render_at = lines.index("render_results:")
        hil_need_at = lines.index("    - job: hil_run", render_at)
        del lines[hil_need_at : hil_need_at + 2]

    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {out_file}")


if __name__ == "__main__":
    main()
