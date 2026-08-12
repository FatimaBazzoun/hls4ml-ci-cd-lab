# hls4ml Model Comparison Bench

Reusable GitLab CI/CD workflow for comparing Keras/QKeras models on FPGA
hardware with the hls4ml Vitis Unified backend.

The pipeline builds selected models in parallel, runs HLS synthesis, RTL
co-simulation, implementation, bitstream export, optional hardware-in-the-loop
benchmarks on a ZCU102/PYNQ board, and renders an HTML comparison dashboard.

This repository is a workflow template. It intentionally ships with placeholder
runner, container, board, and dashboard-publishing settings so it can be adapted
to another GitLab instance, FPGA runner, board network, and artifact host. The
release package does not include trained model files or NumPy test vectors.

## Quick Start

1. Copy or clone this repository into a GitLab project with a runner that can
   run Vitis/Vivado.
2. Set `HLS4ML_RUNNER_TAG` and `VITIS_IMAGE` for your runner and Vitis image.
3. Add `.h5` or `.keras` models to `models/`.
4. Add optional HIL test vectors as `X_test_<model>.npy`,
   `y_test_<model>.npy`, and `labels_test_<model>.npy`.
5. Configure `ZCU102_HOST`, `ZCU102_USER`, and `ZCU102_SSH_KEY` if you want
   hardware-in-the-loop benchmarks.
6. Optionally configure `DASHBOARD_UPLOAD_BASE_URL` and
   `DASHBOARD_PUBLIC_BASE_URL` to publish dashboards outside GitLab artifacts.
7. Run the GitLab pipeline. Use `TEST_MODELS=model_a.h5,model_b.h5` to limit a
   run to selected models.

## Requirements

- GitLab runner with Docker or an equivalent executor, enough resources for
  Vitis builds, and tools such as `ssh`, `scp`, `ssh-keygen`, and `curl`.
- Vitis/Vivado 2023.2 container image with Conda under `/opt/conda`.
- Python 3.10 environment with TensorFlow 2.13, QKeras, hls4ml, numpy, h5py,
  pydigitalwavetools, pyyaml, and pyparsing.
- Optional ZCU102 target reachable over SSH from the CI runner. The configured
  normal user must be able to import PYNQ, create files below its own home
  directory, load the exported overlay, and access its DMA/IP devices without
  privilege escalation. If the board's PYNQ-capable interpreter is not
  `python3`, set `ZCU102_REMOTE_PYTHON` to its executable path.

The validated target is a Xilinx ZCU102 board with PYNQ. `TARGET_BOARD` currently
accepts only `zcu102`; other boards are not claimed as verified end-to-end.

For the author's CERN lab setup, `HLS4ML_RUNNER_TAG` was `fpga-mid`,
`VITIS_IMAGE` was `registry.cern.ch/ci4fpga/vivado:2023.2`, and dashboards were
published to a CERNBox/WebDAV-backed public URL. These values are examples, not
requirements.

## CI Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HLS4ML_RUNNER_TAG` | `fpga-runner` | Runner tag used by CI jobs |
| `VITIS_IMAGE` | `your-vitis-2023.2-image` | Container image used by CI jobs |
| `MODELS_DIR` | `models` | Directory scanned for `.h5` and `.keras` models |
| `TEST_MODELS` | empty | Optional comma-separated model filenames to build |
| `REUSE_FACTOR` | empty (`1` currently) | Positive-integer Stage-1 override; empty preserves repository behavior |
| `CLOCK_PERIOD_NS` | empty (`5` currently) | Finite positive Stage-1 HLS clock period in nanoseconds |
| `PROFILING_FIFO_DEPTH` | empty (`100000` currently) | Positive temporary FIFO occupancy-profiling depth |
| `TARGET_BOARD` | `zcu102` | Target-board selector; only ZCU102 is currently accepted and validated |
| `SKIP_COSIM` | `false` | `true` skips RTL COSIM and routes the post-FIFO project directly to implementation |
| `SKIP_HIL` | `false` | `true` skips the board job while comparison and dashboard generation continue |
| `DASHBOARD_PUBLIC_BASE_URL` | empty | Public base URL for rendered dashboards |
| `DASHBOARD_UPLOAD_BASE_URL` | empty | Upload base URL that accepts `curl -T ... -X PUT` |
| `ZCU102_HOST` | unset | ZCU102 hostname or IP address |
| `ZCU102_USER` | unset | SSH user for the ZCU102 |
| `ZCU102_SSH_KEY` | unset | Private SSH key as a GitLab file variable or raw key text |
| `ZCU102_BOARD_ID` | empty | Recommended non-secret physical-board identifier used by the shared-board `resource_group` and result provenance |
| `ZCU102_REMOTE_PYTHON` | `python3` | Board interpreter that can import PYNQ |
| `ZCU102_REMOTE_BASE` | `hls4ml_hil` | Relative workspace root beneath the SSH user's home directory |
| `HIL_WARMUP_ITERATIONS` | `10` | Untimed single-sample warm-up iterations |
| `HIL_LATENCY_ITERATIONS` | `100` | Timed single-sample latency iterations |
| `HIL_THROUGHPUT_DURATION_S` | `10.0` | Sustained-throughput measurement duration in seconds |
| `HIL_IDLE_WINDOW_S` | `5.0` | Idle-power sampling window in seconds |
| `HIL_POWER_INTERVAL_S` | `0.5` | Generic-hwmon diagnostic fallback interval; CERN's historical monitor uses its pinned zero-sleep sampling mode |
| `HIL_POWER_COVERAGE_OVERRIDE` | empty | Generic-hwmon diagnostic coverage assertion; it does not alter CERN rail semantics |

If `DASHBOARD_UPLOAD_BASE_URL` is not set, the rendered dashboard stays as a
GitLab job artifact. If both dashboard URL variables are set, the pipeline
uploads the dashboard and exposes the public report URL through `report.env`.

HIL runs require all three SSH variables (`ZCU102_HOST`, `ZCU102_USER`, and
`ZCU102_SSH_KEY`). Missing any of them records the board run as skipped and
causes the allowed-failure HIL job to report a warning rather than success.
SSH always uses batch mode and the supplied identity only. It does not persist
host keys (`StrictHostKeyChecking=no`, `UserKnownHostsFile=/dev/null`).

### Runtime build controls (Issue 8)

Set variables in GitLab's **Run pipeline** form; editing `.gitlab-ci.yml` is not
required. Empty configuration overrides preserve the current defaults. For
example, `TEST_MODELS=a.h5,b.h5`, `REUSE_FACTOR=4`, and
`CLOCK_PERIOD_NS=3.25` build only those models with the requested Stage-1 HLS
settings. `REUSE_FACTOR` and `PROFILING_FIFO_DEPTH` accept positive integers;
`CLOCK_PERIOD_NS` accepts a finite positive number; skip variables accept only
`true` or `false` (case-insensitive). Invalid values fail during configuration
or child-pipeline generation.

Only `SKIP_COSIM` and `SKIP_HIL` change the generated DAG. With both `false` or
unset, commands, dependencies, artifacts, and failure semantics are unchanged.
When COSIM is skipped, implementation consumes the complete post-FIFO artifact,
including the `.xo` produced by explicit post-FIFO synthesis. When HIL is
skipped, GitLab marks the board job intentionally skipped and the dashboard
renders without HIL data rather than reporting a board failure.

The runner creates `hls4ml_hil/<pipeline-id>/<job-id>/<model>` relative to the
remote user's home directory, transfers the validated Stage 3 handoff there,
and removes that model directory after success or failure. No CERN or personal
absolute path is required; all commands run as the configured normal SSH user.
Overlay/DMA and optional hwmon permissions must be granted narrowly by board
administration (for example, ownership, a device-specific group, or a udev rule
for the exact device).

`ZCU102_BOARD_ID` should be set whenever more than one physical board may be
targeted. The generated `resource_group` is `zcu102-${ZCU102_BOARD_ID}`, so all
pipelines naming the same board serialize access without including hostnames,
users, keys, or other credentials in the lock name.

## Repository Layout

- `.gitlab-ci.yml`: parent GitLab pipeline.
- `ci/generate_child_pipeline.py`: writes the generated per-model child
  pipeline.
- `hls4ml_build.py`: Stage-1 model conversion, project generation, and CSIM.
- `ci/csynth_stage.py`: initial C synthesis and estimate-report handoff.
- `ci/fifo_opt_stage.py`: FIFO profiling, depth optimization, and explicit
  post-FIFO C synthesis.
- `ci/cosim_stage.py`: final RTL COSIM and implementation handoff packaging.
- `ci/implement_stage.py`: implementation/P&R and HIL export.
- `ci/compare_models.py`: parses Vitis reports and writes
  `ci_artifacts/model_comparison.json`.
- `ci/model_metadata.py`: extracts model-card metadata from Keras/QKeras files.
- `ci/hil_run.py`: CI-side ZCU102 SSH orchestration.
- `ci/hil_bench.py`: board-side benchmark runner.
- `ci/render_dashboard.py`: renders `model_comparison.json` into HTML.
- `ci/dashboard_template.html`: self-contained dashboard template.
- `envs/environment-base.yml`: base Python environment used by build jobs.
- `models/`: user-provided models and HIL test vectors.
- `fashion_mnist_models.py`: demo model and test-vector generator.

Generated directories are intentionally ignored:

- `hls4ml_project*/`
- `results/`
- `ci_artifacts/`
- `*.log`

## Model Inputs

Models live under `models/` and must be saved as `.h5` or `.keras`.

The HIL stage expects matching NumPy files for each model:

- `models/X_test_<model_name>.npy`
- `models/y_test_<model_name>.npy`
- `models/labels_test_<model_name>.npy`

Models without matching vectors can still be built and included in report
parsing. The HIL stage records them as skipped in
`ci_artifacts/hil/hil_results.json` without modifying `model_comparison.json`.

## Build Configuration

The default build uses:

| Setting | Value |
| :--- | :--- |
| Backend | `vitis_unified` |
| Tool image | Vitis 2023.2 |
| Board | `zcu102` |
| Part | `xczu9eg-ffvb1156-2-e` |
| Clock period | `5ns` |
| IO type | `io_stream` |
| AXI mode | `axi_stream` |
| Build stages | `hls4ml_build.py --csim` → `ci/csynth_stage.py` → `ci/fifo_opt_stage.py` → `ci/cosim_stage.py` → `ci/implement_stage.py` |

The base environment installs hls4ml from the VitisUnified-branch fork
revision
`FatimaBazzoun/hls4ml.git@18d8bc114c4545426c827e1fc5af1190b3ef5022`
(branch `fatima-vitisunified-serialization-fix`). This revision fixes
serialization of configured input data and output predictions in saved
model archives while keeping the VitisUnified backend this project
depends on. Pinning the commit keeps CI runs reproducible. Precision and
reuse settings are applied in `hls4ml_build.py`.

## CI/CD Flow

The pipeline has a parent pipeline and a generated child pipeline:

1. Parent `check` selects model files, applies `TEST_MODELS`, creates or
   restores the cached `hls4ml-base` conda environment, and publishes setup
   artifacts.
2. Parent `generate_model_pipeline` writes
   `ci_artifacts/model-child-pipeline.yml`.
3. Parent `run_model_pipeline` triggers the generated child pipeline.
4. Each model has an independent, parallel chain of `csim_<model>`,
   `csynth_<model>`, `fifo_opt_<model>`, `cosim_<model>`, and
   `implementation_<model>` jobs. CSIM, CSYNTH, and FIFO failures are strict;
   COSIM and implementation use `allow_failure: true`.
5. Child `compare_models` runs with `when: always`, compares every completed
   implementation artifact available, and writes `model_comparison.json` even
   when another model path failed or was unavailable.
6. Child `hil_run` validates and copies the Stage 3 export to the ZCU102, runs
   the board benchmark, and publishes merged `ci_artifacts/hil/hil_results.json`
   and per-model `ci_artifacts/hil/hil_results_<model>.json` contracts for
   Stage 5.
7. Child `render_results` renders the HTML dashboard and optionally uploads it.

## Trust Model

This workflow is intended for self-hosted experimentation on infrastructure you
control. It loads model files, runs generated build scripts, imports generated
PYNQ drivers, copies artifacts over SSH, and runs board-side Python as the
configured normal SSH user without privilege escalation.

Only run the full pipeline on trusted model files and trusted merge requests, or
isolate public contributions on runners without board access, protected
variables, or other sensitive credentials. Keep `ZCU102_SSH_KEY` and dashboard
upload URLs protected and masked where your
GitLab instance supports that.

## HIL results and power provenance

Stage 4 retains the merged `ci_artifacts/hil/hil_results.json` and per-model
`ci_artifacts/hil/hil_results_<model>.json` files as GitLab artifacts for two
days. Each schema-v1 model entry contains correctness, latency in
microseconds, sustained inference/pixel throughput, power status, and
sensor/harness provenance. Stage 5 exposes accepted measured power under
`hil_measured_*_power_w` fields. Vivado synthesis estimates remain in the
separate unprefixed `power_total_w`, `power_dynamic_w`, and `power_static_w`
fields; they are never used as measured HIL power or as the denominator of a
measured efficiency value.

The legacy `pixels_per_image`, `pixels_per_second`, and efficiency field names
currently describe generalized input-element throughput, as made explicit by
`pixel_semantics: input_elements_per_inference`. A dense input shaped
`[None, 13]` therefore reports 13 input elements per inference; an image input
`H x W x C` reports `H*W*C`. These fields do not currently mean spatial-only
`H*W` pixels.

The CERN `edge-spaice/deployment-scripts` source is retained as a recognizable
vendored snapshot at revision
`db976b86e6dc2378630db62958598e75aeab3acd`. `ci/hil_harness.py` verifies its
revision and SHA-256 manifest and selects an explicit minimal board payload;
users, CI, and the board do not need a second clone or CERN login. The prebuilt
ARM64 binary remains excluded pending redistribution/binary-policy approval;
instead, the pinned `power_monitor_og.c` is compiled with `gcc` inside each
temporary board workspace. The adapter runs that monitor, writes CERN monotonic
markers, and directly invokes the pinned synchronized analyzer. The generic
Linux hwmon implementation remains diagnostic fallback only.

The primary CERN analyzer requires `matplotlib>=3.3` in the board-side Python
environment, as declared by the vendored harness requirements. CI does not
install it on the board. If it is unavailable, HIL falls back to generic Linux
hwmon and records the selected provider, primary-provider error, and fallback
provenance in the HIL JSON.

The historical CERN summary actually uses the monitor's logged `Total Power`
column (PS+PL+MGT) as its watts and pixels/s/W denominator; the pinned analyzer
reproduces the archived benchmark rows. HIL preserves that behavior under the
explicit coverage name `cern_zcu102_historical_ps_pl_mgt_aggregate`, records
PS/PL/MGT separately, and states that it is not confirmed total-board power.
No rail membership or aggregation is corrected locally without an approved
measurement-boundary decision.

No explicit redistribution license was found in the inspected CERN revision.
The vendored snapshot preserves origin and hashes but does not claim permission;
maintainers must confirm redistribution, attribution, and binary policy before
release or merge.

The ZCU102 path has completed a real-board validation run, including normal-user
PYNQ import and accelerator execution. Unit and mocked-orchestration tests do
not prove future SSH reachability, board availability, actual hwmon rail
availability or coverage, or behavior for models not included in that run.

## Generating Demo Models

To generate Fashion-MNIST demo models and test vectors:

```bash
python3 fashion_mnist_models.py
```

This creates four 8-bit models in `models/`. The poster run also used
`fashion_dense_16_bit.h5` as a legacy 16-bit baseline; that file is not created
by the current demo script.

| Model | Conv Filters | Approx Params | Description |
| :--- | :--- | :--- | :--- |
| `fashion_dense_8_bit.h5` | 8 | 15.8k | Dense-heavy baseline |
| `fashion_cnn_8_bit_a.h5` | 5 | 9.9k | Single-convolution tiny CNN |
| `fashion_cnn_8_bit_b.h5` | 4, 16 | 8.5k | Two-convolution tiny CNN |
| `fashion_skip_8_bit.h5` | 5, 5 | 10.1k | Tiny CNN with a residual skip connection |

Each demo model comes with matching `X_test`, `y_test`, and `labels_test` NumPy
files for HIL validation and dashboard metadata.

Example generated dashboard:
<https://gflengas.web.cern.ch/results/13.05.2026_a8a88c69_pufvd.html>
