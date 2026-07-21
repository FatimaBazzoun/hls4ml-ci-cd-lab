# Pipeline Stage Map

## Parent pipeline

| Stage | Job | Runs | Purpose and outputs |
| --- | --- | --- | --- |
| `check` | `check` | Once | Validates/selects models, creates or restores `hls4ml-base`, and publishes `models_to_test.txt` plus `base_env.tar.gz`. |
| `build` | `generate_model_pipeline` | Once | Reads the selected-model list and generates `ci_artifacts/model-child-pipeline.yml`. |
| `build` | `run_model_pipeline` | Once | Triggers the generated child pipeline with dependent status and forwards pipeline/YAML variables. |

The parent ID is passed as `PARENT_PIPELINE_ID`, allowing child build jobs to fetch the `check` artifacts from the parent.

## Generated child pipeline

```text
build_<model> (one parallel job per selected model; failures allowed)
        │
        └── all available build artifacts ──> compare_models
                                                  │
                                                  v
                                               hil_run
                                                  │
                                                  v
                                            render_results
```

| Stage | Job(s) | Runs | Purpose and outputs |
| --- | --- | --- | --- |
| `build` | `build_<model>` | Once per selected model, in parallel | Restores the base environment; copies the model into `results/<model>/`; records metadata; runs synthesis, RTL co-simulation, export, and bitfile generation; publishes that model's result directory. Each job has `allow_failure: true`. |
| `compare` | `compare_models` | Once | Optionally consumes every model build artifact, parses available HLS/Vivado reports, stages board artifacts, and publishes `ci_artifacts/model_comparison.json` plus per-model artifact directories. |
| `hil` | `hil_run` | Once | Consumes comparison artifacts, transfers each reportable model's bitstream/HWH/driver and test vectors to the ZCU102, runs the board benchmark, merges observed HIL metrics/statuses into `model_comparison.json`, and cleans the remote run directory. Models lacking required artifacts/files are marked skipped by the script. |
| `results` | `render_results` | Once | Renders the final JSON into a dated HTML dashboard, writes `report.env`, optionally uploads the HTML when an upload URL is configured, and retains the JSON and HTML as artifacts. |

## Status record for `fatima-pipeline-reproduction`

| Item | Status | Evidence |
| --- | --- | --- |
| Parent pipeline | Passed | User-confirmed latest successful branch pipeline; ID/URL not embedded in artifacts. |
| Generated child pipeline | Passed | All generated child stages completed. |
| `fashion_dense_8_bit` build | Passed | Model row and original reports present in the compare artifact. |
| `fashion_cnn_8_bit_a` build | Passed | Model row and original reports present in the compare artifact. |
| `fashion_cnn_8_bit_b` build | Passed | Model row and original reports present in the compare artifact. |
| `fashion_skip_8_bit` build | Passed | Model row and original reports present in the compare artifact. |
| `compare_models` | Passed | Compare artifact contains four model directories and `model_comparison.json`. |
| `hil_run` | Passed | Final render JSON contains `hil_latency`, `hil_sample_throughput`, and HIL error fields for all four models. |
| `render_results` | Passed | Render artifact contains `15.07.2026_fb989675.html` and the final HIL-enriched JSON. |

## HIL authentication resolution

The initial HIL run used `ZCU102_USER=xilinx` and reached the board, but authentication failed with `Permission denied (publickey,password)`. The supplied key was authorized for the board's `root` account. Setting `ZCU102_USER=root` resolved authentication; no pipeline code change was required, and both `hil_run` and `render_results` passed.
