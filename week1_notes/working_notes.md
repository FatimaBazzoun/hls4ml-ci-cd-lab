# Week 1 Working Notes

## Repository checkpoint

- Branch: `fatima-pipeline-reproduction`
- Commit: `fb9896757c83d0bf294185d070fb6641145f2b88`
- Model-generation commit: `fb98967 Generate Fashion-MNIST models for Week 1 reproduction`
- Previous CI commits: `2ea77d6 fixes for HIL stage`; `1d0506e ci: preserve project variables in child pipeline`

## Reproduction scope

The run selected and successfully built all four generated Fashion-MNIST models:

- `fashion_dense_8_bit`
- `fashion_cnn_8_bit_a`
- `fashion_cnn_8_bit_b`
- `fashion_skip_8_bit`

The parent pipeline selected the models, prepared the base environment, generated the model-specific child pipeline, and triggered it. The child pipeline completed all four parallel model builds, `compare_models`, `hil_run`, and `render_results` successfully.

## Successful run record

- Parent pipeline status: passed
- Generated child pipeline status: passed
- Commit shown by the dashboard artifact: `fb989675`
- Models selected: all four models listed above
- Per-model build statuses: all passed
- `compare_models`: passed
- `hil_run`: passed
- `render_results`: passed
- Dashboard artifact: `week1_notes/artifacts/latest/render_results/extracted/ci_artifacts/15.07.2026_fb989675.html`
- Final comparison JSON: `week1_notes/artifacts/latest/render_results/extracted/ci_artifacts/model_comparison.json`
- Parent/child pipeline IDs and URLs: not present in the downloaded artifacts
- External dashboard upload status/URL: not present in the downloaded artifacts

## Resolved HIL issue

The initial HIL attempt used `ZCU102_USER=xilinx`. The SSH connection reached the ZCU102 but failed with `Permission denied (publickey,password)`. The supplied private key's matching public key was authorized for the board's `root` account, not `xilinx`. After changing the pipeline variable to `ZCU102_USER=root`, the complete pipeline passed, including `hil_run` and `render_results`.

## Result evidence

The final HIL-enriched values are in the render artifact's `model_comparison.json`. The compare artifact contains the pre-HIL JSON and the original model metadata and implementation reports used to validate accuracy, HLS latency, and power. Detailed values and source locations are recorded in `final_results.md`.
