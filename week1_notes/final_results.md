# Week 1 Final Results

## Run summary

- Branch: `fatima-pipeline-reproduction`
- Commit: `fb9896757c83d0bf294185d070fb6641145f2b88`
- Pipeline completion status: passed

| Major stage/job | Status |
| --- | --- |
| Parent `check` | Passed |
| Parent `generate_model_pipeline` | Passed |
| Parent `run_model_pipeline` / generated child pipeline | Passed |
| `build_fashion_dense_8_bit` | Passed |
| `build_fashion_cnn_8_bit_a` | Passed |
| `build_fashion_cnn_8_bit_b` | Passed |
| `build_fashion_skip_8_bit` | Passed |
| `compare_models` | Passed |
| `hil_run` | Passed |
| `render_results` | Passed |

## Required results

| Model | Accuracy | HLS latency | HIL latency | HIL throughput | Total power |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fashion_dense_8_bit` | 89.6% (raw fraction: `0.896`) | 13.570 us | 527.51 µs (raw: `0.0005275108851492405` s) | 26153.15 inferences/s (raw: `26153.14857260752`) | 3.996 W |
| `fashion_cnn_8_bit_a` | 89.0% (raw fraction: `0.89`) | 13.570 us | 524.26 µs (raw: `0.0005242610350251198` s) | 26193.48 inferences/s (raw: `26193.481665557567`) | 4.274 W |

## Exact value provenance

The final JSON below is `week1_notes/artifacts/latest/render_results/extracted/ci_artifacts/model_comparison.json`.

| Model | Value | Final JSON key and line | Original source |
| --- | --- | --- | --- |
| `fashion_dense_8_bit` | Accuracy `0.896` fraction | `model_test_accuracy`, line 524; unit `model_test_accuracy_unit` | `compare_models/extracted/ci_artifacts/fashion_dense_8_bit/model_info.json`, line 120 (`model_test_accuracy`); unit at line 122 |
| `fashion_dense_8_bit` | HLS latency `13.570 us` | `hls_latency_avg_us`, line 530 | `compare_models/extracted/ci_artifacts/fashion_dense_8_bit/hls_compile.rpt`, line 28: `fashion_de_project`, 2714 cycles, `1.357e+04` ns |
| `fashion_dense_8_bit` | HIL latency `0.0005275108851492405 s` | `hil_latency`, line 556; `latency_unit`, line 563 | Produced by the successful board-side HIL benchmark and merged into the final render JSON; it is absent from the pre-HIL compare JSON |
| `fashion_dense_8_bit` | Throughput `26153.14857260752 inferences/s` | `hil_sample_throughput`, line 558; `throughput_unit`, line 564 | Produced by the successful board-side HIL benchmark and merged into the final render JSON; it is absent from the pre-HIL compare JSON |
| `fashion_dense_8_bit` | Total power `3.996 W` | `power_total_w`, line 402 | `compare_models/extracted/ci_artifacts/fashion_dense_8_bit/impl_1_power_routed.rpt`, line 33, `Total On-Chip Power (W)` |
| `fashion_cnn_8_bit_a` | Accuracy `0.89` fraction | `model_test_accuracy`, line 134; unit `model_test_accuracy_unit` | `compare_models/extracted/ci_artifacts/fashion_cnn_8_bit_a/model_info.json`, line 120 (`model_test_accuracy`); unit at line 122 |
| `fashion_cnn_8_bit_a` | HLS latency `13.570 us` | `hls_latency_avg_us`, line 140 | `compare_models/extracted/ci_artifacts/fashion_cnn_8_bit_a/hls_compile.rpt`, line 28: `fashion_cn_project`, 2714 cycles, `1.357e+04` ns |
| `fashion_cnn_8_bit_a` | HIL latency `0.0005242610350251198 s` | `hil_latency`, line 166; `latency_unit`, line 173 | Produced by the successful board-side HIL benchmark and merged into the final render JSON; it is absent from the pre-HIL compare JSON |
| `fashion_cnn_8_bit_a` | Throughput `26193.481665557567 inferences/s` | `hil_sample_throughput`, line 168; `throughput_unit`, line 174 | Produced by the successful board-side HIL benchmark and merged into the final render JSON; it is absent from the pre-HIL compare JSON |
| `fashion_cnn_8_bit_a` | Total power `4.274 W` | `power_total_w`, line 12 | `compare_models/extracted/ci_artifacts/fashion_cnn_8_bit_a/impl_1_power_routed.rpt`, line 33, `Total On-Chip Power (W)` |

## Artifact files and locations

- Render archive: `week1_notes/artifacts/latest/render_results/artifacts.zip`
- Final JSON: `week1_notes/artifacts/latest/render_results/extracted/ci_artifacts/model_comparison.json`
- Dashboard: `week1_notes/artifacts/latest/render_results/extracted/ci_artifacts/15.07.2026_fb989675.html`
- Compare archive: `week1_notes/artifacts/latest/compare_models/artifacts (1).zip`
- Pre-HIL comparison JSON: `week1_notes/artifacts/latest/compare_models/extracted/ci_artifacts/model_comparison.json`
- Original per-model reports: `week1_notes/artifacts/latest/compare_models/extracted/ci_artifacts/<model>/`

## Resolved issue

The initial HIL run used `ZCU102_USER=xilinx` and failed with `Permission denied (publickey,password)`. The supplied SSH key was authorized for the ZCU102 `root` account. After changing `ZCU102_USER` to `root`, the complete pipeline passed, including `hil_run` and `render_results`.

## Remaining deviations from the FDF 2026 poster

- The current reproduction does not include the legacy `fashion_dense_16_bit` baseline mentioned in the repository README.
- The reference poster's metric values were not included in the repository or downloaded artifacts, so poster differences are not calculated.
- Pipeline/job IDs and URLs and any external dashboard URL cannot be recovered from these artifact contents.
