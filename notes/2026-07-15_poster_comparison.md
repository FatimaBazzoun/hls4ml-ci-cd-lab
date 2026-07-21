# Poster Comparison

This document records only observed reproduction values. Reference FDF 2026 poster values were not supplied with the repository or downloaded artifacts, so poster deltas are not inferred.

## Run provenance

- Branch: `fatima-pipeline-reproduction`
- Reproduction commit: `fb9896757c83d0bf294185d070fb6641145f2b88`
- Pipeline outcome: passed, including all four builds, `compare_models`, `hil_run`, and `render_results`
- Dashboard artifact: `week1_notes/artifacts/latest/render_results/extracted/ci_artifacts/15.07.2026_fb989675.html`
- Final JSON: `week1_notes/artifacts/latest/render_results/extracted/ci_artifacts/model_comparison.json`
- Original reports: `week1_notes/artifacts/latest/compare_models/extracted/ci_artifacts/<model>/`
- Pipeline IDs/URLs: not present in the downloaded artifacts
- Reference poster/source values: not provided

## Pipeline outcome

| Model | Build | Compare row | HIL metrics | Dashboard row |
| --- | --- | --- | --- | --- |
| `fashion_dense_8_bit` | Passed | Present | Present | Present |
| `fashion_cnn_8_bit_a` | Passed | Present | Present | Present |
| `fashion_cnn_8_bit_b` | Passed | Present | Present | Present |
| `fashion_skip_8_bit` | Passed | Present | Present | Present |

## Observed reproduction values

| Model | Accuracy | HLS latency | HIL latency | HIL throughput | Total power |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fashion_dense_8_bit` | 89.6% (raw fraction: `0.896`) | 13.570 us | 527.51 µs (raw: `0.0005275108851492405` s) | 26153.15 inferences/s (raw: `26153.14857260752`) | 3.996 W |
| `fashion_cnn_8_bit_a` | 89.0% (raw fraction: `0.89`) | 13.570 us | 524.26 µs (raw: `0.0005242610350251198` s) | 26193.48 inferences/s (raw: `26193.481665557567`) | 4.274 W |

The accuracy field uses the artifact's declared `fraction` unit. HLS latency and measured HIL latency are both retained because they represent different measurements. Throughput is the HIL sample throughput.

## Poster-value comparison

| Model | Metric | Reproduction value | Poster value | Difference |
| --- | --- | ---: | --- | --- |
| `fashion_dense_8_bit` | Accuracy | 89.6% (raw fraction: `0.896`) | Not supplied | Not calculated |
| `fashion_dense_8_bit` | HLS latency | 13.570 us | Not supplied | Not calculated |
| `fashion_dense_8_bit` | HIL latency | 527.51 µs (raw: `0.0005275108851492405` s) | Not supplied | Not calculated |
| `fashion_dense_8_bit` | HIL throughput | 26153.15 inferences/s (raw: `26153.14857260752`) | Not supplied | Not calculated |
| `fashion_dense_8_bit` | Total power | 3.996 W | Not supplied | Not calculated |
| `fashion_cnn_8_bit_a` | Accuracy | 89.0% (raw fraction: `0.89`) | Not supplied | Not calculated |
| `fashion_cnn_8_bit_a` | HLS latency | 13.570 us | Not supplied | Not calculated |
| `fashion_cnn_8_bit_a` | HIL latency | 524.26 µs (raw: `0.0005242610350251198` s) | Not supplied | Not calculated |
| `fashion_cnn_8_bit_a` | HIL throughput | 26193.48 inferences/s (raw: `26193.481665557567`) | Not supplied | Not calculated |
| `fashion_cnn_8_bit_a` | Total power | 4.274 W | Not supplied | Not calculated |

## Remaining deviations from the FDF 2026 poster

- The repository README identifies a legacy `fashion_dense_16_bit` poster baseline, but the current run contains only the four generated 8-bit models.
- Poster reference metric values were not provided, so agreement or numerical differences cannot be evaluated.
- Pipeline IDs, job URLs, and any externally published dashboard URL are not contained in the downloaded artifacts.
