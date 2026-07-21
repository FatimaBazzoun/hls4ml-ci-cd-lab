# Week 1 Blockers

No blocker remains for the recorded Week 1 pipeline run. The complete parent and generated child pipelines passed.

## Blocker log

| Area | Observed issue | Impact | Resolution | Current status |
| --- | --- | --- | --- | --- |
| Pipeline/runner configuration | The initial runner-tag issue prevented progress. | Jobs could not reach the complete model/HIL flow. | Runner configuration was corrected before the successful run. | Resolved. |
| Per-model build | No issue in the final run. | None. | All four model build jobs passed and produced comparison artifacts. | Passed. |
| Compare | No issue in the final run. | None. | `compare_models` passed and produced `model_comparison.json`. | Passed. |
| HIL/ZCU102 | The initial run used `ZCU102_USER=xilinx` and failed with `Permission denied (publickey,password)`. The supplied key was authorized for `root`, not `xilinx`. | HIL metrics were initially unavailable and the dashboard was blocked. | Changed `ZCU102_USER` to `root`; the existing supplied key then authenticated and `hil_run` passed. | Resolved. |
| Dashboard | The earlier failed HIL dependency blocked `render_results`. | No completed dashboard for that earlier attempt. | After the HIL username correction, `render_results` passed and produced `15.07.2026_fb989675.html`. | Passed. |

## Remaining documentation limitations

- Parent and child pipeline IDs/job URLs were not embedded in the downloaded artifacts.
- External dashboard upload status and URL were not embedded in the downloaded artifacts.
- Reference FDF 2026 poster metric values were not supplied, so no numerical poster deltas are recorded.
