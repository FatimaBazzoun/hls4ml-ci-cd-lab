# Stage 1 csim/csynth and Stage 2 continuation technical summary

This report documents the Stage 1 C-simulation/C-synthesis implementation, the
Stage 2 continuation flow, and the later artifact-cleanup and shell-quoting work.

## Scope and repository checkpoints

- Branch inspected: `fatima-artifact-cleanup`
- Original base: `2ea77d68ff20e9445d9071fb60ae4d03c7337706`
  (`fixes for HIL stage`)
- Successful four-model checkpoint:
  `9f69937d0f1a42b625dbb81924e2236289de6200`
- Artifact-cleanup and quoting commit:
  `469c8c9ec91e5bb6fd18029d6ab87c73a2ad849b`

The base was established from local Git metadata: `origin/HEAD` points to
`origin/main`, and `git merge-base origin/main HEAD` returns `2ea77d6`. It is
therefore the exact common ancestor with the repository's locally recorded
default branch, rather than a base inferred from dates or commit messages.

## 1. Executive summary

Before this work, the parent pipeline selected Keras models, built a reusable
Conda environment, and generated one monolithic `build_<model>` child job per
model. That job regenerated the hls4ml project and requested synthesis, RTL
cosimulation, export-related behavior, implementation, and bitstream creation
in one invocation. C simulation was not requested and no numeric comparison
against Keras was performed.

Task 2 introduced an explicit Stage 1 that generates the project, runs C
simulation, compares its output with Keras, runs C synthesis, preserves the
synthesis report, and records enough metadata to continue later. Each matching
Stage 2 job restores that synthesized workspace and performs package, RTL
cosimulation, system linking, implementation, and bitstream generation without
regenerating the model or repeating synthesis.

The four-model staged flow and its numerical/precision corrections were proven
by a real successful pipeline at `9f69937`. Commit `469c8c9` then reduced Stage
1 artifacts and safely quoted model-derived shell values. Its static,
artifact-simulation, shell-safety, and continuation dry-run checks passed; its
real GitLab/Vitis runtime behavior must not be called successful until the
cleanup pipeline finishes.

| Concern | Before | Now |
|---|---|---|
| Per-model flow | One broad `build_*` job | `stage1_*` then matching `build_*` |
| C simulation | Absent | Explicit `vitis-run --csim` |
| Numeric check | None | Keras-versus-csim `allclose` check |
| Synthesis | Grouped with later work | Explicit Stage 1 `v++ -c` |
| Later work | Same generation/build invocation | Continue restored workspace |
| Artifacts | Broad result tree plus environment/model | Curated continuation set |
| Shell safety | Unsafe interpolation possible | Model-derived values use `shlex.quote()` |

## 2. Relevant commit history

### `2ea77d68ff20e9445d9071fb60ae4d03c7337706` (`2ea77d6`)

Message: `fixes for HIL stage`

This is the exact merge-base and original pipeline baseline.

### `f3f050a6d075344c45b42baf55e072db5693ed7c` (`f3f050a`)

Message: `Implement staged csim and csynth pipeline`

Files changed:

- added `ci/csim_compare.py`;
- modified `ci/generate_child_pipeline.py`;
- added `ci/parse_csynth_report.py`;
- substantially modified `hls4ml_build.py`;
- added `tests/fixtures/vitis_2023_2_top_csynth.xml`;
- added five task-specific test modules.

This commit introduced paired Stage 1/Stage 2 jobs, explicit csim and csynth,
Keras comparison, report preservation, build metadata, report fingerprinting,
path relocation, and continuation through package/cosim/linking. It is part of
the successful checkpoint.

### `0728c54cd78eef44a4344c2ddc33f34cd4265210` (`0728c54`)

Message: `Preserve inferred output and softmax accumulators`

Files: `hls4ml_build.py`, `tests/test_csim_compare.py`.

It stopped replacing inferred accumulators for `output_dense`,
`output_dense_linear`, and `softmax` with blanket `fixed<8,4>` types.

### `3202b1a7dc22732a139582c534ae3b9fd6bc4006` (`3202b1a`)

Message: `Preserve convolution precision and refine softmax LUT`

Files: `hls4ml_build.py`, `tests/test_csim_compare.py`.

It preserved inferred accumulators for `QConv2DBatchnorm`, `MaxPooling2D`, and
their generated linear layers, and set softmax `TableSize=16384`.

### `9f69937d0f1a42b625dbb81924e2236289de6200` (`9f69937`)

Message: `tests done(end-end works)`

This is an empty checkpoint commit: it changed no files but records the tree
that completed the successful four-model end-to-end pipeline.

### `469c8c9ec91e5bb6fd18029d6ab87c73a2ad849b` (`469c8c9`)

Message: `Scope and safely quote Stage 1 artifacts`

Files: `ci/generate_child_pipeline.py`, `tests/test_pipeline_generation.py`,
and `tests/test_artifact_selection.py`.

It removed the environment and copied model from Stage 1 artifact selection,
made Stage 2 download the environment from the parent check job, deleted
disposable project content after successful Stage 1 execution, and safely
quoted model-derived shell values.

## 3. Original parent/child flow

The parent `check` job reads `MODELS_DIR` and optional comma-separated
`TEST_MODELS`. Requested files must exist and end in `.h5` or `.keras`; without
an explicit list, all eligible model files are selected in sorted order. Their
paths are written one per line to `ci_artifacts/models_to_test.txt`.

The same job creates or restores `hls4ml-base` and archives it as
`ci_artifacts/base_env.tar.gz`. `generate_model_pipeline` then runs
`ci/generate_child_pipeline.py`, and `run_model_pipeline` triggers the generated
child YAML while forwarding `PARENT_PIPELINE_ID`.

Originally the generator emitted one parallel `build_<model>` job per model.
Each job downloaded the parent check artifacts, extracted the environment,
copied the model and build script into `results/<model>`, generated
`model_info.json`, and ran the equivalent of:

```bash
python3 -u hls4ml_build.py --synth --cosim --export --bitfile \
  --model fashion_dense_8_bit.h5
```

There was no `--csim`. Synthesis, RTL cosimulation, packaging/export behavior,
implementation, and bitstream production were grouped into the same job. Each
job uploaded all of `results/<model>/` with `when: always` and was
`allow_failure: true`. `compare_models` optionally consumed all model jobs,
then `hil_run` consumed its JSON/artifacts, and `render_results` produced the
dashboard.

```text
Parent check
  -> child generation
  -> parallel monolithic build_<model> jobs
  -> compare_models
  -> HIL
  -> result rendering
```

## 4. Current architecture

```text
Parent check
  -> generate child pipeline
  -> parallel stage1_<model> jobs
  -> corresponding build_<model> Stage 2 jobs
  -> compare_models
  -> hil_run
  -> render_results
```

Stage 1 performs, in order:

1. extract the parent environment and prepare `results/<model>`;
2. copy the selected model;
3. generate `model_info.json`;
4. load the model, make Keras reference predictions, and generate the project;
5. run C simulation;
6. compare csim output with Keras output;
7. run C synthesis;
8. locate, parse, and preserve the top-level synthesis XML;
9. write continuation metadata and its report fingerprint;
10. remove disposable csim/log/journal/cache content;
11. upload only declared continuation artifacts.

Stage 2 performs, in order:

1. download `base_env.tar.gz` from the parent `check` job;
2. download the matching Stage 1 workspace;
3. restore and activate the Python environment;
4. enter the matching model result directory;
5. invoke `--continue-after-synth`;
6. relocate and validate the restored project;
7. package the existing synthesized project;
8. run RTL cosimulation;
9. run `link_system.sh` for linking, implementation, and bitstream outputs.

Continuation does not call model loading, hls4ml conversion, compilation, or
`v++ -c`, so it cannot intentionally regenerate the model or repeat csynth.

## 5. File-by-file changes

### `.gitlab-ci.yml`

Current relevant range: lines 1-121. It was not modified by this task. It still
selects models, creates the environment, generates child YAML, and forwards the
parent pipeline ID. The dynamic generator contains the Stage 1/Stage 2 split.
The parent check artifact has no explicit `expire_in`.

### `ci/generate_child_pipeline.py`

Current ranges: imports/constants 1-15; `slug()` 18-27; list/stages 30-42;
per-model values 46-57; Stage 1 59-139; Stage 2 141-164; downstream jobs
166-250.

`BUILD_CMD` was replaced by `STAGE1_CMD` and `CONTINUE_CMD`. The generator now
emits `stage1`, `build`, `compare`, `hil`, and `results` stages; creates one
Stage 1/Stage 2 chain per model; carries explicit tolerance variables; declares
parent and model-specific artifact dependencies; scopes Stage 1 artifacts;
sets `expire_in: 2 days`; emits cleanup commands; and applies `shlex.quote()`.

### `hls4ml_build.py`

Current ranges: precision configuration 22-56; CLI 59-95; validation 98-120;
metadata helpers 123-189; relocation 192-221; project validation 224-280;
continuation 282-394; conversion 397-507; Stage 1 509-583.

New flags are `--inputs`, `--csim-atol`, `--csim-rtol`, and
`--continue-after-synth`. Stage 1 generates Keras reference predictions,
converts the model, runs direct Vitis csim and csynth commands, compares output,
preserves reports, and writes metadata. Stage 2 loads that metadata, relocates
paths, validates required content, verifies the report fingerprint, packages,
cosimulates, and links the system.

### `ci/csim_compare.py`

Current ranges: `parse_tolerance()` 13-26; `load_csim_output()` 29-37;
`compare_outputs()` 40-86; `compare_files()` 89-112.

This new module validates finite non-negative tolerances, loads Vitis output,
checks shape and finite values, applies `numpy.allclose`, records metrics in
`csim_comparison.json`, and raises an actionable error on failure.

### `ci/parse_csynth_report.py`

Current ranges: metric paths 13-30; `parse_integer()` 33-41;
`synthesis_identity()` 44-58; `locate_report()` 61-92;
`parse_and_preserve()` 95-126.

This new module identifies the XML for the generated top, rejects missing or
ambiguous reports, copies the source XML unchanged, and writes normalized LUT,
FF, BRAM, DSP, latency, and II values to `csynth_report.json`.

### Unchanged dependencies

`ci/model_metadata.py`, `ci/compare_models.py`, `ci/hil_run.py`,
`ci/hil_bench.py`, `ci/render_dashboard.py`, and the dashboard template were
not modified. They continue to provide model metadata, aggregation, HIL, and
rendering after the new Stage 2 boundary.

### Tests and fixture

- `tests/test_pipeline_generation.py`: generated graph, dependencies,
  tolerances, artifacts, cleanup, invariants, malicious names, continuation.
- `tests/test_artifact_selection.py`: curated path selection.
- `tests/test_csim_compare.py`: comparison behavior and precision policy.
- `tests/test_csynth_report.py`: parsing and preservation.
- `tests/test_vitis_continuation.py`: relocation and no-resynthesis behavior.
- `tests/fixtures/vitis_2023_2_top_csynth.xml`: representative parser fixture.

## 6. Generator details

`models_to_test.txt` is read as stripped non-empty lines. `slug()` replaces
characters outside `[A-Za-z0-9_]` only for GitLab job identifiers. Original
file values remain intact and are quoted for the shell.

All `stage1_*` jobs share the `stage1` stage and may run in parallel. Each
Stage 2 job directly needs its matching Stage 1 job, creating independent
model chains rather than a global barrier.

Representative dependency:

```yaml
needs:
  - pipeline: $PARENT_PIPELINE_ID
    job: check
    artifacts: true
  - job: stage1_fashion_dense_8_bit
    artifacts: true
```

The first entry downloads `base_env.tar.gz` from the parent pipeline's `check`
job. The second downloads the matching synthesized workspace from the child
Stage 1 job. Before cleanup, Stage 2 only needed Stage 1 because Stage 1
redundantly uploaded the parent environment archive.

Stage 1 is not `allow_failure`; numerical or synthesis failures fail the chain.
Stage 2 remains `allow_failure: true`, and downstream comparison uses optional
needs so successful models can still be reported.

Quoted model-derived values include `run_dir`, copy source/destination,
metadata model/input/label arguments, build model/input arguments,
`project_dir`, and the Stage 2 `cd` path.

Normal input remains straightforward:

```bash
cp models/fashion_dense_8_bit.h5 \
  results/fashion_dense_8_bit/fashion_dense_8_bit.h5
```

A hostile name becomes a literal shell word:

```bash
cp 'models/evil$(touch MALFORMED_MARKER).h5' \
  'results/evil$(touch MALFORMED_MARKER)/evil$(touch MALFORMED_MARKER).h5'
```

The `$()` is data and cannot execute.

## 7. Build-script details

Stage 1 is recognized when `--csim` and `--synth` are present without cosim,
bitfile, or export. It requires explicit finite non-negative tolerances and an
input array. It predicts with Keras, writes reference output, builds the
Vitis Unified project, then runs:

```bash
vitis-run --mode hls --csim --config <config> \
  --work_dir vitis_unified_project

v++ -c --mode hls --config <config> \
  --work_dir vitis_unified_project
```

`compare_files()` compares Keras output with `tb_data/csim_results.log`.
`parse_and_preserve()` then records the correct synthesis report, and
`write_build_metadata()` records the model, output/workspace paths, project,
top, operations, report path, SHA-256, and mtime.

Continuation rejects every conversion/build flag. It relocates the old Stage
1 output prefix in three kernel configs and `vitis-comp.json`; validates
firmware, testbench data, configs, workspace, linker content, TCL scripts, top
name, and referenced paths; and verifies the report hash before package, after
package, and after cosim. It then runs package, RTL cosim, and
`./link_system.sh`. Using the synthesized workspace avoids duplicate synthesis
and proves the artifact handoff is real.

## 8. Numerical correctness and precision

A successful csim process does not prove correct values. The comparator checks:

```text
|actual - reference| <= atol + rtol * |reference|
```

using `numpy.allclose`. The validated configuration was:

- `CSIM_ATOL=0.125`
- `CSIM_RTOL=0.0`

The JSON records sample/output counts, pass status, tolerances, maximum absolute
error, and maximum relative error. Shape mismatch, NaN/infinity, invalid
tolerance, or a value outside tolerance fails Stage 1.

The initial blanket `fixed<8,4>` accumulator override damaged inferred output
dense and softmax precision, producing negative or inaccurate values. The
fixes preserved inferred accumulators for output dense, generated output
linear, softmax, all `QConv2DBatchnorm` and `MaxPooling2D` layers, and their
generated linear layers. Softmax table size became `16384`. Ordinary layers
retain the explicit 8-bit/16-bit defaults.

Real successful dense-model artifact evidence:

- samples: `1000`;
- outputs: `10000`;
- maximum absolute error: `0.09242504835128784`;
- mean absolute error: `0.0040081708832846973`;
- argmax agreement: `982/1000` (`98.2%`);
- rows with any value outside tolerance: `0`.

The counts and maximum error are recorded in `csim_comparison.json`; the mean,
argmax, and row count were derived from the real artifact's reference and csim
files. `0.125` and `0.0` are configuration values, not measured errors.

## 9. Synthesis report parsing

The real dense top report was:

```text
hls4ml_project_fashion_dense_8_bit_unified/
  vitis_workspace/fashion_de_project/vitis_unified_project/
  hls/syn/report/fashion_de_project_axi_stream_csynth.xml
```

The parser confirms the XML structure and `TopModelName`, prefers the exact
`<top>_csynth.xml`, and preserves it under `stage1_artifacts/reports/`. It maps
Vitis XML fields to LUT, FF, BRAM_18K, DSP, best/worst latency, and min/max II.

Real dense values:

- LUT: `606640`
- FF: `55535`
- BRAM: `34`
- DSP: `19`
- latency min/max: `null`
- II min/max: `null`

Vitis reported latency/II as `undef`. JSON `null` accurately represents an
undefined/non-numeric tool result; inventing zero would be misleading. Fixture
tests separately exercise numeric and missing values, XML preservation, no
report, and ambiguity.

## 10. Metadata and continuation

`model_info.json` contains model/dataset/accuracy information for comparison
and rendering. `build_metadata.json` is the continuation contract and contains
the model, absolute Stage 1 output/workspace paths, generated project name and
top, `operations: ["csim", "csynth"]`, report path, report SHA-256, and mtime.

The preserved XML is evidence of the actual synthesis. Stage 2 relocates old
absolute paths after artifact extraction and checks every required file before
invoking a tool. It fails early for missing/invalid metadata, missing configs,
firmware, testbench or workspace content, stale referenced paths, top mismatch,
missing report, report hash mismatch, or missing Vitis executable.

## 11. Artifact handling

Before cleanup, Stage 1 included or retained the environment archive, copied
`.h5`, full synthesized workspace, `hls/csim`, `csim.exe`, object/dependency
files, logs, journals, `tmp.cache`, reports, and continuation files.

Current Stage 1 paths for model `<m>` are:

```text
results/<m>/model_info.json
results/<m>/hls4ml_project_<m>_unified/hls_kernel_config.cfg
results/<m>/hls4ml_project_<m>_unified/hls_kernel_config_csim.cfg
results/<m>/hls4ml_project_<m>_unified/hls_kernel_config_cosim.cfg
results/<m>/hls4ml_project_<m>_unified/firmware/
results/<m>/hls4ml_project_<m>_unified/myproject_test.cpp
results/<m>/hls4ml_project_<m>_unified/tb_data/
results/<m>/hls4ml_project_<m>_unified/export/axi_stream_driver.py
results/<m>/hls4ml_project_<m>_unified/vitis_workspace/*/vitis-comp.json
results/<m>/hls4ml_project_<m>_unified/vitis_workspace/*/vitis_unified_project/
results/<m>/hls4ml_project_<m>_unified/vitis_workspace/system_link/link_system.sh
results/<m>/hls4ml_project_<m>_unified/vitis_workspace/system_link/link_system.cfg
results/<m>/hls4ml_project_<m>_unified/vitis_workspace/zcu102/tcl_scripts/
results/<m>/stage1_artifacts/
```

`base_env.tar.gz` is downloaded separately under `ci_artifacts/`, while Stage 1
content is under `results/`, so the two dependencies do not collide.

Measured cleanup on the real dense artifact:

| Metric | Before | After |
|---|---:|---:|
| Files | 1,528 | 1,467 |
| Directories | 89 | 83 |
| Uncompressed bytes | 3,929,802,008 | 3,904,796,539 |
| Bytes removed | | 25,005,469 |

Removed content comprised 16 `hls/csim` files (11,590,880 bytes), 43 logs
(13,413,297 bytes), one journal (1,230 bytes), and one `tmp.cache` content file
(62 bytes), plus six directory entries. Separately, excluding the environment
archive avoids re-uploading a real 685,695,338-byte entry; the dense copied
model was another 229,376 bytes.

## 12. Cleanup safety

```bash
project_dir=<quoted-project>
test -d "$project_dir"
find "$project_dir" -type d \
  -path '*/vitis_unified_project/hls/csim' \
  -prune -exec rm -rf -- {} +
find "$project_dir" -type f \
  \( -name '*.log' -o -name '*.jou' \) -delete
find "$project_dir" -type d -name tmp.cache \
  -prune -exec rm -rf -- {} +
```

Every search begins at the verified project directory. `find` does not use
`-L`, so it does not follow directory symlinks. `--` protects `rm` from a path
beginning with a dash. `set -euo pipefail` prevents cleanup after failed csim,
comparison, csynth, parsing, or metadata creation. `artifacts: when: always`
means GitLab attempts artifact collection after failure; it does not cause
later cleanup commands to execute after the shell has stopped.

Shell-safety tests cover command substitution, backticks, semicolons, spaces,
single and double quotes, wildcards, leading dash, and `../`. They parse the
generated arguments, run Bash syntax validation, execute a scoped cleanup
harness, check that marker commands never run, and check that outside files
remain. `shlex.quote()` turns each complete value into one literal shell word.

## 13. Tests

The 35-test verification audit covered:

- four parallel model chains and model-specific Stage 2 dependencies;
- parent `check` dependencies;
- safe job-name generation;
- Stage 1 flags, required tolerances, and two-day expiry;
- artifact selection and required continuation retention;
- cleanup ordering and project scope;
- numerical/build invariants;
- hostile filename quoting and Bash syntax;
- Stage 2 continuation without synthesis or model loading;
- downstream compare/HIL/render reachability;
- comparison pass/fail, shape, finite-value, and tolerance behavior;
- generated precision and softmax table configuration;
- report metrics, preservation, nulls, absence, and ambiguity;
- continuation relocation, ordering, metadata, and missing-workspace failures.

Latest recorded result: **35 tests passed**. This was obtained during the
verification audit before/around the cleanup commit; it is not a property
stored inside the commit and was not rerun while creating this note.

## 14. Important commands

```bash
# Metadata
python3 ../../ci/model_metadata.py --model <model> --output model_info.json \
  --inputs <X_test.npy> --labels <labels.npy>

# Stage 1 entry point
python3 -u ../../hls4ml_build.py --csim --synth \
  --csim-atol "$CSIM_ATOL" --csim-rtol "$CSIM_RTOL" \
  --model <model> --inputs <X_test.npy>

# Stage 2 entry point
python3 -u ../../hls4ml_build.py --continue-after-synth

# Package and cosim (issued internally)
vitis-run --mode hls --package --config <config> --work_dir vitis_unified_project
vitis-run --mode hls --cosim --config <config> --work_dir vitis_unified_project

# Implementation/system linking
./link_system.sh

# Environment restoration
tar -xzf ci_artifacts/base_env.tar.gz -C /opt/conda/envs/
```

## 15. Acceptance criteria

| Criterion | Implementation/tests | Real evidence | Status |
|---|---|---|---|
| csim matches Keras | build script, comparator, numerical tests | Dense real artifact passed 10,000 outputs | Proven at `9f69937` |
| csynth and metrics | direct `v++`, XML parser/tests | Dense real LUT/FF/BRAM/DSP artifact | Proven at `9f69937` |
| candidate parallelism | generated stages/needs tests | Successful four-model flow | Proven at `9f69937` |
| limited two-day artifacts | curated paths, cleanup, expiry tests | Real-artifact cleanup simulation | Real cleanup runtime still pending |

The first three criteria were demonstrated by the successful four-model
pipeline. The newest cleanup passed static, artifact-simulation, shell-safety,
and continuation dry-run checks, but its real pipeline result must wait for the
currently running validation.

## 16. Risks and caveats

- Parent-to-child artifact download behavior still needs confirmation in the
  real cleanup runtime.
- The parent `check` artifact has no explicit `expire_in`; instance/default
  retention applies even though Stage 1 artifacts expire after two days.
- Vitis package/cosim must be confirmed after removing csim/log/cache content.
- Runner deletion, network/storage loss, unavailable platform tools, and board
  outages are infrastructure failures, not automatically code failures.
- Missing continuation files, incorrect dependency wiring, bad relocation,
  report-hash changes, shell interpretation, or removal of required project
  content are code failures.
- Latency and II remain null when Vitis reports `undef`.
- `469c8c9` is not fully runtime-validated until its pipeline completes.

## 17. Final before-versus-now table

| Concern | Before | Now | File | Validation |
|---|---|---|---|---|
| csim | Absent | Explicit Stage 1 operation | build script/generator | Real success |
| Keras comparison | None | `allclose` plus JSON | `ci/csim_compare.py` | Real artifact/tests |
| csynth | Broad build call | Direct `v++ -c` | `hls4ml_build.py` | Real success |
| Stage separation | One job | Stage 1 then Stage 2 | generator | Four-model success |
| Continuation | Same broad invocation | Restored workspace | build script | Success/dry-run tests |
| Parallelism | Parallel monolithic jobs | Parallel model chains | generator | Real success |
| Reports | Downstream only | Original XML plus JSON | parser/build script | Real artifact |
| Tolerances | None | ATOL 0.125, RTOL 0.0 | comparator/generator | Real artifact |
| Precision | Blanket accumulators | Preserve inferred critical layers | build script | Tests/real csim |
| Environment | Re-uploaded per Stage 1 | Parent artifact dependency | generator | Runtime pending |
| Copied model | Uploaded | Excluded | generator | Static tests |
| csim binaries | Retained | Removed after success | generator | Simulation; runtime pending |
| Logs/cache | Retained | Scoped deletion | generator | Safety tests; runtime pending |
| Shell quoting | Unsafe interpolation | `shlex.quote()` | generator | Hostile-name tests |
| Tests | No task suite | 35 task tests | `tests/` | 35-pass audit |

## 18. One-minute mentor explanation

We split each model's original monolithic Vitis job into two stages. Stage 1
now generates the hls4ml project, runs C simulation, checks its outputs against
Keras, runs C synthesis, and preserves the original report plus continuation
metadata. Stage 2 restores that exact synthesized workspace and continues with
package, RTL cosimulation, implementation, and bitstream generation without
regenerating the model or repeating synthesis.

The staged flow, numerical precision fixes, report parsing, and four parallel
model chains were successfully demonstrated at `9f69937`. Commit `469c8c9`
then made the artifacts smaller and safer by sourcing the environment from the
parent, excluding the copied model, deleting disposable build content, and
quoting model-derived shell values. Those changes passed the 35-test audit and
artifact/shell simulations; the running pipeline is validating the reduced
artifact set in the real GitLab/Vitis continuation path.
