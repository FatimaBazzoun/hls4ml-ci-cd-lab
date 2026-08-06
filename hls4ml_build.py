"""Build one Keras/QKeras model with hls4ml's Vitis Unified backend."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import hls4ml
import numpy as np
from hls4ml.utils.config import config_from_keras_model
from qkeras.utils import load_qmodel

from ci.csim_compare import compare_files, parse_tolerance
from ci.parse_csynth_report import parse_and_preserve
from ci.project_naming import derive_project_name


FIFO_PROFILE_SAMPLES = 5
FIFO_FLOW = "vitisunified:fifo_depth_optimization"
MODEL_GRAPH_FILE = "stage1_artifacts/model_graph.fml"


def configure_common(config: dict, model) -> None:
    """Apply hls4ml settings shared by all benchmark models.

    Args:
        config: hls4ml configuration generated from the loaded Keras model.
        model: Loaded Keras/QKeras model. The model name determines whether
            8-bit or 16-bit precision defaults are used.
    """
    config["Model"]["ReuseFactor"] = 1
    config["Model"]["Strategy"] = "Latency"
    result_precision = (
        "fixed<8,4,RND,SAT>"
        if model.name.endswith("_8_bit")
        else "fixed<16,6,RND,SAT>"
    )
    accum_precision = "fixed<8,4>" if model.name.endswith("_8_bit") else "fixed<20,8>"
    output_layer_name = model.layers[-1].name
    inferred_accum_layers = {"output_dense", "output_dense_linear", "softmax"}
    for layer in model.layers:
        if layer.__class__.__name__ in {"QConv2DBatchnorm", "MaxPooling2D"}:
            inferred_accum_layers.add(layer.name)
            inferred_accum_layers.add(f"{layer.name}_linear")
    inferred_accum_layers.intersection_update(config["LayerName"])
    if "softmax" in config["LayerName"]:
        config["LayerName"]["softmax"]["TableSize"] = 16384
    if (
        output_layer_name in config["LayerName"]
        and "Precision" in config["LayerName"][output_layer_name]
    ):
        config["LayerName"][output_layer_name]["Precision"]["result"] = result_precision
    for layer_name, layer_config in config["LayerName"].items():
        if "Precision" in layer_config:
            if layer_name in inferred_accum_layers:
                continue
            layer_config["Precision"]["accum"] = accum_precision


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for a single hls4ml build."""
    parser = argparse.ArgumentParser(description="HLS4ML build (Vitis Unified)")
    parser.add_argument("--model", help="Path to Keras model file")
    parser.add_argument("--inputs", help="NumPy inputs used for C simulation")
    parser.add_argument(
        "--csim-atol",
        help="Required absolute tolerance for the Stage 1 C-simulation comparison",
    )
    parser.add_argument(
        "--csim-rtol",
        help="Required relative tolerance for the Stage 1 C-simulation comparison",
    )
    parser.add_argument(
        "--continue-after-synth",
        action="store_true",
        help="Continue a restored Stage 1 project with package, cosim, and implementation",
    )
    parser.add_argument(
        "--csynth-from-csim",
        action="store_true",
        help="Run C synthesis from a restored, successfully compared C-simulation project",
    )
    parser.add_argument(
        "--fifo-opt-after-synth",
        action="store_true",
        help="Optimize FIFO depths on the serialized ModelGraph and rerun C synthesis",
    )
    parser.add_argument(
        "--package-cosim-after-synth",
        action="store_true",
        help="Package and RTL-cosimulate a restored, FIFO-optimized project",
    )
    parser.add_argument(
        "--implement-after-cosim",
        action="store_true",
        help="Implement and produce a bitstream for a cosim-verified project",
    )
    parser.add_argument("--csim", action="store_true", help="Run C simulation")
    parser.add_argument("--cosim", action="store_true", help="Run RTL co-simulation")
    parser.add_argument("--synth", action="store_true", help="Run synthesis")
    parser.add_argument(
        "--bitfile", action="store_true", help="Run implementation to generate bitfile"
    )
    parser.add_argument("--export", action="store_true", help="Export IP (ignored for Vitis Unified)")
    parser.add_argument(
        "--xpfm-path",
        default="/opt/Xilinx/Vitis/2023.2/base_platforms/xilinx_zcu102_base_202320_1/xilinx_zcu102_base_202320_1.xpfm",
        help="Platform path",
    )
    parser.add_argument(
        "--axi-mode",
        choices=["axi_stream", "axi_master"],
        default="axi_stream",
        help="AXI interface mode",
    )
    return parser.parse_args()


def require_tool(name: str) -> None:
    """Fail clearly when a required Vitis executable is unavailable."""
    if shutil.which(name) is None:
        raise RuntimeError(f"Required Vitis executable not found on PATH: {name}")


def stage1_tolerances(args: argparse.Namespace) -> tuple[float, float]:
    """Validate explicit Stage 1 comparison tolerances from the CLI."""
    try:
        atol = parse_tolerance(args.csim_atol, "--csim-atol")
        rtol = parse_tolerance(args.csim_rtol, "--csim-rtol")
    except ValueError as exc:
        raise ValueError(
            f"{exc} Pass both --csim-atol and --csim-rtol. In GitLab, set "
            "CSIM_ATOL and CSIM_RTOL for the pipeline run."
        ) from exc
    return atol, rtol


def prepare_stage1_datasets(
    model,
    input_path: Path,
    reference_path: Path,
    fifo_input_path: Path,
    fifo_reference_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare full validation data and the five-sample FIFO profiling subset."""
    validation_inputs = np.load(input_path)
    validation_predictions = np.asarray(model.predict(validation_inputs, verbose=0))
    if validation_inputs.ndim == 0 or validation_predictions.ndim == 0:
        raise ValueError("Stage 1 validation inputs and predictions must have a sample axis.")
    if validation_inputs.shape[0] != validation_predictions.shape[0]:
        raise ValueError(
            "Stage 1 validation input and prediction sample counts do not match: "
            f"{validation_inputs.shape[0]} != {validation_predictions.shape[0]}."
        )
    if validation_inputs.shape[0] < FIFO_PROFILE_SAMPLES:
        raise ValueError(
            f"Stage 1 requires at least {FIFO_PROFILE_SAMPLES} validation samples "
            "for FIFO profiling."
        )

    fifo_profile_inputs = validation_inputs[:FIFO_PROFILE_SAMPLES]
    fifo_profile_predictions = validation_predictions[:FIFO_PROFILE_SAMPLES]
    np.save(reference_path, validation_predictions)
    np.save(fifo_input_path, fifo_profile_inputs)
    np.save(fifo_reference_path, fifo_profile_predictions)
    return (
        validation_inputs,
        validation_predictions,
        fifo_profile_inputs,
        fifo_profile_predictions,
    )


def use_validation_testbench_data(
    hls_model, input_path: Path, reference_path: Path
) -> None:
    """Point subsequent project writes at the complete Stage 1 validation data."""
    hls_model.config.config["InputData"] = str(input_path)
    hls_model.config.config["OutputPredictions"] = str(reference_path)


def _fml_member_names(model_graph_path: Path) -> set[str]:
    """Return the archive member names stored inside a saved .fml file."""
    with tarfile.open(model_graph_path, mode="r:gz") as archive:
        return {member.name for member in archive.getmembers()}


def verify_saved_model_graph(model_graph_path: Path) -> None:
    """Confirm a saved .fml embeds its testbench files and reloads normally."""
    names = _fml_member_names(model_graph_path)
    for member_name in ("input_data_tb.npy", "output_data_tb.npy"):
        if member_name not in names:
            raise RuntimeError(
                f"{model_graph_path} is missing expected archive member: {member_name}"
            )
    with tempfile.TemporaryDirectory(prefix="fml_verify_") as tmpdir:
        hls4ml.converters.load_saved_model(model_graph_path, output_dir=Path(tmpdir))


def save_model_graph(hls_model, model_graph_path: Path) -> None:
    """Save a ModelGraph and verify hls4ml embedded its testbench files."""
    model_graph_path = Path(model_graph_path)
    hls_model.save(model_graph_path)
    verify_saved_model_graph(model_graph_path)


def load_testbench_data(path: Path) -> np.ndarray:
    """Load an hls4ml testbench file as a two-dimensional numeric array."""
    if not path.exists():
        raise FileNotFoundError(f"Generated testbench data not found: {path}")
    try:
        return np.loadtxt(path, ndmin=2)
    except ValueError as exc:
        raise ValueError(f"Generated testbench data is not numeric: {path}") from exc


def writer_normalized_testbench_data(expected: np.ndarray) -> np.ndarray:
    """Reproduce hls4ml's ``str(value)`` testbench text round trip."""
    flattened = np.asarray(expected).reshape(expected.shape[0], -1)
    return np.fromiter(
        (float(str(value)) for value in flattened.flat),
        dtype=np.float64,
        count=flattened.size,
    ).reshape(flattened.shape)


def validate_testbench_data(
    output_dir: Path,
    expected_rows: int,
    *,
    expected_inputs: np.ndarray | None = None,
    expected_predictions: np.ndarray | None = None,
    workload: str,
) -> None:
    """Fail fast unless generated input and prediction data match a workload."""
    expected_arrays = (
        (
            output_dir / "tb_data/tb_input_features.dat",
            expected_inputs,
        ),
        (
            output_dir / "tb_data/tb_output_predictions.dat",
            expected_predictions,
        ),
    )
    loaded: list[np.ndarray] = []
    for path, expected in expected_arrays:
        if not path.exists():
            raise FileNotFoundError(f"Generated {workload} testbench data not found: {path}")
        data = load_testbench_data(path)
        loaded.append(data)
        row_count = data.shape[0]
        if row_count != expected_rows:
            raise ValueError(
                f"Generated {workload} testbench data {path} has {row_count} rows; "
                f"expected {expected_rows}."
            )
        if expected is not None:
            flattened = np.asarray(expected).reshape(expected.shape[0], -1)
            if data.shape[1] != flattened.shape[1]:
                raise ValueError(
                    f"Generated {workload} testbench data {path} has "
                    f"{data.shape[1]} columns; expected {flattened.shape[1]}."
                )
            normalized = writer_normalized_testbench_data(expected)
            if not np.allclose(data[[0, -1]], normalized[[0, -1]], rtol=0, atol=0):
                raise ValueError(
                    f"Generated {workload} testbench data {path} does not match "
                    "the intended first and last samples."
                )
    if loaded[0].shape[0] != loaded[1].shape[0]:
        raise ValueError(
            f"Generated {workload} input and prediction sample counts do not match: "
            f"{loaded[0].shape[0]} != {loaded[1].shape[0]}."
        )
    print(
        f"{workload.upper().replace(' ', '_')}_TESTBENCH "
        f"input_rows={loaded[0].shape[0]} input_columns={loaded[0].shape[1]} "
        f"prediction_rows={loaded[1].shape[0]} "
        f"prediction_columns={loaded[1].shape[1]}"
    )


def replace_with_downstream_testbench(
    output_dir: Path,
    validation_inputs: np.ndarray,
    validation_predictions: np.ndarray,
) -> None:
    """Keep the first five hls4ml-formatted rows for downstream RTL cosim."""
    validate_testbench_data(
        output_dir,
        validation_inputs.shape[0],
        expected_inputs=validation_inputs,
        expected_predictions=validation_predictions,
        workload="Stage 1 csim",
    )
    for filename in ("tb_input_features.dat", "tb_output_predictions.dat"):
        path = output_dir / "tb_data" / filename
        rows = [
            line
            for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
            if line.strip()
        ]
        path.write_text("".join(rows[:FIFO_PROFILE_SAMPLES]), encoding="utf-8")
    validate_testbench_data(
        output_dir,
        FIFO_PROFILE_SAMPLES,
        expected_inputs=validation_inputs[:FIFO_PROFILE_SAMPLES],
        expected_predictions=validation_predictions[:FIFO_PROFILE_SAMPLES],
        workload="downstream RTL cosim",
    )


def run_command(command: list[str], cwd: Path, task: str) -> None:
    """Run one Stage 1 command and fail immediately on an error."""
    print(f"Running {task}: {' '.join(command)}")
    subprocess.run(command, cwd=cwd, check=True)


def generated_top(config_path: Path) -> str:
    """Read the generated synthesis top from the hls4ml configuration."""
    for line in config_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip() == "syn.top" and value.strip():
            return value.strip()
    raise ValueError(f"Generated configuration has no syn.top value: {config_path}")


def verify_fifo_sizing_disabled(config_path: Path) -> None:
    """Require the generated cosimulation configuration to disable FIFO sizing."""
    if not config_path.exists():
        raise FileNotFoundError(f"Generated cosimulation configuration not found: {config_path}")
    settings: dict[str, str] = {}
    for line in config_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            settings[key.strip()] = value.strip()
    if settings.get("cosim.enable_fifo_sizing") != "false":
        raise ValueError(
            "Generated cosimulation configuration must contain "
            f"cosim.enable_fifo_sizing=false: {config_path}"
        )


def write_build_metadata(
    path: Path,
    *,
    model: str,
    output_dir: Path,
    workspace: Path,
    project_name: str,
    top: str,
    csynth_report: Path,
) -> None:
    """Write small Stage 1 path/configuration metadata."""
    report_stat = csynth_report.stat()
    metadata = {
        "model": model,
        "output_dir": str(output_dir),
        "workspace": str(workspace),
        "project_name": project_name,
        "top": top,
        "operations": ["csim", "csynth"],
        "csynth_report": str(csynth_report),
        "csynth_report_sha256": sha256_file(csynth_report),
        "csynth_report_mtime_ns": report_stat.st_mtime_ns,
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def write_csim_metadata(
    path: Path,
    *,
    model: str,
    output_dir: Path,
    workspace: Path,
    project_name: str,
    top: str,
    comparison: Path,
) -> None:
    """Record the successfully compared project needed by the C-synthesis job."""
    comparison_result = json.loads(comparison.read_text(encoding="utf-8"))
    if comparison_result.get("passed") is not True:
        raise ValueError("Cannot record successful CSIM metadata for a failed comparison.")
    metadata = {
        "model": model,
        "output_dir": str(output_dir),
        "workspace": str(workspace),
        "project_name": project_name,
        "top": top,
        "operations": ["csim"],
        "csim_comparison": str(comparison),
        "csim_comparison_sha256": sha256_file(comparison),
        "csim_passed": True,
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_build_metadata(path: Path) -> dict[str, object]:
    """Load and validate Stage 1 continuation metadata."""
    if not path.exists():
        raise FileNotFoundError(f"Stage 1 build metadata not found: {path}")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid Stage 1 build metadata: {path}") from exc
    required = {
        "model",
        "output_dir",
        "project_name",
        "top",
        "csynth_report",
        "csynth_report_sha256",
        "csynth_report_mtime_ns",
    }
    missing = sorted(required - metadata.keys())
    if missing:
        raise ValueError(
            f"Stage 1 build metadata is missing required fields: {', '.join(missing)}"
        )
    return metadata


def load_csim_metadata(path: Path) -> dict[str, object]:
    """Load and validate the successful-CSIM handoff metadata."""
    if not path.exists():
        raise FileNotFoundError(f"CSIM metadata not found: {path}")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid CSIM metadata: {path}") from exc
    required = {
        "model",
        "output_dir",
        "workspace",
        "project_name",
        "top",
        "operations",
        "csim_comparison",
        "csim_comparison_sha256",
        "csim_passed",
    }
    missing = sorted(required - metadata.keys())
    if missing:
        raise ValueError(f"CSIM metadata is missing required fields: {', '.join(missing)}")
    if metadata["operations"] != ["csim"] or metadata["csim_passed"] is not True:
        raise ValueError("CSIM metadata does not confirm a successful CSIM-only job.")
    return metadata


def write_fifo_depth_artifact(native_path: Path, artifact_path: Path) -> dict[str, int]:
    """Validate hls4ml's native FIFO report and copy its optimized values."""
    if not native_path.exists():
        raise FileNotFoundError(f"Native FIFO depth report not found: {native_path}")
    try:
        native_depths = json.loads(native_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid native FIFO depth report: {native_path}") from exc
    if not isinstance(native_depths, dict):
        raise ValueError("Native FIFO depth report must contain a JSON object.")

    optimized_depths: dict[str, int] = {}
    for fifo_name, depths in native_depths.items():
        if (
            not isinstance(fifo_name, str)
            or not isinstance(depths, dict)
            or not isinstance(depths.get("optimized"), int)
            or isinstance(depths.get("optimized"), bool)
            or depths["optimized"] < 0
        ):
            raise ValueError(
                "Native FIFO depth report has an invalid optimized value for "
                f"{fifo_name!r}."
            )
        optimized_depths[fifo_name] = depths["optimized"]

    artifact_path.write_text(
        json.dumps(optimized_depths, indent=2) + "\n", encoding="utf-8"
    )
    return optimized_depths


def relocate_text_file(path: Path, old_root: Path, new_root: Path) -> None:
    """Relocate only occurrences of the recorded Stage 1 output prefix."""
    if not path.exists():
        raise FileNotFoundError(f"Required generated configuration not found: {path}")
    text = path.read_text(encoding="utf-8")
    old_prefix = str(old_root)
    new_prefix = str(new_root)
    relocated = text.replace(old_prefix, new_prefix)
    path.write_text(relocated, encoding="utf-8")
    if old_prefix != new_prefix and old_prefix in path.read_text(encoding="utf-8"):
        raise ValueError(f"Path relocation is incomplete in {path}")


def config_referenced_paths(config_path: Path) -> list[Path]:
    """Return generated source/testbench paths referenced by an HLS config."""
    references: list[Path] = []
    for line in config_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition("=")
        if not separator or key not in {
            "syn.file",
            "syn.file_cflags",
            "tb.file",
            "tb.file_cflags",
        }:
            continue
        references.append(Path(value.split(",", 1)[0]))
    return references


def validate_continuation_project(
    output_dir: Path, project_name: str, top: str
) -> tuple[Path, Path, Path]:
    """Validate restored files needed by package, cosim, and implementation."""
    workspace = output_dir / "vitis_workspace"
    hls_work_dir = workspace / project_name
    hls_exec_dir = hls_work_dir / "vitis_unified_project"
    linker_dir = workspace / "system_link"
    required = [
        output_dir / "hls_kernel_config.cfg",
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
        output_dir / "firmware",
        output_dir / "myproject_test.cpp",
        output_dir / "tb_data",
        hls_work_dir / "vitis-comp.json",
        hls_exec_dir,
        linker_dir / "link_system.sh",
        linker_dir / "link_system.cfg",
        workspace / "zcu102/tcl_scripts",
        output_dir / "export/axi_stream_driver.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Restored Stage 1 project is incomplete; missing:\n - "
            + "\n - ".join(missing)
        )
    generated_top_name = generated_top(output_dir / "hls_kernel_config_csim.cfg")
    if generated_top_name != top:
        raise ValueError(
            f"Restored synthesis top {generated_top_name!r} does not match "
            f"Stage 1 metadata {top!r}."
        )
    return hls_work_dir, hls_exec_dir, linker_dir


def verify_report_fingerprint(
    report: Path, expected_sha256: str, expected_mtime_ns: int, operation: str
) -> None:
    """Fail on report-content changes and warn on timestamp-only changes."""
    current_sha256 = sha256_file(report)
    current_mtime_ns = report.stat().st_mtime_ns
    print(
        f"{operation}_CSYNTH_REPORT path={report} sha256={current_sha256} "
        f"mtime_ns={current_mtime_ns}"
    )
    if current_sha256 != expected_sha256:
        raise RuntimeError(
            f"C-synthesis report content changed during {operation}; "
            "the continuation may have rerun synthesis."
        )
    if current_mtime_ns != expected_mtime_ns:
        print(
            f"WARNING: C-synthesis report timestamp changed during {operation} "
            "while its checksum remained unchanged."
        )


def synthesize_after_csim() -> int:
    """Restore a compared CSIM project and run only explicit C synthesis."""
    run_dir = Path.cwd().resolve()
    artifact_dir = run_dir / "stage1_artifacts"
    metadata = load_csim_metadata(artifact_dir / "csim_metadata.json")
    model = str(metadata["model"])
    project_name = str(metadata["project_name"])
    top = str(metadata["top"])
    old_output_dir = Path(str(metadata["output_dir"]))
    output_dir = (run_dir / f"hls4ml_project_{model}_unified").resolve()
    workspace = output_dir / "vitis_workspace"
    comparison = artifact_dir / "csim_comparison.json"

    if sha256_file(comparison) != str(metadata["csim_comparison_sha256"]):
        raise RuntimeError("Restored CSIM comparison does not match its metadata.")
    comparison_result = json.loads(comparison.read_text(encoding="utf-8"))
    if comparison_result.get("passed") is not True:
        raise RuntimeError("Restored CSIM comparison did not pass.")

    generated_files = [
        output_dir / "hls_kernel_config.cfg",
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
        output_dir / f"vitis_workspace/{project_name}/vitis-comp.json",
    ]
    for path in generated_files:
        relocate_text_file(path, old_output_dir, output_dir)

    hls_work_dir, _, _ = validate_continuation_project(output_dir, project_name, top)
    validation_inputs = np.load(run_dir / "validation_inputs.npy")
    validate_testbench_data(
        output_dir, validation_inputs.shape[0], workload="Stage 1 csim"
    )
    require_tool("v++")
    print("STAGE1_CSYNTH_START")
    run_command(
        [
            "v++",
            "-c",
            "--mode",
            "hls",
            "--config",
            str(output_dir / "hls_kernel_config.cfg"),
            "--work_dir",
            "vitis_unified_project",
        ],
        hls_work_dir,
        "C synthesis",
    )
    print("STAGE1_CSYNTH_COMPLETE")
    csynth_result = parse_and_preserve(
        model=model,
        output_dir=output_dir,
        workspace=workspace,
        expected_top=top,
        artifact_dir=artifact_dir,
        job_root=run_dir,
        report_label="initial",
    )
    print("C-synthesis report parsed\n")

    csynth_report = Path(str(csynth_result["source_report"])).resolve()
    report_stat = csynth_report.stat()
    print(
        f"STAGE1_CSYNTH_REPORT path={csynth_report} "
        f"sha256={sha256_file(csynth_report)} "
        f"mtime_ns={report_stat.st_mtime_ns}"
    )
    write_build_metadata(
        artifact_dir / "build_metadata.json",
        model=model,
        output_dir=output_dir,
        workspace=workspace,
        project_name=project_name,
        top=top,
        csynth_report=csynth_report,
    )
    replace_with_downstream_testbench(
        output_dir,
        validation_inputs,
        np.load(run_dir / "keras_reference_predictions.npy"),
    )
    return 0


def optimize_fifos_after_synth() -> int:
    """Apply native FIFO optimization once, then explicitly rerun C synthesis."""
    run_dir = Path.cwd().resolve()
    artifact_dir = run_dir / "stage1_artifacts"
    metadata = load_build_metadata(artifact_dir / "build_metadata.json")
    model = str(metadata["model"])
    project_name = str(metadata["project_name"])
    top = str(metadata["top"])
    output_dir = (run_dir / f"hls4ml_project_{model}_unified").resolve()
    model_graph_path = run_dir / MODEL_GRAPH_FILE

    if not model_graph_path.exists():
        raise FileNotFoundError(f"Serialized hls4ml ModelGraph not found: {model_graph_path}")

    hls_model = hls4ml.converters.load_saved_model(
        model_graph_path, output_dir=run_dir
    )
    hls_model.config.config["OutputDir"] = str(output_dir)
    hls4ml.model.optimizer.get_optimizer(FIFO_FLOW).configure(
        profiling_fifo_depth=100_000
    )

    print("FIFO_OPTIMIZATION_START")
    hls_model.apply_flow(FIFO_FLOW)
    print("FIFO_OPTIMIZATION_COMPLETE")
    verify_fifo_sizing_disabled(output_dir / "hls_kernel_config.cfg")

    native_depths = output_dir / "fifo_depths.json"
    write_fifo_depth_artifact(native_depths, output_dir / "fifo_depth.json")
    save_model_graph(hls_model, model_graph_path)

    writer = hls_model.config.backend.writer
    hls_work_dir = Path(writer.get_vitis_hls_dir(hls_model)).resolve()
    workspace = Path(writer.get_vitis_unified_working_directory(hls_model)).resolve()
    validate_testbench_data(
        output_dir, FIFO_PROFILE_SAMPLES, workload="FIFO profiling"
    )
    hls_model.config.backend.prepare_sim_config_file(hls_model, True, False)
    require_tool("v++")
    print("FIFO_OPT_CSYNTH_START")
    run_command(
        [
            "v++",
            "-c",
            "--mode",
            "hls",
            "--config",
            str(output_dir / "hls_kernel_config.cfg"),
            "--work_dir",
            "vitis_unified_project",
        ],
        hls_work_dir,
        "post-FIFO C synthesis",
    )
    print("FIFO_OPT_CSYNTH_COMPLETE")

    csynth_result = parse_and_preserve(
        model=model,
        output_dir=output_dir,
        workspace=workspace,
        expected_top=top,
        artifact_dir=artifact_dir,
        job_root=run_dir,
        report_label="post_fifo",
    )
    csynth_report = Path(str(csynth_result["source_report"])).resolve()
    write_build_metadata(
        artifact_dir / "build_metadata.json",
        model=model,
        output_dir=output_dir,
        workspace=workspace,
        project_name=project_name,
        top=top,
        csynth_report=csynth_report,
    )
    return 0


def package_and_cosim_after_synth() -> int:
    """Package and RTL-cosimulate a restored, FIFO-optimized project.

    Split out of continue_after_synth() so a cosim failure - a common,
    expected outcome - doesn't burn a job that would otherwise go on to
    spend hours in link_system.sh. Hands off to implement_after_cosim()
    the same way synthesize_after_csim() hands off downstream: by
    rewriting build_metadata.json with a freshly confirmed csynth-report
    fingerprint.
    """
    run_dir = Path.cwd().resolve()
    metadata_path = run_dir / "stage1_artifacts/build_metadata.json"
    metadata = load_build_metadata(metadata_path)
    old_output_dir = Path(str(metadata["output_dir"]))
    model = str(metadata["model"])
    project_name = str(metadata["project_name"])
    top = str(metadata["top"])
    output_dir = (run_dir / f"hls4ml_project_{model}_unified").resolve()

    if not output_dir.exists():
        raise FileNotFoundError(f"Restored Stage 1 output directory not found: {output_dir}")

    generated_files = [
        output_dir / "hls_kernel_config.cfg",
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
        output_dir / f"vitis_workspace/{project_name}/vitis-comp.json",
    ]
    for path in generated_files:
        relocate_text_file(path, old_output_dir, output_dir)

    hls_work_dir, _, _ = validate_continuation_project(
        output_dir, project_name, top
    )
    validate_testbench_data(
        output_dir,
        FIFO_PROFILE_SAMPLES,
        workload="downstream RTL cosim",
    )
    for config_path in (
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
    ):
        missing_references = [
            str(path)
            for path in config_referenced_paths(config_path)
            if not path.exists()
        ]
        if missing_references:
            raise FileNotFoundError(
                f"Generated configuration {config_path} references missing paths:\n - "
                + "\n - ".join(missing_references)
            )

    report = Path(str(metadata["csynth_report"]))
    try:
        report = output_dir / report.relative_to(old_output_dir)
    except ValueError:
        report = run_dir / "stage1_artifacts/reports" / report.name
    if not report.exists():
        raise FileNotFoundError(f"Preserved C-synthesis report not found: {report}")

    expected_sha256 = str(metadata["csynth_report_sha256"])
    expected_mtime_ns = int(metadata["csynth_report_mtime_ns"])
    verify_report_fingerprint(
        report, expected_sha256, expected_mtime_ns, "STAGE2_BEFORE_PACKAGE"
    )

    require_tool("vitis-run")
    shutil.copy2(
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config.cfg",
    )
    print("STAGE2_PACKAGE_START")
    run_command(
        [
            "vitis-run",
            "--mode",
            "hls",
            "--package",
            "--config",
            str(output_dir / "hls_kernel_config.cfg"),
            "--work_dir",
            "vitis_unified_project",
        ],
        hls_work_dir,
        "HLS package",
    )
    print("STAGE2_PACKAGE_COMPLETE")
    verify_report_fingerprint(
        report, expected_sha256, expected_mtime_ns, "STAGE2_AFTER_PACKAGE"
    )

    cosim_config = output_dir / "hls_kernel_config_cosim.cfg"
    shutil.copy2(cosim_config, output_dir / "hls_kernel_config.cfg")
    active_config = output_dir / "hls_kernel_config.cfg"
    active_config.write_text(
        active_config.read_text(encoding="utf-8").replace(
            "{ENABLE_FIFO_SIZING}", "false"
        ),
        encoding="utf-8",
    )
    verify_fifo_sizing_disabled(active_config)
    validate_testbench_data(
        output_dir,
        FIFO_PROFILE_SAMPLES,
        workload="downstream RTL cosim",
    )
    print("STAGE2_COSIM_START")
    run_command(
        [
            "vitis-run",
            "--mode",
            "hls",
            "--cosim",
            "--config",
            str(active_config),
            "--work_dir",
            "vitis_unified_project",
        ],
        hls_work_dir,
        "RTL cosimulation",
    )
    print("STAGE2_COSIM_COMPLETE")
    verify_report_fingerprint(
        report, expected_sha256, expected_mtime_ns, "STAGE2_AFTER_COSIM"
    )

    workspace = output_dir / "vitis_workspace"
    write_build_metadata(
        metadata_path,
        model=model,
        output_dir=output_dir,
        workspace=workspace,
        project_name=project_name,
        top=top,
        csynth_report=report,
    )
    return 0


def pinned_hls4ml_commit() -> str:
    """Read the hls4ml fork commit pinned in envs/environment-base.yml.

    Requires a full 40-hex-character commit SHA, not a branch or tag: a
    manifest that recorded a moving ref instead would be close to
    worthless for reproducibility, and wouldn't have caught the incident
    that motivated pinning a SHA here in the first place - main once
    pointed at 0c883daf, which had no vitis_unified backend at all (see
    651ff87). Fail loudly rather than silently record a ref that can move.
    """
    env_file = Path(__file__).resolve().parent / "envs/environment-base.yml"
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip().strip("-").strip().strip('"')
        if stripped.startswith("git+") and "hls4ml.git@" in stripped:
            ref = stripped.rsplit("@", 1)[1]
            if not re.fullmatch(r"[0-9a-f]{40}", ref):
                raise ValueError(
                    f"Pinned hls4ml ref {ref!r} in {env_file} is not a full "
                    "40-hex-character commit SHA; pin an exact commit, not a "
                    "branch or tag, so hil_manifest.json stays reproducible."
                )
            return ref
    raise ValueError(f"No pinned hls4ml git+ pip requirement found in {env_file}")


def write_hil_manifest(
    export_dir: Path, output_dir: Path, model: str, top: str
) -> Path:
    """Write export/hil_manifest.json, the HIL job's assertable contract.

    dtype is hardcoded to float32: this pipeline always converts with
    input_type="float"/output_type="float" (see synthesize_after_csim()),
    so firmware/<project>_axi_stream.h's dma_data_packet is always
    hls::axis<float, 0, 0, 0> - never the ap_fixed<A,B> the driver's
    docstring shows as an example for other designs.
    """
    x_shape = load_testbench_data(output_dir / "tb_data/tb_input_features.dat").shape
    y_shape = load_testbench_data(output_dir / "tb_data/tb_output_predictions.dat").shape
    manifest = {
        "model_name": model,
        "x_shape": list(x_shape),
        "y_shape": list(y_shape),
        "dtype": "float32",
        "ip_instance_name": f"{top}_1",
        "bindto": f"xilinx.com:hls:{top}:1.0",
        "batch_size_register_offset": "0x10",
        "hls4ml_commit": pinned_hls4ml_commit(),
    }
    manifest_path = export_dir / "hil_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def finalize_hil_export(output_dir: Path, model: str, top: str) -> None:
    """Make export/ self-contained: bitstream, driver, vectors, manifest.

    system.bit/system.hwh (link_system.sh) and axi_stream_driver.py
    (project-write time) are already in export/ by the time this runs;
    this adds the test vectors and RTL golden output HIL needs to call the
    driver without reaching back into tb_data/, plus the manifest that
    turns the driver's naming/shape/interrupt constraints into something
    the HIL job can assert against instead of rediscovering by trial.
    """
    export_dir = output_dir / "export"
    tb_data = output_dir / "tb_data"
    for filename in (
        "tb_input_features.dat",
        "tb_output_predictions.dat",
        "rtl_cosim_results.log",
    ):
        source = tb_data / filename
        if not source.exists():
            raise FileNotFoundError(f"Required HIL test vector not found: {source}")
        shutil.copy2(source, export_dir / filename)
    write_hil_manifest(export_dir, output_dir, model, top)


def implement_after_cosim() -> int:
    """Implement and produce a bitstream for a cosim-verified project.

    Restores the project the same way every other continuation stage
    does (relocate_text_file() + validate_continuation_project()), then
    re-verifies the csynth-report fingerprint package_and_cosim_after_synth()
    stamped into build_metadata.json before running link_system.sh, which
    is a single v++ -l invocation doing synthesis, implementation, place
    and route, and bitstream generation internally - there is no separate
    bitstream step to split out further. Finishes by calling
    finalize_hil_export() so export/ is a complete, self-contained Stage 4
    handoff rather than just the bitstream and driver.
    """
    run_dir = Path.cwd().resolve()
    metadata_path = run_dir / "stage1_artifacts/build_metadata.json"
    metadata = load_build_metadata(metadata_path)
    old_output_dir = Path(str(metadata["output_dir"]))
    model = str(metadata["model"])
    project_name = str(metadata["project_name"])
    top = str(metadata["top"])
    output_dir = (run_dir / f"hls4ml_project_{model}_unified").resolve()

    if not output_dir.exists():
        raise FileNotFoundError(f"Restored Stage 1 output directory not found: {output_dir}")

    generated_files = [
        output_dir / "hls_kernel_config.cfg",
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
        output_dir / f"vitis_workspace/{project_name}/vitis-comp.json",
    ]
    for path in generated_files:
        relocate_text_file(path, old_output_dir, output_dir)

    _, hls_exec_dir, linker_dir = validate_continuation_project(
        output_dir, project_name, top
    )

    # link_system.sh references this .xo via a path relative to linker_dir
    # (see the COSIM_ARTIFACT_KEEP_GLOBS comment in generate_child_pipeline.py
    # for why), baked in by hls4ml at cosim_<model> package time - it is not
    # regenerated here. Check it explicitly so a scoping mistake that drops
    # it fails with a clear cause instead of an opaque v++ "file not found"
    # deep inside link_system.sh's own output.
    kernel_xo = hls_exec_dir / f"{top}.xo"
    if not kernel_xo.exists():
        raise FileNotFoundError(
            f"Packaged kernel object not found: {kernel_xo}. "
            "link_system.sh references this file by a path relative to "
            "vitis_workspace/system_link/, produced by cosim_<model>'s "
            "packaging step and expected to still be present here - check "
            "that cosim_<model>'s artifact still carries "
            "vitis_unified_project/*.xo alongside system_link/."
        )

    report = Path(str(metadata["csynth_report"]))
    try:
        report = output_dir / report.relative_to(old_output_dir)
    except ValueError:
        report = run_dir / "stage1_artifacts/reports" / report.name
    if not report.exists():
        raise FileNotFoundError(f"Preserved C-synthesis report not found: {report}")

    expected_sha256 = str(metadata["csynth_report_sha256"])
    expected_mtime_ns = int(metadata["csynth_report_mtime_ns"])
    verify_report_fingerprint(
        report, expected_sha256, expected_mtime_ns, "STAGE3_BEFORE_IMPLEMENTATION"
    )

    print("STAGE2_IMPLEMENTATION_START")
    run_command(["./link_system.sh"], linker_dir, "implementation and bitstream")
    print("STAGE2_IMPLEMENTATION_COMPLETE")

    finalize_hil_export(output_dir, model, top)
    print("STAGE3_HIL_EXPORT_COMPLETE")
    return 0


def continue_after_synth() -> int:
    """Continue a restored Stage 1 project without conversion or synthesis.

    Thin wrapper over package_and_cosim_after_synth() and
    implement_after_cosim(), kept so the previous single-job local/CI path
    still runs unchanged.
    """
    package_and_cosim_after_synth()
    return implement_after_cosim()


def main() -> int:
    """Convert and optionally build one model with the Vitis Unified backend."""
    args = parse_args()

    if (
        args.continue_after_synth
        or args.csynth_from_csim
        or args.fifo_opt_after_synth
        or args.package_cosim_after_synth
        or args.implement_after_cosim
    ):
        if any(
            (
                args.model,
                args.inputs,
                args.csim_atol,
                args.csim_rtol,
                args.csim,
                args.cosim,
                args.synth,
                args.bitfile,
                args.export,
            )
        ):
            raise SystemExit(
                "Restore-only modes cannot be combined with model conversion or build flags."
            )
        if sum(
            (
                args.continue_after_synth,
                args.csynth_from_csim,
                args.fifo_opt_after_synth,
                args.package_cosim_after_synth,
                args.implement_after_cosim,
            )
        ) > 1:
            raise SystemExit("Select only one restore-only mode.")
        try:
            if args.continue_after_synth:
                return continue_after_synth()
            if args.csynth_from_csim:
                return synthesize_after_csim()
            if args.fifo_opt_after_synth:
                return optimize_fifos_after_synth()
            if args.package_cosim_after_synth:
                return package_and_cosim_after_synth()
            return implement_after_cosim()
        except Exception as exc:
            print(f"\nError: {exc}")
            import traceback

            traceback.print_exc()
            return 1

    if not args.model:
        raise SystemExit("--model is required unless --continue-after-synth is used.")

    model_stem = Path(args.model).stem
    project_name = derive_project_name(model_stem)
    output_dir = Path(f"hls4ml_project_{model_stem}_unified").resolve()
    stage1_artifacts = Path("stage1_artifacts").resolve()
    stage1_mode = args.csim and not args.synth and not (
        args.cosim or args.bitfile or args.export
    )

    print("\n" + "=" * 60)
    print("HLS4ML Build Script (vitis_unified)")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Output directory: {output_dir}")
    print(f"C Simulation: {args.csim}")
    print(f"RTL Co-Simulation: {args.cosim}")
    print(f"HLS Synthesis: {args.synth}")
    print(f"Bitfile: {args.bitfile}")
    print(f"Export IP: {args.export}")
    print(f"AXI mode: {args.axi_mode}")
    print(f"XPFM path: {args.xpfm_path}")
    print("=" * 60 + "\n")

    try:
        if stage1_mode:
            atol, rtol = stage1_tolerances(args)

        print("[1/4] Loading model...")
        loaded_model = load_qmodel(args.model)
        print("Model loaded\n")

        input_path = Path(args.inputs).resolve() if args.inputs else None
        reference_path = Path("keras_reference_predictions.npy").resolve()
        fifo_input_path = Path("fifo_profile_inputs.npy").resolve()
        fifo_reference_path = Path("fifo_profile_predictions.npy").resolve()
        if stage1_mode:
            if input_path is None:
                raise ValueError("--inputs is required for the explicit Stage 1 --csim flow.")
            if not input_path.exists():
                raise FileNotFoundError(f"C-simulation input file not found: {input_path}")
            (
                validation_inputs,
                validation_predictions,
                fifo_profile_inputs,
                fifo_profile_predictions,
            ) = prepare_stage1_datasets(
                loaded_model,
                input_path,
                reference_path,
                fifo_input_path,
                fifo_reference_path,
            )
            np.save("validation_inputs.npy", validation_inputs)

        print("[2/4] Generating HLS4ML config...")
        config = config_from_keras_model(loaded_model, granularity="name")
        configure_common(config, loaded_model)

        print("Config generated\n")

        print("[3/4] Converting to HLS4ML project files...")
        hls_model = hls4ml.converters.convert_from_keras_model(
            loaded_model,
            hls_config=config,
            output_dir=str(output_dir),
            project_name=project_name,
            backend="VitisUnified",
            board="zcu102",
            part="xczu9eg-ffvb1156-2-e",
            clock_period="5ns",
            io_type="io_stream",
            input_type="float",
            output_type="float",
            xpfmPath=args.xpfm_path,
            axi_mode=args.axi_mode,
            input_data_tb=str(fifo_input_path) if stage1_mode else None,
            output_data_tb=str(fifo_reference_path) if stage1_mode else None,
        )
        if stage1_mode:
            use_validation_testbench_data(hls_model, input_path, reference_path)
        hls_model.compile()
        if stage1_mode:
            validate_testbench_data(
                output_dir,
                validation_inputs.shape[0],
                expected_inputs=validation_inputs,
                expected_predictions=validation_predictions,
                workload="Stage 1 csim",
            )
        print("Project files generated\n")

        writer = hls_model.config.backend.writer
        hls_work_dir = Path(writer.get_vitis_hls_dir(hls_model)).resolve()
        workspace = Path(writer.get_vitis_unified_working_directory(hls_model)).resolve()
        config_path = output_dir / "hls_kernel_config.cfg"
        top = generated_top(output_dir / "hls_kernel_config_csim.cfg")

        if stage1_mode:
            require_tool("vitis-run")
            hls_model.config.backend.prepare_sim_config_file(hls_model, True, False)
            print("STAGE1_CSIM_START")
            run_command(
                [
                    "vitis-run",
                    "--mode",
                    "hls",
                    "--csim",
                    "--config",
                    str(config_path),
                    "--work_dir",
                    "vitis_unified_project",
                ],
                hls_work_dir,
                "C simulation",
            )
            print("STAGE1_CSIM_COMPLETE")
            compare_files(
                model_stem,
                reference_path,
                output_dir / "tb_data/csim_results.log",
                stage1_artifacts / "csim_comparison.json",
                atol=atol,
                rtol=rtol,
            )
            print("STAGE1_COMPARISON_COMPLETE")
            print("C-simulation comparison passed\n")

            stage1_artifacts.mkdir(parents=True, exist_ok=True)
            use_validation_testbench_data(
                hls_model, fifo_input_path, fifo_reference_path
            )
            save_model_graph(hls_model, Path(MODEL_GRAPH_FILE))
            write_csim_metadata(
                stage1_artifacts / "csim_metadata.json",
                model=model_stem,
                output_dir=output_dir,
                workspace=workspace,
                project_name=project_name,
                top=top,
                comparison=stage1_artifacts / "csim_comparison.json",
            )
        elif args.csim or args.cosim or args.synth or args.bitfile or args.export:
            print("[4/4] Running legacy HLS build...")
            hls_model.build(
                csim=args.csim,
                cosim=args.cosim,
                synth=args.synth,
                bitfile=args.bitfile,
            )
            print("HLS build complete\n")

        print("=" * 60)
        print("HLS4ML flow completed successfully")
        print(f"Output files in: {output_dir}")
        print("=" * 60 + "\n")

    except Exception as exc:
        print(f"\nError: {exc}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
