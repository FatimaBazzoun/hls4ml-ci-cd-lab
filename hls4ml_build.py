"""Run Stage 1 model conversion, C simulation, and correctness checks."""

import argparse
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import hls4ml
import numpy as np
from hls4ml.utils.config import config_from_keras_model
from qkeras.utils import load_qmodel

from ci.build_metadata import write_csim_metadata
from ci.csim_compare import compare_files, parse_tolerance
from ci.model_graph import MODEL_GRAPH_FILE, save_model_graph
from ci.project_naming import derive_project_name
from ci.runtime_config import clock_period_text, reuse_factor, target_board
from ci.testbench_data import (
    load_testbench_data,
    prepare_stage1_datasets,
    use_validation_testbench_data,
    validate_testbench_data,
)
from ci.vitis_tools import require_tool, run_command


def configure_common(config: dict, model) -> None:
    """Apply hls4ml settings shared by all benchmark models.

    Args:
        config: hls4ml configuration generated from the loaded Keras model.
        model: Loaded Keras/QKeras model. The model name determines whether
            8-bit or 16-bit precision defaults are used.
    """
    config["Model"]["ReuseFactor"] = reuse_factor()
    config["Model"]["Strategy"] = "Latency"

    # Select output and accumulator precision based on the model bit width.
    result_precision = (
        "fixed<8,4,RND,SAT>"
        if model.name.endswith("_8_bit")
        else "fixed<16,6,RND,SAT>"
    )
    accum_precision = (
        "fixed<8,4>"
        if model.name.endswith("_8_bit")
        else "fixed<20,8>"
    )

    output_layer_name = model.layers[-1].name

    # These layers should keep the accumulator precision inferred by hls4ml
    # instead of receiving the common accumulator precision defined above.
    inferred_accum_layers = {
        "output_dense",
        "output_dense_linear",
        "softmax",
    }

    # Preserve inferred accumulator precision for quantized convolution,
    # max-pooling, and any corresponding generated linear layers.
    for layer in model.layers:
        if layer.__class__.__name__ in {"QConv2DBatchnorm", "MaxPooling2D"}:
            inferred_accum_layers.add(layer.name)
            inferred_accum_layers.add(f"{layer.name}_linear")

    # Keep only layer names that actually exist in the generated hls4ml config.
    inferred_accum_layers.intersection_update(config["LayerName"])

    # Allow the softmax lookup-table size to be overridden from GitLab CI/CD.
    # If SOFTMAX_TABLE_SIZE is not defined, use 16384 as the default.
    softmax_table_size = int(os.getenv("SOFTMAX_TABLE_SIZE", "16384"))

    if "softmax" in config["LayerName"]:
        config["LayerName"]["softmax"]["TableSize"] = softmax_table_size

    # Explicitly set the precision of the final model output.
    if (
        output_layer_name in config["LayerName"]
        and "Precision" in config["LayerName"][output_layer_name]
    ):
        config["LayerName"][output_layer_name]["Precision"]["result"] = result_precision

    # Apply the common accumulator precision to all remaining layers.
    # Layers listed in inferred_accum_layers retain hls4ml's inferred value.
    for layer_name, layer_config in config["LayerName"].items():
        if "Precision" in layer_config:
            if layer_name in inferred_accum_layers:
                continue
            layer_config["Precision"]["accum"] = accum_precision

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the initial CSIM stage."""
    parser = argparse.ArgumentParser(description="HLS4ML Stage 1 CSIM (Vitis Unified)")

    # Required for the initial model conversion / C-simulation stage.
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

    # Initial validation stage.
    parser.add_argument(
        "--csim",
        action="store_true",
        help="Run C simulation and compare against the reference model",
    )

    # Hardware/platform configuration.
    parser.add_argument(
        "--xpfm-path",
        default="/opt/Xilinx/Vitis/2023.2/base_platforms/"
        "xilinx_zcu102_base_202320_1/"
        "xilinx_zcu102_base_202320_1.xpfm",
        help="Platform path",
    )
    parser.add_argument(
        "--axi-mode",
        choices=["axi_stream", "axi_master"],
        default="axi_stream",
        help="AXI interface mode",
    )

    return parser.parse_args()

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


def main() -> int:
    """Convert one model, run CSIM, and preserve the Stage 1 handoff."""
    args = parse_args()

    if not args.model:
        raise SystemExit("--model is required for the initial build stage.")

    if not args.csim:
        raise SystemExit("--csim is required for the initial build stage.")

    model_stem = Path(args.model).stem
    project_name = derive_project_name(model_stem)
    output_dir = Path(f"hls4ml_project_{model_stem}_unified").resolve()
    stage1_artifacts = Path("stage1_artifacts").resolve()

    print("\n" + "=" * 60)
    print("HLS4ML Build Script (vitis_unified)")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Output directory: {output_dir}")
    print(f"C Simulation: {args.csim}")
    print(f"AXI mode: {args.axi_mode}")
    print(f"XPFM path: {args.xpfm_path}")
    print("=" * 60 + "\n")

    try:
        atol, rtol = stage1_tolerances(args)

        print("[1/4] Loading model...")
        loaded_model = load_qmodel(args.model)
        print("Model loaded\n")

        input_path = Path(args.inputs).resolve() if args.inputs else None
        reference_path = Path("keras_reference_predictions.npy").resolve()
        fifo_input_path = Path("fifo_profile_inputs.npy").resolve()
        fifo_reference_path = Path("fifo_profile_predictions.npy").resolve()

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
        board = target_board()
        hls_model = hls4ml.converters.convert_from_keras_model(
            loaded_model,
            hls_config=config,
            output_dir=str(output_dir),
            project_name=project_name,
            backend="VitisUnified",
            board=board,
            part="xczu9eg-ffvb1156-2-e",
            clock_period=clock_period_text(),
            io_type="io_stream",
            input_type="float",
            output_type="float",
            xpfmPath=args.xpfm_path,
            axi_mode=args.axi_mode,
            input_data_tb=str(fifo_input_path),
            output_data_tb=str(fifo_reference_path),
        )

        use_validation_testbench_data(hls_model, input_path, reference_path)
        hls_model.compile()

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
            comparison=stage1_artifacts / "csim_comparison.json",
        )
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
