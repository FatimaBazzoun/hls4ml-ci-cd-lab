import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import argparse
from pynq import Clocks
from overlay_driver import NeuralNetworkOverlay

_SCRIPT_DIR = Path(__file__).resolve().parent


def _write_markers(marker_file, iteration: int, phase: str, t_mono_ns: int) -> None:
    marker_file.write(f"{iteration},{phase},{t_mono_ns}\n")


class PowerMonitorSession:
    """Run power_monitor_og only for the throughput benchmark (not latency)."""

    def __init__(self, power_log: str | Path, n_samples: int, sampling_rate: int = 0):
        self.power_log = Path(power_log)
        self.n_samples = n_samples
        self.sampling_rate = sampling_rate
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        binary = _SCRIPT_DIR / "power_monitor_og"
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise FileNotFoundError(
                f"power_monitor_og not found or not executable at {binary}"
            )
        self.power_log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(binary),
            "-n",
            str(self.n_samples),
            "-o",
            str(self.power_log),
            "-t",
            str(self.sampling_rate),
        ]
        print(f"Starting power monitor ({self.n_samples} samples) -> {self.power_log}")
        self._proc = subprocess.Popen(cmd)

    def stop(self) -> None:
        if self._proc is None:
            return
        print("Stopping power monitor (throughput benchmark finished)...")
        self._proc.send_signal(signal.SIGTERM)
        exit_code = self._proc.wait()
        self._proc = None
        if exit_code not in (0, -signal.SIGTERM, 143):
            print(f"[WARN] power_monitor_og exited with status {exit_code}")


def get_max_input_output_shapes(image_dimension, input_number_of_channels, output_number_of_channels):
    """
    Calculates the maximum input and output shapes for a neural network model based on the image dimension and the number of channels.

    Args:
        image_dimension (int): The dimension (width/height) of the square input image.
        input_number_of_channels (int): The number of input channels (e.g., RGB has 3 channels).
        output_number_of_channels (int): The number of output channels for the model.

    Returns:
        tuple[tuple[int, ...], tuple[int, ...]]: A tuple containing the input shape and output shape, each represented as a tuple of integers.
    """
    DMA_WORD_SIZE_IN_BYTES = 4
    max_dma_size = 2**26  # this is given by AMD/Xilinx
    max_channel = max(input_number_of_channels, output_number_of_channels)
    
    # calculate batch size based on the DMA max data transmission size
    batch_size = int(max_dma_size / (image_dimension * image_dimension * max_channel) // DMA_WORD_SIZE_IN_BYTES)
    
    output_shape = (batch_size, image_dimension, image_dimension, output_number_of_channels)
    input_shape = (batch_size, image_dimension, image_dimension, input_number_of_channels)

    return input_shape, output_shape


def check_clock_frequency_is_valid(nn_ip, X_test, frequency, output_shape):
    """
    Checks if the specified PL clock frequency produces valid results by comparing inference outputs before and after setting the frequency. The default frequency is the one set in the Vivado block design, on the PS block.

    Args:
        nn_ip: The Neural Network Overlay instance, used to perform inference.
        X_test (np.ndarray): The test input data for inference.
        frequency (int): The clock frequency in MHz to be validated.
        output_shape (tuple[int, ...]): The shape of the output from the neural network.

    Returns:
        bool: True if the inference results match before and after setting the clock frequency, False otherwise.
    """
    print("Inital clock:")
    print(Clocks.fclk0_mhz)
    Clocks.fclk0_mhz = 100
    print("Set to 100MHz:")
    print(Clocks.fclk0_mhz)
    y_hls = nn_ip.predict(X=X_test, y_shape=output_shape)
    
    # set the clock frequency
    print(f"Set to {frequency}MHz:")
    Clocks.fclk0_mhz = frequency
    y_hls2 = nn_ip.predict(X=X_test, y_shape=output_shape)
    
    # results must match, otherwise the clock latency is smaller than the critical path
    return (y_hls == y_hls2).all()


def _run_throughput_benchmark(nn_ip, X_test, output_shape, iterations, marker_file):
    if marker_file:
        _write_markers(marker_file, -1, "benchmark_begin", time.perf_counter_ns())

    total_rate = 0.0
    for i in range(iterations):
        if marker_file:
            _write_markers(marker_file, i, "start", time.perf_counter_ns())
        _, _, rate = nn_ip.predict(X=X_test, y_shape=output_shape, profile=True, verbose=False)
        if marker_file:
            _write_markers(marker_file, i, "end", time.perf_counter_ns())
        total_rate += rate

    if marker_file:
        _write_markers(marker_file, -1, "benchmark_end", time.perf_counter_ns())

    return total_rate / iterations


def _run_latency_benchmark(nn_ip, image_dimension, input_number_of_channels, output_number_of_channels, iterations):
    input_shape = (1, image_dimension, image_dimension, input_number_of_channels)
    output_shape = (1, image_dimension, image_dimension, output_number_of_channels)
    X_one = np.random.rand(*input_shape)

    total_seconds = 0.0
    for _ in range(iterations):
        _, dts, _ = nn_ip.predict(X=X_one, y_shape=output_shape, profile=True, verbose=False)
        total_seconds += dts

    return (total_seconds / iterations) * 1000.0


def main(
    model_path,
    frequency,
    iterations,
    image_dimension,
    input_number_of_channels,
    output_number_of_channels,
    measure_latency,
    markers_out=None,
    results_out=None,
    power_log=None,
    power_samples=10000,
    power_sampling_rate=0,
):
    """
    Main function to measure inference performance with a specified clock frequency and image dimensions.

    Args:
        model_path (str): The path to the model's .bit file. The corresponding .hwh file should have the same name.
        frequency (int): The clock frequency (in MHz) for the PL.
        iterations (int): The number of inference iterations to run for performance profiling.
        image_dimension (int): The dimension (width and height) of the input images.
        input_number_of_channels (int): The number of channels in the input image (e.g., RGB).
        output_number_of_channels (int): The number of channels in the output.
        measure_latency (bool): If True, run a single-frame latency benchmark after throughput.
        markers_out (str | None): CSV path for per-inference start/end timestamps.
        results_out (str | None): JSON path for throughput/latency results.
        power_log (str | None): Power log path; sampling runs only during throughput.
        power_samples (int): Max power samples collected during throughput.
        power_sampling_rate (int): Sleep (seconds) between power samples.
    Returns:
        None
    """
    input_shape, output_shape = get_max_input_output_shapes(
        image_dimension, input_number_of_channels, output_number_of_channels
    )
    batch_size = int(input_shape[0])

    marker_file = None
    if markers_out:
        marker_file = open(markers_out, "w", encoding="utf-8")
        marker_file.write("iteration,phase,t_mono_ns\n")

    nn_ip = NeuralNetworkOverlay(model_path)

    if marker_file:
        _write_markers(marker_file, -1, "overlay_loaded", time.perf_counter_ns())

    # create random input data
    X_test = np.random.rand(*input_shape)

    # validate clock frequency (no markers — not part of the benchmark)
    if not check_clock_frequency_is_valid(nn_ip, X_test, frequency, output_shape):
        print("[ERROR] Wrong PL clock frequency. The results don't match. Try a smaller value.")
        # return

    power_session = None
    if power_log:
        power_session = PowerMonitorSession(
            power_log, power_samples, power_sampling_rate
        )
        power_session.start()

    try:
        throughput_fps = _run_throughput_benchmark(
            nn_ip, X_test, output_shape, iterations, marker_file
        )
    finally:
        if power_session:
            power_session.stop()

    print("Average throughput (frames/s): ", throughput_fps)

    latency_ms = None
    if measure_latency:
        print("Running latency benchmark (no power profiling)...")
        latency_ms = _run_latency_benchmark(
            nn_ip,
            image_dimension,
            input_number_of_channels,
            output_number_of_channels,
            iterations,
        )
        print("Average latency (ms): ", latency_ms)

    if marker_file:
        marker_file.close()
        print(f"Wrote inference markers to {markers_out}")

    results = {
        "model_path": model_path,
        "frequency_mhz": frequency,
        "image_dimension": image_dimension,
        "iterations": iterations,
        "batch_size": batch_size,
        "throughput_fps": throughput_fps,
        "latency_ms": latency_ms,
    }
    if results_out:
        Path(results_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote benchmark results to {results_out}")


if __name__ == "__main__":

    DEFAULT_FREQUENCY_IN_MHZ = 100
    DEFAULT_NUMBER_OF_ITERATIONS = 20
    
    parser = argparse.ArgumentParser(description="Take inference measurement...")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the .bit file, must be accompanied with a .hwh file with the same name")
    parser.add_argument("--frequency", type=int, default=DEFAULT_FREQUENCY_IN_MHZ, help=f"PL Clock frequency in MHz (default: {DEFAULT_FREQUENCY_IN_MHZ})")
    parser.add_argument("--iterations", type=int, default=DEFAULT_NUMBER_OF_ITERATIONS, help=f"Number of inference iterations (default: {DEFAULT_NUMBER_OF_ITERATIONS})")
    parser.add_argument("--image_dimension", type=int, required=True, help="Dimension of the input images. Single number (image is a square)")
    parser.add_argument("--input_number_of_channels", type=int, required=True, help="Number of input channels")
    parser.add_argument("--output_number_of_channels", type=int, required=True, help="Number of output channels")
    parser.add_argument(
        "--latency",
        action="store_true",
        help="Also measure single-frame latency (ms) after throughput benchmark",
    )
    parser.add_argument(
        "--no-latency",
        action="store_true",
        help="Skip latency measurement (throughput and power markers only)",
    )
    parser.add_argument(
        "--markers-out",
        type=str,
        default=None,
        help="CSV path for per-inference start/end timestamps (perf_counter_ns)",
    )
    parser.add_argument(
        "--results-out",
        type=str,
        default=None,
        help="JSON path for throughput_fps and latency_ms",
    )
    parser.add_argument(
        "--power-log",
        type=str,
        default=None,
        help="Power log path; sampling runs only during throughput benchmark",
    )
    parser.add_argument(
        "--power-samples",
        type=int,
        default=10000,
        help="Max power samples during throughput (power_monitor_og -n)",
    )
    parser.add_argument(
        "--power-sampling-rate",
        type=int,
        default=0,
        help="Sleep between power samples in seconds (power_monitor_og -t)",
    )

    args = parser.parse_args()
    measure_latency = args.latency or not args.no_latency

    main(
        args.model_path,
        args.frequency,
        args.iterations,
        args.image_dimension,
        args.input_number_of_channels,
        args.output_number_of_channels,
        measure_latency,
        args.markers_out,
        args.results_out,
        args.power_log,
        args.power_samples,
        args.power_sampling_rate,
    )
