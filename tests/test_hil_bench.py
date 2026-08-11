from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ci import hil_bench


class SequenceClock:
    def __init__(self, values: list[float]) -> None:
        self.values = iter(values)

    def __call__(self) -> float:
        return next(self.values)


class HilBenchTests(unittest.TestCase):
    def test_mae_mse_and_metadata_use_float64(self) -> None:
        expected = np.array([[1, 2], [3, 4]], dtype=np.int8)
        actual = np.array([[2, 0], [3, 8]], dtype=np.int8)
        result = hil_bench.validate_correctness(actual, expected)
        self.assertEqual(result["sample_count"], 2)
        self.assertAlmostEqual(result["mae"], 1.75)
        self.assertAlmostEqual(result["mse"], 5.25)
        self.assertAlmostEqual(result["max_abs_error"], 4.0)
        self.assertEqual(result["expected_shape"], [2, 2])
        self.assertEqual(result["actual_shape"], [2, 2])
        self.assertEqual(result["comparison_dtype"], "float64")

    def test_exact_shape_validation_rejects_broadcastable_shape(self) -> None:
        with self.assertRaisesRegex(hil_bench.OutputValidationError, "refusing to broadcast"):
            hil_bench.validate_correctness(np.ones((1, 2)), np.ones((3, 2)))

    def test_nan_and_inf_are_rejected(self) -> None:
        expected = np.zeros((1, 2))
        for invalid in (np.array([[np.nan, 0.0]]), np.array([[np.inf, 0.0]])):
            with self.subTest(value=invalid[0, 0]):
                with self.assertRaisesRegex(hil_bench.OutputValidationError, "NaN/Inf"):
                    hil_bench.validate_correctness(invalid, expected)

    def test_latency_statistics_and_warmup_counts(self) -> None:
        calls: list[bool] = []
        timings = iter([0.000010, 0.000020, 0.000030, 0.000040])

        def predict(_x, profile=False):
            calls.append(profile)
            if profile:
                return np.zeros((1, 1)), next(timings), 0.0
            return np.zeros((1, 1))

        result = hil_bench.run_latency_benchmark(
            predict,
            np.zeros((1, 1)),
            warmup_iterations=2,
            measured_iterations=4,
        )
        self.assertEqual(calls, [False, False, True, True, True, True])
        self.assertEqual(result["unit"], "us")
        self.assertEqual(result["batch_size"], 1)
        self.assertAlmostEqual(result["mean"], 25.0)
        self.assertAlmostEqual(result["median"], 25.0)
        self.assertAlmostEqual(result["p95"], 38.5)
        self.assertAlmostEqual(result["min"], 10.0)
        self.assertAlmostEqual(result["max"], 40.0)
        self.assertAlmostEqual(result["stddev"], np.std([10.0, 20.0, 30.0, 40.0]))

        valid = SimpleNamespace(
            latency_iterations=1,
            warmup_iterations=0,
            throughput_duration_s=0.1,
            power_interval_s=0.1,
            idle_window_s=0.1,
        )
        hil_bench.validate_benchmark_config(valid)
        invalid_values = (
            ("latency_iterations", 0, "--latency-iterations must be > 0"),
            ("warmup_iterations", -1, "--warmup-iterations must be >= 0"),
            ("throughput_duration_s", 0.0, "--throughput-duration-s must be > 0"),
            ("power_interval_s", 0.0, "--power-interval-s must be > 0"),
            ("idle_window_s", 0.0, "--idle-window-s must be > 0"),
        )
        for field, value, message in invalid_values:
            with self.subTest(field=field):
                invalid = SimpleNamespace(**vars(valid))
                setattr(invalid, field, value)
                with self.assertRaisesRegex(ValueError, message):
                    hil_bench.validate_benchmark_config(invalid)

    def test_sustained_throughput_uses_observed_duration(self) -> None:
        calls = 0

        def predict(_x, profile=False):
            nonlocal calls
            calls += 1
            self.assertFalse(profile)
            return np.zeros((1, 1))

        clock = SequenceClock([0.0, 0.0, 0.4, 0.8, 1.2, 1.2])
        result = hil_bench.run_throughput_benchmark(
            predict, np.zeros((1, 1)), duration_s=1.0, clock=clock
        )
        self.assertEqual(calls, 3)
        self.assertEqual(result["iterations"], 3)
        self.assertEqual(result["samples_processed"], 3)
        self.assertAlmostEqual(result["observed_duration_s"], 1.2)
        self.assertAlmostEqual(result["samples_per_second"], 2.5)

    def test_sustained_throughput_writes_cern_per_inference_markers(self) -> None:
        markers = []
        clock = SequenceClock([0.0, 0.0, 0.6, 1.2, 1.2])
        result = hil_bench.run_throughput_benchmark(
            lambda _x, profile=False: np.zeros((1, 1)),
            np.zeros((1, 1)),
            duration_s=1.0,
            clock=clock,
            marker=lambda iteration, phase: markers.append((iteration, phase)),
        )
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(
            markers, [(0, "start"), (0, "end"), (1, "start"), (1, "end")]
        )

    def test_pixel_metrics_distinguish_pixels_from_input_elements(self) -> None:
        self.assertEqual(hil_bench.pixel_geometry_from_model_input_shape([None, 28, 28, 3]), 784)
        self.assertIsNone(hil_bench.pixel_geometry_from_model_input_shape([None, 784]))
        metrics = hil_bench.compute_pixel_metrics(100.0, 2352, 784)
        self.assertEqual(metrics["pixels_per_second"], 78400.0)
        self.assertEqual(metrics["input_elements_per_second"], 235200.0)

    def test_dense_pixel_count_comes_from_explicit_manifest_semantics(self) -> None:
        manifest = {
            "pixels_per_image": 13,
            "pixel_semantics": "input_elements_per_inference",
        }
        pixels_per_image = hil_bench.pixels_per_image_from_manifest(manifest)
        metrics = hil_bench.compute_pixel_metrics(100.0, 13, pixels_per_image)
        efficiency = hil_bench.compute_energy_efficiency(
            metrics["pixels_per_second"],
            {"status": "measured", "coverage": "total", "active_mean_w": 4.0},
        )
        self.assertEqual(pixels_per_image, 13)
        self.assertEqual(metrics["pixels_per_second"], 1300.0)
        self.assertEqual(efficiency["pixels_per_second_per_watt"], 325.0)

    def test_missing_or_invalid_explicit_pixel_metadata_is_rejected(self) -> None:
        for manifest in (
            {},
            {"pixel_semantics": "input_elements_per_inference"},
            {
                "pixel_semantics": "input_elements_per_inference",
                "pixels_per_image": 0,
            },
            {"pixel_semantics": "spatial_only", "pixels_per_image": 13},
        ):
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                hil_bench.pixels_per_image_from_manifest(manifest)

    def test_zero_or_invalid_power_does_not_produce_efficiency(self) -> None:
        for active_power in (0.0, -1.0, None):
            with self.subTest(active_power=active_power):
                efficiency = hil_bench.compute_energy_efficiency(
                    1300.0,
                    {
                        "status": "measured",
                        "coverage": "total",
                        "active_mean_w": active_power,
                    },
                )
                self.assertIsNone(efficiency["pixels_per_second_per_watt"])

    def test_energy_efficiency_requires_total_coverage_for_primary_value(self) -> None:
        subset = hil_bench.compute_energy_efficiency(
            1000.0,
            {"status": "measured", "coverage": "subset", "active_mean_w": 10.0, "dynamic_mean_w": 2.0},
        )
        self.assertIsNone(subset["pixels_per_second_per_watt"])
        self.assertEqual(subset["pixels_per_second_per_watt_subset_rails"], 100.0)
        self.assertEqual(subset["pixels_per_second_per_dynamic_watt"], 500.0)

        total = hil_bench.compute_energy_efficiency(
            1000.0,
            {"status": "measured", "coverage": "total", "active_mean_w": 10.0, "dynamic_mean_w": 0.0},
        )
        self.assertEqual(total["pixels_per_second_per_watt"], 100.0)
        self.assertIsNone(total["pixels_per_second_per_dynamic_watt"])

    def test_generic_hwmon_is_explicitly_diagnostic_and_not_primary(self) -> None:
        combined = hil_bench.attach_power_provenance(
            {"status": "measured", "active_mean_w": 2.5},
            {
                "provider": "generic_linux_hwmon_fallback",
                "status": "ok",
                "coverage": "total",
                "sensor_paths": ["/sys/class/hwmon/hwmon0/power1_input"],
            },
        )
        self.assertEqual(combined["status"], "measured_diagnostic_fallback")
        self.assertEqual(combined["coverage"], "total")
        self.assertFalse(combined["accepted_for_efficiency"])
        self.assertEqual(combined["provenance"]["status"], "ok")
        self.assertEqual(
            combined["provenance"]["provider"], "generic_linux_hwmon_fallback"
        )
        efficiency = hil_bench.compute_energy_efficiency(1000.0, combined)
        self.assertIsNone(efficiency["pixels_per_second_per_watt"])
        self.assertEqual(efficiency["status"], "unavailable")

    def test_cern_historical_aggregate_is_explicit_accepted_denominator(self) -> None:
        efficiency = hil_bench.compute_energy_efficiency(
            1000.0,
            {
                "status": "measured",
                "coverage": "cern_zcu102_historical_ps_pl_mgt_aggregate",
                "accepted_for_efficiency": True,
                "active_mean_w": 4.0,
                "dynamic_mean_w": 1.0,
            },
        )
        self.assertEqual(efficiency["pixels_per_second_per_watt"], 250.0)
        self.assertEqual(efficiency["pixels_per_second_per_dynamic_watt"], 1000.0)

    def test_atomic_result_write_replaces_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "hil_results_demo.json"
            hil_bench._write_result(output, {"model": "demo", "hil_status": "pass"})
            self.assertTrue(output.exists())
            self.assertFalse(output.with_suffix(".json.tmp").exists())
            self.assertIn('"hil_status": "pass"', output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
