from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ci import report_parsers


CSYNTH_FIXTURE = Path(__file__).parent / "fixtures/vitis_2023_2_top_csynth.xml"


class ReportParserTests(unittest.TestCase):
    def test_csynth_estimate_schema_and_values_are_preserved(self) -> None:
        root = report_parsers.load_synthesis_report(CSYNTH_FIXTURE)
        metrics = {
            name: report_parsers.parse_integer(root, path)
            for name, path in report_parsers.CSYNTH_METRIC_PATHS.items()
        }
        self.assertEqual(
            metrics,
            {
                "lut": 11029,
                "ff": 5269,
                "bram": 3,
                "dsp": 19,
                "latency_cycles_min": 12,
                "latency_cycles_max": 18,
                "initiation_interval_min": 2,
                "initiation_interval_max": 4,
            },
        )
        self.assertFalse(any(key.startswith("impl_") for key in metrics))

    def test_missing_or_non_numeric_csynth_fields_are_null(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "top_csynth.xml"
            text = CSYNTH_FIXTURE.read_text(encoding="utf-8")
            path.write_text(
                text.replace("<DSP>19</DSP>", "")
                .replace("<Interval-max>4</Interval-max>", "<Interval-max>N/A</Interval-max>"),
                encoding="utf-8",
            )
            root = report_parsers.load_synthesis_report(path)
            self.assertIsNone(
                report_parsers.parse_integer(
                    root, report_parsers.CSYNTH_METRIC_PATHS["dsp"]
                )
            )
            self.assertIsNone(
                report_parsers.parse_integer(
                    root,
                    report_parsers.CSYNTH_METRIC_PATHS["initiation_interval_max"],
                )
            )

    def test_missing_or_malformed_csynth_report_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                report_parsers.load_synthesis_report(root / "missing.xml")
            malformed = root / "malformed.xml"
            malformed.write_text("<profile>", encoding="utf-8")
            with self.assertRaises(ValueError):
                report_parsers.load_synthesis_report(malformed)

    def test_implementation_resource_actual_schema_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "util.rpt"
            report.write_text(
                "| (top) | design | 101 | x | x | x | 202 | 3 | 4 | 5 | 6 |\n",
                encoding="utf-8",
            )
            metrics = report_parsers.parse_utilization(report)
        self.assertEqual(
            metrics,
            {
                "impl_lut": "101",
                "impl_ff": "202",
                "impl_bram36": "3",
                "impl_bram18": "4",
                "impl_uram": "5",
                "impl_dsp": "6",
            },
        )
        self.assertFalse(any(key in report_parsers.CSYNTH_METRIC_PATHS for key in metrics))

    def test_implementation_timing_actual_schema_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "timing.rpt"
            report.write_text(
                "Clock Summary\n"
                "Clock\n"
                "clk 5.000 200.000\n"
                "Design Timing Summary\n"
                "WNS(ns) TNS(ns) TNS Failing Endpoints Total Endpoints "
                "WHS(ns) THS(ns) THS Failing Endpoints Total Endpoints "
                "WPWS(ns) TPWS(ns) TPWS Failing Endpoints Total Endpoints\n"
                "-0.125 0 0 1 2 3 4 5 6 7 8 9\n",
                encoding="utf-8",
            )
            metrics = report_parsers.parse_timing_summary(report)
        self.assertEqual(
            metrics,
            {
                "wns_ns": "-0.125",
                "clk_period_ns": "5.000",
                "clk_freq_mhz": "200.000",
            },
        )
        self.assertFalse(report_parsers.is_timing_met(metrics["wns_ns"]))

    def test_malformed_implementation_reports_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            util = root / "util.rpt"
            timing = root / "timing.rpt"
            power = root / "power.rpt"
            elapsed = root / "runme.log"
            for path in (util, timing, power, elapsed):
                path.write_text("not a report\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                report_parsers.parse_utilization(util)
            with self.assertRaises(ValueError):
                report_parsers.parse_timing_summary(timing)
            with self.assertRaises(ValueError):
                report_parsers.parse_power_summary(power)
            with self.assertRaises(ValueError):
                report_parsers.parse_impl_elapsed(elapsed)

    def test_numeric_conversion_behavior_is_preserved(self) -> None:
        self.assertEqual(report_parsers.extract_number("  -12.50 ns"), "-12.50")
        self.assertEqual(report_parsers.extract_number("none"), "N/A")
        self.assertTrue(report_parsers.is_timing_met("0.0"))
        self.assertIsNone(report_parsers.is_timing_met("N/A"))

    def test_hls_latency_estimate_and_rtl_cosim_schemas_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hls_report = root / "hls_compile.rpt"
            hls_report.write_text(
                "| module | target | timing | 12 | 5000 | unused | II 4 |\n",
                encoding="utf-8",
            )
            cosim_report = root / "cosim.rpt"
            cosim_report.write_text(
                "| Verilog | 10 | 11 | 12 | 2 | 3 | 4 | 100 |\n",
                encoding="utf-8",
            )
            self.assertEqual(
                report_parsers.parse_hls_compile_report(hls_report),
                {
                    "hls_ii_min": "4",
                    "hls_ii_max": "4",
                    "hls_latency_min_us": "5.000 us",
                    "hls_latency_avg_us": "5.000 us",
                    "hls_latency_max_us": "5.000 us",
                    "hls_latency_cycles": "12",
                },
            )
            self.assertEqual(
                report_parsers.parse_rtl_cosim(cosim_report),
                {
                    "rtl_latency_min_cycles": "10",
                    "rtl_latency_avg_cycles": "11",
                    "rtl_latency_max_cycles": "12",
                    "rtl_interval_min_cycles": "2",
                    "rtl_interval_avg_cycles": "3",
                    "rtl_interval_max_cycles": "4",
                    "rtl_total_exec_cycles": "100",
                },
            )

    def test_power_and_elapsed_actual_schemas_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            power = root / "power.rpt"
            power.write_text(
                "Total On-Chip Power (W) | 4.5\n"
                "Dynamic (W) | 3.0\n"
                "Device Static (W) | 1.5\n",
                encoding="utf-8",
            )
            elapsed = root / "runme.log"
            elapsed.write_text(
                "elapsed = 00:01:02\nelapsed = 01:00:00\n", encoding="utf-8"
            )
            self.assertEqual(
                report_parsers.parse_power_summary(power),
                {
                    "power_total_w": "4.5",
                    "power_dynamic_w": "3.0",
                    "power_static_w": "1.5",
                },
            )
            self.assertEqual(
                report_parsers.parse_impl_elapsed(elapsed),
                {"impl_elapsed_sec": "3662"},
            )


if __name__ == "__main__":
    unittest.main()
