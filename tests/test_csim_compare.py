from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import hls4ml_build
from ci.csim_compare import compare_files, compare_outputs, parse_tolerance


class CsimComparisonTests(unittest.TestCase):
    def test_common_precision_preserves_final_dense_and_softmax_accumulators(self) -> None:
        config = {
            "Model": {},
            "LayerName": {
                "conv1_bn": {"Precision": {"accum": "conv-auto"}},
                "output_dense": {"Precision": {"accum": "dense-auto"}},
                "output_dense_linear": {"Precision": {"accum": "linear-auto"}},
                "softmax": {
                    "Precision": {"accum": "softmax-auto", "result": "result-auto"}
                },
            },
        }
        model = SimpleNamespace(
            name="fashion_dense_8_bit",
            layers=[
                SimpleNamespace(name="conv1_bn"),
                SimpleNamespace(name="output_dense"),
                SimpleNamespace(name="softmax"),
            ],
        )

        hls4ml_build.configure_common(config, model)

        self.assertEqual(config["LayerName"]["conv1_bn"]["Precision"]["accum"], "fixed<8,4>")
        self.assertEqual(config["LayerName"]["output_dense"]["Precision"]["accum"], "dense-auto")
        self.assertEqual(
            config["LayerName"]["output_dense_linear"]["Precision"]["accum"],
            "linear-auto",
        )
        self.assertEqual(config["LayerName"]["softmax"]["Precision"]["accum"], "softmax-auto")
        self.assertEqual(
            config["LayerName"]["softmax"]["Precision"]["result"],
            "fixed<8,4,RND,SAT>",
        )

    def test_common_precision_handles_only_generated_output_layer_names_present(self) -> None:
        config = {
            "Model": {},
            "LayerName": {
                "hidden_dense": {"Precision": {"accum": "hidden-auto"}},
                "output_dense_linear": {"Precision": {"result": "linear-auto"}},
                "softmax": {"Precision": {"result": "softmax-auto"}},
            },
        }
        model = SimpleNamespace(
            name="fashion_dense_8_bit",
            layers=[
                SimpleNamespace(name="hidden_dense"),
                SimpleNamespace(name="output_dense_linear"),
                SimpleNamespace(name="softmax"),
            ],
        )

        hls4ml_build.configure_common(config, model)

        self.assertEqual(
            config["LayerName"]["hidden_dense"]["Precision"]["accum"],
            "fixed<8,4>",
        )
        self.assertNotIn(
            "accum", config["LayerName"]["output_dense_linear"]["Precision"]
        )
        self.assertNotIn("accum", config["LayerName"]["softmax"]["Precision"])

    def test_equal_outputs_pass(self) -> None:
        values = np.array([[1.0, 2.0]])
        result = compare_outputs("model", values, values, atol=0.0, rtol=0.0)
        self.assertTrue(result["passed"])

    def test_outputs_within_tolerance_pass(self) -> None:
        reference = np.array([[1.0]])
        actual = np.array([[1.01]])
        result = compare_outputs("model", reference, actual, atol=0.02, rtol=0.0)
        self.assertTrue(result["passed"])

    def test_outputs_outside_tolerance_fail(self) -> None:
        reference = np.array([[1.0]])
        actual = np.array([[1.1]])
        result = compare_outputs("model", reference, actual, atol=0.01, rtol=0.0)
        self.assertFalse(result["passed"])

    def test_missing_tolerance_is_actionable(self) -> None:
        with self.assertRaisesRegex(ValueError, "CSIM_ATOL is required"):
            parse_tolerance(None, "CSIM_ATOL")

    def test_missing_cli_tolerances_are_actionable(self) -> None:
        for atol, rtol, missing in (
            (None, "0", "--csim-atol"),
            ("0", None, "--csim-rtol"),
        ):
            with self.subTest(missing=missing), self.assertRaisesRegex(
                ValueError, f"{missing} is required"
            ):
                hls4ml_build.stage1_tolerances(
                    SimpleNamespace(csim_atol=atol, csim_rtol=rtol)
                )

    def test_missing_cli_tolerance_stops_before_csim(self) -> None:
        argv = [
            "hls4ml_build.py",
            "--model",
            "model.h5",
            "--inputs",
            "inputs.npy",
            "--csim",
            "--synth",
            "--csim-rtol",
            "0",
        ]
        with mock.patch("sys.argv", argv), mock.patch.object(
            hls4ml_build, "load_qmodel"
        ) as load_model, mock.patch.object(
            hls4ml_build, "run_command"
        ) as run_command:
            self.assertEqual(hls4ml_build.main(), 1)
            load_model.assert_not_called()
            run_command.assert_not_called()

    def test_zero_and_positive_cli_tolerances_are_accepted(self) -> None:
        self.assertEqual(
            hls4ml_build.stage1_tolerances(
                SimpleNamespace(csim_atol="0", csim_rtol="0")
            ),
            (0.0, 0.0),
        )
        self.assertEqual(
            hls4ml_build.stage1_tolerances(
                SimpleNamespace(csim_atol="1e-3", csim_rtol="2.5e-2")
            ),
            (1e-3, 2.5e-2),
        )

    def test_invalid_tolerances_fail(self) -> None:
        for value in ("-1", "nan", "inf", "not-a-number"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_tolerance(value, "CSIM_RTOL")

    def test_comparison_json_records_supplied_tolerances(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.npy"
            actual = root / "csim_results.log"
            report = root / "csim_comparison.json"
            np.save(reference, np.array([[1.0, 2.0]]))
            actual.write_text("1.0 2.0\n", encoding="utf-8")
            compare_files(
                "model",
                reference,
                actual,
                report,
                atol=1e-3,
                rtol=2e-3,
            )
            result = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(result["atol"], 1e-3)
            self.assertEqual(result["rtol"], 2e-3)

    def test_non_finite_outputs_fail(self) -> None:
        for value in (np.nan, np.inf):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "NaN or infinity"
            ):
                compare_outputs(
                    "model",
                    np.array([[1.0]]),
                    np.array([[value]]),
                    atol=0.0,
                    rtol=0.0,
                )

    def test_shape_mismatch_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            compare_outputs(
                "model",
                np.zeros((1, 2)),
                np.zeros((2, 1)),
                atol=0.0,
                rtol=0.0,
            )


if __name__ == "__main__":
    unittest.main()
