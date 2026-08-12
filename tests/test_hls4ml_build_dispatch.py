#!/usr/bin/env python3
"""Exercise the Stage 1-only hls4ml_build.py argument surface.

hls4ml_build.py imports hls4ml/numpy/qkeras unconditionally at module
level, and those aren't installed in every environment this suite runs
in. None of that is needed to test parse_args() or main()'s dispatch
logic, so those three packages are stubbed in sys.modules before the
one real import, via patch.dict so the stubs are removed again
afterward and don't leak into other test modules that rely on numpy's
absence being a real, detectable condition (e.g. test_vitis_continuation).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_STUB_MODULES = {
    "hls4ml": MagicMock(name="hls4ml"),
    "hls4ml.utils": MagicMock(name="hls4ml.utils"),
    "hls4ml.utils.config": MagicMock(name="hls4ml.utils.config"),
    "numpy": MagicMock(name="numpy"),
    "qkeras": MagicMock(name="qkeras"),
    "qkeras.utils": MagicMock(name="qkeras.utils"),
}

with patch.dict(sys.modules, _STUB_MODULES):
    sys.modules.pop("hls4ml_build", None)
    import hls4ml_build


class RootBuildDispatchTests(unittest.TestCase):
    def parse(self, argv: list[str]):
        with patch.object(sys, "argv", ["hls4ml_build.py", *argv]):
            return hls4ml_build.parse_args()

    def test_stage1_csim_arguments_parse(self) -> None:
        args = self.parse(
            [
                "--csim",
                "--model",
                "demo.h5",
                "--inputs",
                "inputs.npy",
                "--csim-atol",
                "1e-5",
                "--csim-rtol",
                "2e-5",
            ]
        )
        self.assertTrue(args.csim)
        self.assertEqual(args.model, "demo.h5")
        self.assertEqual(args.inputs, "inputs.npy")
        self.assertEqual(args.csim_atol, "1e-5")
        self.assertEqual(args.csim_rtol, "2e-5")

    def test_root_exposes_no_later_stage_entrypoints(self) -> None:
        for name in (
            "synthesize_after_csim",
            "optimize_fifos_after_synth",
            "package_and_cosim_after_synth",
            "implement_after_cosim",
        ):
            with self.subTest(name=name):
                self.assertFalse(hasattr(hls4ml_build, name))

    def test_removed_legacy_flags_are_rejected(self) -> None:
        for flag in (
            "--synth",
            "--cosim",
            "--bitfile",
            "--export",
            "--continue-after-synth",
            "--csynth-from-csim",
            "--fifo-opt-after-synth",
            "--package-cosim-after-synth",
            "--implement-after-cosim",
        ):
            with self.subTest(flag=flag), patch.object(
                sys, "argv", ["hls4ml_build.py", flag]
            ), self.assertRaises(SystemExit):
                hls4ml_build.parse_args()


if __name__ == "__main__":
    unittest.main()
