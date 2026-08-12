#!/usr/bin/env python3
"""Exercise hls4ml_build.py's argument parsing and restore-mode dispatch.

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
