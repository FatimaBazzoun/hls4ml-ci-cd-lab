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


class RestoreModeDispatchTests(unittest.TestCase):
    def parse(self, argv: list[str]):
        with patch.object(sys, "argv", ["hls4ml_build.py", *argv]):
            return hls4ml_build.parse_args()

    def test_package_cosim_flag_parses(self) -> None:
        args = self.parse(["--package-cosim-after-synth"])
        self.assertTrue(args.package_cosim_after_synth)
        self.assertFalse(args.implement_after_cosim)
        self.assertFalse(args.continue_after_synth)

    def test_implement_after_cosim_flag_parses(self) -> None:
        args = self.parse(["--implement-after-cosim"])
        self.assertTrue(args.implement_after_cosim)
        self.assertFalse(args.package_cosim_after_synth)

    def test_package_cosim_dispatches_to_its_own_function(self) -> None:
        with patch.object(
            hls4ml_build, "package_and_cosim_after_synth", return_value=0
        ) as mock_fn, patch.object(
            hls4ml_build, "implement_after_cosim"
        ) as mock_other, patch.object(
            sys, "argv", ["hls4ml_build.py", "--package-cosim-after-synth"]
        ):
            rc = hls4ml_build.main()
        mock_fn.assert_called_once_with()
        mock_other.assert_not_called()
        self.assertEqual(rc, 0)

    def test_implement_after_cosim_dispatches_to_its_own_function(self) -> None:
        with patch.object(
            hls4ml_build, "implement_after_cosim", return_value=0
        ) as mock_fn, patch.object(
            hls4ml_build, "package_and_cosim_after_synth"
        ) as mock_other, patch.object(
            sys, "argv", ["hls4ml_build.py", "--implement-after-cosim"]
        ):
            rc = hls4ml_build.main()
        mock_fn.assert_called_once_with()
        mock_other.assert_not_called()
        self.assertEqual(rc, 0)

    def test_continue_after_synth_still_dispatches_via_wrapper(self) -> None:
        with patch.object(
            hls4ml_build, "continue_after_synth", return_value=0
        ) as mock_fn, patch.object(
            sys, "argv", ["hls4ml_build.py", "--continue-after-synth"]
        ):
            rc = hls4ml_build.main()
        mock_fn.assert_called_once_with()
        self.assertEqual(rc, 0)

    def test_continue_after_synth_wrapper_calls_both_phases_in_order(self) -> None:
        call_order: list[str] = []
        with patch.object(
            hls4ml_build,
            "package_and_cosim_after_synth",
            side_effect=lambda: call_order.append("cosim") or 0,
        ) as mock_cosim, patch.object(
            hls4ml_build,
            "implement_after_cosim",
            side_effect=lambda: call_order.append("implementation") or 0,
        ) as mock_impl:
            rc = hls4ml_build.continue_after_synth()
        mock_cosim.assert_called_once_with()
        mock_impl.assert_called_once_with()
        self.assertEqual(call_order, ["cosim", "implementation"])
        self.assertEqual(rc, 0)

    def test_continue_after_synth_stops_if_cosim_phase_raises(self) -> None:
        with patch.object(
            hls4ml_build,
            "package_and_cosim_after_synth",
            side_effect=RuntimeError("boom"),
        ), patch.object(hls4ml_build, "implement_after_cosim") as mock_impl:
            with self.assertRaises(RuntimeError):
                hls4ml_build.continue_after_synth()
        mock_impl.assert_not_called()

    def test_both_new_flags_together_is_rejected(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                "hls4ml_build.py",
                "--package-cosim-after-synth",
                "--implement-after-cosim",
            ],
        ):
            with self.assertRaises(SystemExit) as ctx:
                hls4ml_build.main()
        self.assertIn("Select only one restore-only mode", str(ctx.exception))

    def test_new_flag_combined_with_model_is_rejected(self) -> None:
        with patch.object(
            sys,
            "argv",
            ["hls4ml_build.py", "--package-cosim-after-synth", "--model", "foo.h5"],
        ):
            with self.assertRaises(SystemExit) as ctx:
                hls4ml_build.main()
        self.assertIn(
            "Restore-only modes cannot be combined", str(ctx.exception)
        )

    def test_implement_after_cosim_combined_with_bitfile_is_rejected(self) -> None:
        with patch.object(
            sys, "argv", ["hls4ml_build.py", "--implement-after-cosim", "--bitfile"]
        ):
            with self.assertRaises(SystemExit) as ctx:
                hls4ml_build.main()
        self.assertIn(
            "Restore-only modes cannot be combined", str(ctx.exception)
        )

    def test_package_cosim_combined_with_old_continue_flag_is_rejected(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                "hls4ml_build.py",
                "--package-cosim-after-synth",
                "--continue-after-synth",
            ],
        ):
            with self.assertRaises(SystemExit) as ctx:
                hls4ml_build.main()
        self.assertIn("Select only one restore-only mode", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
