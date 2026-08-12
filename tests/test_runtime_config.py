from __future__ import annotations

import os
import unittest
from unittest import mock

from ci import runtime_config


class RuntimeConfigTests(unittest.TestCase):
    def env(self, **values: str):
        names = {
            "REUSE_FACTOR",
            "CLOCK_PERIOD_NS",
            "PROFILING_FIFO_DEPTH",
            "TARGET_BOARD",
            "SKIP_COSIM",
            "SKIP_HIL",
        }
        clean = {name: values.get(name, "") for name in names}
        return mock.patch.dict(os.environ, clean, clear=False)

    def test_defaults_preserve_current_configuration(self) -> None:
        with self.env():
            self.assertEqual(runtime_config.reuse_factor(), 1)
            self.assertEqual(runtime_config.clock_period_text(), "5ns")
            self.assertEqual(runtime_config.profiling_fifo_depth(), 100_000)
            self.assertEqual(runtime_config.target_board(), "zcu102")
            self.assertFalse(runtime_config.boolean("SKIP_COSIM"))
            self.assertFalse(runtime_config.boolean("SKIP_HIL"))

    def test_valid_overrides(self) -> None:
        with self.env(
            REUSE_FACTOR="4",
            CLOCK_PERIOD_NS="3.25",
            PROFILING_FIFO_DEPTH="2048",
            TARGET_BOARD="ZCU102",
            SKIP_COSIM="TRUE",
            SKIP_HIL="true",
        ):
            self.assertEqual(runtime_config.reuse_factor(), 4)
            self.assertEqual(runtime_config.clock_period_text(), "3.25ns")
            self.assertEqual(runtime_config.profiling_fifo_depth(), 2048)
            self.assertEqual(runtime_config.target_board(), "zcu102")
            self.assertTrue(runtime_config.boolean("SKIP_COSIM"))
            self.assertTrue(runtime_config.boolean("SKIP_HIL"))

    def test_invalid_inputs_are_rejected(self) -> None:
        for name, function, values in (
            ("REUSE_FACTOR", runtime_config.reuse_factor, ("0", "-1", "abc", "4.5")),
            ("PROFILING_FIFO_DEPTH", runtime_config.profiling_fifo_depth, ("0", "-2", "1.5")),
            ("CLOCK_PERIOD_NS", runtime_config.clock_period_text, ("0", "-1", "abc", "nan", "inf")),
        ):
            for value in values:
                with self.subTest(name=name, value=value), self.env(**{name: value}):
                    with self.assertRaises(ValueError):
                        function()
        with self.env(TARGET_BOARD="other"):
            with self.assertRaisesRegex(ValueError, "only 'zcu102'"):
                runtime_config.target_board()
        with self.env(SKIP_HIL="yes"):
            with self.assertRaisesRegex(ValueError, "true or false"):
                runtime_config.boolean("SKIP_HIL")
        with self.env(SKIP_COSIM="1"):
            with self.assertRaisesRegex(ValueError, "true or false"):
                runtime_config.boolean("SKIP_COSIM")


if __name__ == "__main__":
    unittest.main()
