from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import hil_power


class HilPowerTests(unittest.TestCase):
    def make_hwmon(self, root: Path, name: str = "ina226") -> Path:
        device = root / "hwmon0"
        device.mkdir(parents=True)
        (device / "name").write_text(name + "\n", encoding="utf-8")
        return device

    def test_direct_power_sensor_from_mocked_hwmon_tree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device = self.make_hwmon(root)
            (device / "power1_label").write_text("VCCINT\n", encoding="utf-8")
            (device / "power1_input").write_text("2500000\n", encoding="utf-8")
            provider = hil_power.HwmonPowerProvider(root)
            self.assertTrue(provider.discover())
            self.assertEqual(provider.read(), {"hwmon0:power1": 2.5})
            provenance = provider.provenance()
            self.assertEqual(provenance["provider"], "generic_linux_hwmon_fallback")
            self.assertEqual(provenance["rail_labels"], ["VCCINT"])
            self.assertEqual(provenance["coverage"], "subset")

    def test_explicit_total_coverage_reaches_selected_provider(self) -> None:
        provider = mock.Mock()
        provider.discover.return_value = True
        with mock.patch.object(hil_power, "HwmonPowerProvider", return_value=provider) as cls:
            self.assertIs(hil_power.select_power_provider("total"), provider)
        cls.assert_called_once_with(coverage="total")

    def test_current_voltage_pair_from_mocked_hwmon_tree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device = self.make_hwmon(root)
            (device / "curr2_label").write_text("rail-two\n", encoding="utf-8")
            (device / "curr2_input").write_text("2000\n", encoding="utf-8")
            (device / "in2_input").write_text("1200\n", encoding="utf-8")
            provider = hil_power.HwmonPowerProvider(root)
            self.assertTrue(provider.discover())
            self.assertEqual(provider.read(), {"hwmon0:derived2": 2.4})
            self.assertEqual(
                provider.provenance()["sensor_paths"],
                [str(device / "curr2_input"), str(device / "in2_input")],
            )

    def test_direct_power_is_not_double_counted_with_derived_same_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device = self.make_hwmon(root)
            (device / "power1_label").write_text("VCCINT\n", encoding="utf-8")
            (device / "power1_input").write_text("2500000\n", encoding="utf-8")
            # Drivers do not necessarily use byte-identical labels for their
            # power and current channels, so deduplication must use the hwmon
            # channel identity rather than relying on dict-key replacement.
            (device / "curr1_label").write_text("VCCINT current\n", encoding="utf-8")
            (device / "curr1_input").write_text("2500\n", encoding="utf-8")
            (device / "in1_input").write_text("1000\n", encoding="utf-8")
            provider = hil_power.HwmonPowerProvider(root)
            self.assertTrue(provider.discover())
            reading = provider.read()
            self.assertEqual(reading, {"hwmon0:power1": 2.5})
            self.assertEqual(sum((reading or {}).values()), 2.5)

    def test_distinct_channels_with_same_label_are_both_counted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device = self.make_hwmon(root)
            for index in (1, 2):
                (device / f"power{index}_label").write_text("duplicate\n", encoding="utf-8")
                (device / f"power{index}_input").write_text("2500000\n", encoding="utf-8")
            provider = hil_power.HwmonPowerProvider(root)
            self.assertTrue(provider.discover())
            reading = provider.read()
            self.assertEqual(
                reading, {"hwmon0:power1": 2.5, "hwmon0:power2": 2.5}
            )
            self.assertEqual(sum((reading or {}).values()), 5.0)
            self.assertEqual(
                [channel["label"] for channel in provider.provenance()["channels"]],
                ["duplicate", "duplicate"],
            )

    def test_unavailable_hwmon_tree_and_null_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "missing"
            provider = hil_power.HwmonPowerProvider(root)
            self.assertFalse(provider.discover())
            self.assertIsNone(provider.read())
        null = hil_power.NullPowerProvider(detail="not found")
        self.assertFalse(null.discover())
        self.assertIsNone(null.read())
        self.assertEqual(null.provenance()["status"], "unavailable")

    def test_permission_error_is_reported_in_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device = self.make_hwmon(root)
            power_path = device / "power1_input"
            power_path.write_text("1000000\n", encoding="utf-8")
            provider = hil_power.HwmonPowerProvider(root)
            self.assertTrue(provider.discover())
            original = Path.read_text

            def deny_sensor(path: Path, *args, **kwargs):
                if path == power_path:
                    raise PermissionError("denied")
                return original(path, *args, **kwargs)

            with mock.patch.object(Path, "read_text", autospec=True, side_effect=deny_sensor):
                self.assertIsNone(provider.read())
            self.assertEqual(provider.provenance()["status"], "permission_denied")

            discovery_provider = hil_power.HwmonPowerProvider(root)
            name_path = device / "name"

            def deny_discovery(path: Path, *args, **kwargs):
                if path == name_path:
                    raise PermissionError("denied")
                return original(path, *args, **kwargs)

            with mock.patch.object(Path, "read_text", autospec=True, side_effect=deny_discovery):
                self.assertFalse(discovery_provider.discover())
            self.assertEqual(
                discovery_provider.provenance()["status"], "permission_denied"
            )

    def test_zero_and_invalid_sensor_readings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device = self.make_hwmon(root)
            sensor = device / "power1_input"
            sensor.write_text("0\n", encoding="utf-8")
            provider = hil_power.HwmonPowerProvider(root)
            self.assertTrue(provider.discover())
            self.assertEqual(provider.read(), {"hwmon0:power1": 0.0})
            sensor.write_text("not-a-number\n", encoding="utf-8")
            self.assertIsNone(provider.read())
        self.assertIsNone(hil_power.pixels_per_second_per_watt(1000.0, 0.0))
        self.assertIsNone(hil_power.pixels_per_second_per_watt(1000.0, -1.0))

    def test_power_summary_and_unavailable_samples(self) -> None:
        self.assertEqual(hil_power.summarize_power([], [1.0]), {"status": "unavailable"})
        result = hil_power.summarize_power([2.0, 4.0], [5.0, 7.0, 9.0])
        self.assertEqual(result["status"], "measured")
        self.assertEqual(result["idle_mean_w"], 3.0)
        self.assertEqual(result["active_mean_w"], 7.0)
        self.assertEqual(result["active_peak_w"], 9.0)
        self.assertEqual(result["dynamic_mean_w"], 4.0)

    def test_sampler_sums_rails(self) -> None:
        provider = mock.Mock()
        provider.read.side_effect = [{"a": 1.0, "b": 2.0}, None]
        sampler = hil_power.PowerSampler(provider, interval_s=0.0, sleep=lambda _seconds: None)
        sampler._stop_event.is_set = mock.Mock(side_effect=[False, False, True])
        sampler._run()
        self.assertEqual(sampler.samples, [3.0])


if __name__ == "__main__":
    unittest.main()
