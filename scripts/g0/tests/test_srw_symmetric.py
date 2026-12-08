"""SRW plan Task 2: read and write drift in units of the INT16 numerical floor (same yardstick on both sides)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import symmetric as sy


class FloorUnits(unittest.TestCase):
    def test_floor_state_is_one_unit(self):
        floor = np.array([0.99, 0.98, 0.97])
        self.assertAlmostEqual(sy.floor_units(floor, floor), 1.0)

    def test_ten_times_the_floor_drift_is_ten_units(self):
        floor = np.array([0.99, 0.99, 0.99])
        self.assertAlmostEqual(sy.floor_units(np.array([0.90, 0.90, 0.90]), floor), 10.0)

    def test_nan_ignored_and_empty_floor_raises(self):
        floor = np.array([0.99, np.nan, 0.99])
        self.assertAlmostEqual(sy.floor_units(np.array([0.9, np.nan, 0.9]), floor), 10.0)
        with self.assertRaises(ValueError):
            sy.floor_units(np.array([0.9]), np.array([1.0]))      # zero floor drift: unit undefined


class AboveFloor(unittest.TestCase):
    def test_share_above_5th_percentile_of_floor(self):
        floor = np.linspace(0.90, 1.0, 101)                       # 5th percentile = 0.905
        self.assertAlmostEqual(sy.above_floor_share(np.array([0.95, 0.5, 0.99, 0.8]), floor), 0.5)

    def test_nan_counts_as_not_defined(self):
        floor = np.linspace(0.90, 1.0, 101)
        self.assertAlmostEqual(sy.above_floor_share(np.array([0.99, np.nan]), floor), 1.0)


class Table(unittest.TestCase):
    def test_rows_for_each_state_and_side(self):
        rng = np.random.default_rng(0)
        floor = {"read": 1 - 0.01 * rng.random(50) - 1e-3, "write": 1 - 0.02 * rng.random(50) - 1e-3}
        states = {"A@INT4": {"read": 1 - 0.1 * rng.random(50), "write": 1 - 0.02 * rng.random(50)}}
        df = sy.symmetric_table(states, floor)
        self.assertEqual(set(df["side"]), {"read", "write"})
        self.assertEqual(len(df), 2)
        row = df.set_index("side")
        self.assertGreater(row.loc["read", "floor_units"], row.loc["write", "floor_units"])


if __name__ == "__main__":
    unittest.main()
