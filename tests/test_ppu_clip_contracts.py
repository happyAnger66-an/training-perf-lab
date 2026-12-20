"""Cross-check same-seed error metrics across layouts and AdamW output contracts."""
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1] / "experiments"


def checks(number, mode):
    root, = ROOT.glob(f"02.{number}-*")
    values = {}
    for path in (root/"data").glob("*/run-*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["mode"] == mode and row["round"] == 1:
                key = row["seed"], row["case"], row["stage"]
                if key in values:
                    raise ValueError(key)
                values[key] = {k: v for k, v in row.items() if k not in ("us", "mode")}
    return values


class ClipContractTests(unittest.TestCase):
    def test_alternating_gradients(self):
        # Changing partition lengths and tables preserves all recorded error statistics.
        base = checks(85, "direct")
        self.assertEqual(len(base), 32)
        for mode in ("cached", "checked", "select", "rebuild"):
            rows = checks(87, mode)
            self.assertEqual(base.keys(), rows.keys())
            for key, row in rows.items():
                self.assertEqual(row.pop("max_rows"), 8 * row.pop("min_rows"))
                self.assertEqual(row, base[key])

    def test_published_weights(self):
        # Compare raw scalar statistics, distinct from on-device bitwise verification.
        for before, after in (("native", "native"), ("split", "produce"),
                              ("fused", "separate"), ("fused", "produce")):
            base, rows = checks(89, before), checks(91, after)
            self.assertEqual(len(base), 24)
            self.assertEqual(base.keys(), rows.keys())
            for key, row in rows.items():
                self.assertEqual(row.pop("low_self"), 0)
                self.assertEqual(row.pop("paired"), int(after == "produce"))
                self.assertLessEqual(row.pop("low_diff"), row["checked"])
                self.assertEqual(row, base[key])
