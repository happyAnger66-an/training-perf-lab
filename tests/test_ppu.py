import importlib.util
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1] / "experiments/02.4-ppu-m890p"


def load(name):
    spec = importlib.util.spec_from_file_location(name, LAB / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PpuTests(unittest.TestCase):
    def test_rebuild(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch.dict(sys.modules, predict=load("predict")):
                load("analyze").analyze(LAB.parent, out)
            load("plot").render(out, out / "roofline.svg")
            for dest in out.iterdir():
                ref = (
                    LAB
                    / ("figures" if dest.suffix == ".svg" else "reports")
                    / dest.name
                )
                self.assertEqual(dest.read_bytes(), ref.read_bytes(), dest.name)

    def test_reduction(self):
        mod = load("analyze")
        self.assertEqual(mod.slowest_windows([[20, 10, 1], [1, 1, 30]]), [20, 10, 30])
        self.assertAlmostEqual(mod.intensity(4096), 4096 / 3)

    def test_latency(self):
        mod = load("predict")
        model = json.loads((LAB / "reports/model.json").read_text())
        result = mod.estimate(model, 128, 4096, 4096, "all_reduce", 32)
        self.assertEqual(result["payload_MiB"], 1)
        self.assertEqual(
            result["communication_us"], model["collective_us"]["32"]["all_reduce"][1]
        )
        self.assertEqual(
            mod.estimate(model, 128, 4096, 4096, "all_gather", 8)["payload_MiB"], 8
        )
        self.assertAlmostEqual(mod.latency([1, 4], [5, 20], 2), 10)
        with self.assertRaises(ValueError):
            mod.latency([1, 4], [5, 20], 5)
        with self.assertRaises(ValueError):
            mod.estimate(model, 0, 10, 10)
