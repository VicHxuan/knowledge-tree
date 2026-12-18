"""K123 教学算例及外部台架记录的回归测试。"""

import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from examples import real_to_sim as demo


class RealToSimTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bench = self.root / "bench.csv"
        demo.write_demo(self.bench)

    def run_cli(self, name, *options):
        subprocess.run([sys.executable, demo.__file__, "--out", name, *options],
                       cwd=self.root, capture_output=True, text=True, check=True)
        return json.loads((self.root / name / "parameters.json").read_text(encoding="utf-8"))

    def test_demo_and_held_out_residual(self):
        report = self.run_cli("demo")
        out = self.root / "demo"
        self.assertEqual(report["source"], "synthetic")
        self.assertEqual(report["fit_range"], {"u": [0.5, 1], "V": [12, 16]})
        self.assertEqual(report["thrust_model"], {
            "model": "K123", "reference": "four_motor_equivalent",
            "voltage_unit": "V", "thrust_unit": "N",
            "k1": 0.15625, "k2": 2, "k3": 0.5,
        })
        self.assertEqual(report["validation"], {"rmse_N": 0.025, "max_abs_N": 0.025})
        with (out / "validation.csv").open(newline="", encoding="utf-8") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["run"], "R14")
        self.assertEqual([float(row[k]) for k in ("u", "V", "T_N", "predicted_N", "residual_N")],
                         [0.6, 14, 3.65, 3.675, 0.025])
        self.assertTrue((out / "thrust.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_steady_platform_medians(self):
        with self.bench.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 35)
        for offset in range(0, len(rows), 5):
            self.assertEqual([r["steady"] for r in rows[offset:offset + 5]], list("00111"))
        self.assertEqual([float(r["t_s"]) for r in rows[:15]], [i / 20 for i in range(15)])
        self.assertEqual([float(r["V"]) for r in rows[:5]], [12.10, 12.02, 11.99, 12, 12.01])
        self.assertEqual([float(r["T_N"]) for r in rows[:5]],
                         [1.4, 1.96, 2.099375, 2.109375, 2.119375])
        # 修改瞬态和一个稳态极值，稳态中位数应保持不变。
        rows[0]["T_N"] = rows[4]["T_N"] = "100"
        with self.bench.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=demo.HEADER)
            writer.writeheader()
            writer.writerows(rows)
        fit, test = demo.read_bench(self.bench)
        self.assertEqual([p.T_N for p in fit], [2.109375, 4.05, 5.625, 3.75, 7.2, 10])
        self.assertEqual([p.T_N for p in test], [3.65])

    def test_external_test_data_only_changes_validation(self):
        # 增加一个留出平台，预测 3.675 N，残差为 −0.075 N。
        with self.bench.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["R14", "test", 2, 0.25, 0.6, 14, 3.75, 1])
        report = self.run_cli("replay", "--bench", self.bench)
        self.assertEqual(report["source"], "csv")
        self.assertEqual([report["thrust_model"][k] for k in ("k1", "k2", "k3")],
                         [0.15625, 2, 0.5])
        self.assertAlmostEqual(report["validation"]["rmse_N"], ((0.025**2 + 0.075**2) / 2)**0.5)
        self.assertAlmostEqual(report["validation"]["max_abs_N"], 0.075)

    def test_invalid_rows_and_split_leakage(self):
        original = self.bench.read_text(encoding="utf-8")
        for before, after in [("R12,fit,2", "R12,test,2"), ("0.05,0.5", "0.00,0.5"),
                              ("12.10", "nan"), ("0.5,12.10", "1.1,12.10"),
                              ("R14,test", "R14,fit"), ("12.10", "-1")]:
            with self.subTest(after=after), self.assertRaises(ValueError):
                self.bench.write_text(original.replace(before, after), encoding="utf-8")
                demo.read_bench(self.bench)

    def test_identifiability(self):
        fit, _ = demo.read_bench(self.bench)
        with self.assertRaisesRegex(ValueError, "电压"):
            demo.fit_k123([p for p in fit if p.V == 12])
        with self.assertRaisesRegex(ValueError, "油门"):
            demo.fit_k123([p for p in fit if p.u == 0.5])

    def test_preserve_existing_outputs(self):
        out = self.root / "keep"
        out.mkdir()
        existing = out / "thrust.png"
        existing.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            demo.run(out)
        self.assertEqual(list(out.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
