"""K123 单桨台架辨识示例。默认数据由教学算例合成。

python -m pip install numpy scipy matplotlib
python real_to_sim.py --out demo
python real_to_sim.py --bench demo/bench.csv --out replay
"""

import argparse
import csv
import json
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
from scipy.optimize import nnls

matplotlib.use("Agg")
from matplotlib import pyplot as plt


HEADER = ["run", "split", "plateau", "t_s", "u", "V", "T_N", "steady"]


class Plateau(NamedTuple):
    run: str
    plateau: str
    u: float
    V: float
    T_N: float


def write_demo(path):
    # 每个台阶给出油门、两次瞬态读数和稳态中值。各次试验独立计时。
    runs = [
        ("R12", "fit", 12, [(0.5, 1.4, 1.96, 2.109375), (0.8, 3.4, 3.9, 4.05),
                            (1.0, 5.1, 5.5, 5.625)]),
        ("R16", "fit", 16, [(0.5, 2.5, 3.5, 3.75), (0.8, 6.1, 6.95, 7.2),
                            (1.0, 9.1, 9.8, 10.0)]),
        ("R14", "test", 14, [(0.6, 2.4, 3.4, 3.65)]),
    ]
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for run, split, V, steps in runs:
            for p, (u, first, second, T) in enumerate(steps, 1):
                readings = [first, second, T - 0.01, T, T + 0.01]
                for i, dV in enumerate([0.10, 0.02, -0.01, 0, 0.01]):
                    t = (5 * (p - 1) + i) * 0.05
                    writer.writerow([run, split, p, f"{t:.2f}", u, f"{V+dV:.2f}",
                                     f"{readings[i]:.6f}", int(i >= 2)])


def read_bench(path):
    """同一次试验只属于一个集合。每个稳态平台在回归中占一行。"""
    splits, last_time, groups = {}, {}, {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError("表头应为 " + ",".join(HEADER))
        for line, row in enumerate(reader, 2):
            run, split, p, t, u, V, T, steady = map(str.strip, row)
            if not run or not p or split not in ("fit", "test") or steady not in ("0", "1"):
                raise ValueError(f"第 {line} 行的 run、plateau、split 或 steady 无效")
            if splits.setdefault(run, split) != split:
                raise ValueError(f"试验 {run} 同时出现在 fit 和 test 中")
            t, u, V, T = map(float, (t, u, V, T))
            if not np.isfinite([t, u, V, T]).all() or not (0 <= u <= 1 and V > 0 and T >= 0):
                raise ValueError(f"第 {line} 行含非有限值或油门、电压、推力越界")
            if t < 0 or t <= last_time.get(run, -1):
                raise ValueError(f"试验 {run} 的 t_s 应非负且严格递增")
            last_time[run] = t
            samples = groups.setdefault((run, p), [])
            if steady == "1":
                samples.append((u, V, T))

    points = {"fit": [], "test": []}
    for (run, p), samples in groups.items():
        if not samples:
            raise ValueError(f"试验 {run} 的平台 {p} 缺少稳态样本")
        point = Plateau(run, p, *np.median(samples, axis=0))
        points[splits[run]].append(point)
    if not points["fit"] or not points["test"]:
        raise ValueError("需要独立的 fit 和 test 试验")
    return points["fit"], points["test"]


def fit_k123(points):
    u, V, T = np.array([(p.u, p.V, p.T_N) for p in points]).T
    if np.any(u <= 0) or np.any(T <= 0):
        raise ValueError("对数回归要求拟合平台的油门和推力均为正")

    # 对同一油门档分别去均值，消去与油门有关的截距。
    x, y = np.log(V), np.log(4 * T)
    for level in np.unique(u):
        mask = u == level
        x[mask] -= x[mask].mean()
        y[mask] -= y[mask].mean()
    if x @ x <= np.finfo(float).eps:
        raise ValueError("同一油门档内缺少电压变化，无法辨识 K2")
    k2 = (x @ y) / (x @ x)

    # 以四桨等效推力拟合 A = K1(1 − K3) 和 B = K1 K3。
    design = (V ** k2)[:, None] * np.column_stack((u, u ** 2))
    if np.linalg.matrix_rank(design) < 2:
        raise ValueError("需要至少两个不同的正油门档来区分线性项和二次项")
    (A, B), _ = nnls(design, 4 * T)
    if A + B <= 0:
        raise ValueError("推力尺度为零，无法辨识 K3")
    return A + B, k2, B / (A + B)


def single_thrust(u, V, k1, k2, k3):
    return k1 * V ** k2 * ((1 - k3) * u + k3 * u ** 2) / 4


def plot_thrust(path, fit, test, params):
    u = np.linspace(0, 1, 201)
    volts = [p.V for p in fit]
    levels = np.unique([min(volts), np.median([p.V for p in test]), max(volts)])
    fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    for V, color in zip(levels, ["#49616b", "#ad441c", "#00675e"]):
        ax.plot(u, single_thrust(u, V, *params), color=color, label=f"{V:g} V")
    ax.scatter([p.u for p in fit], [p.T_N for p in fit], c="#192e38", label="Fit", zorder=3)
    ax.scatter([p.u for p in test], [p.T_N for p in test], facecolors="white",
               edgecolors="#ad441c", linewidths=2, s=55, label="Held-out readings", zorder=3)
    ax.set(xlabel="Normalized throttle u", ylabel="Single-rotor thrust (N)", ylim=(0, None))
    ax.legend(frameon=False)
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160)
    plt.close(fig)


def run(out, bench=None):
    out.mkdir(parents=True, exist_ok=True)
    outputs = ["parameters.json", "validation.csv", "thrust.png"]
    if bench is None:
        outputs.append("bench.csv")
    for name in outputs:
        if (out / name).exists():
            raise FileExistsError(f"{out / name} 已存在，请更换输出目录")
    if bench is None:
        write_demo(out / "bench.csv")
    fit, test = read_bench(bench or out / "bench.csv")
    params = fit_k123(fit)

    residuals = []
    with (out / "validation.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*Plateau._fields, "predicted_N", "residual_N"])
        for point in test:
            predicted = single_thrust(point.u, point.V, *params)
            residual = predicted - point.T_N
            residuals.append(residual)
            writer.writerow([*point, f"{predicted:.12g}", f"{residual:.12g}"])

    # 仅在导出时保留 12 位有效数字，验证和绘图均用原始拟合值。
    def reported(value):
        return float(f"{value:.12g}")

    report = {
        "source": "synthetic" if bench is None else "csv",
        "fit_range": {"u": [min(p.u for p in fit), max(p.u for p in fit)],
                      "V": [min(p.V for p in fit), max(p.V for p in fit)]},
        "thrust_model": {
            "model": "K123", "reference": "four_motor_equivalent",
            "voltage_unit": "V", "thrust_unit": "N",
            "k1": reported(params[0]), "k2": reported(params[1]), "k3": reported(params[2]),
        },
        "validation": {"rmse_N": reported(np.sqrt(np.mean(np.square(residuals)))),
                       "max_abs_N": reported(np.max(np.abs(residuals)))},
    }
    with (out / "parameters.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    plot_thrust(out / "thrust.png", fit, test, params)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="输出目录")
    parser.add_argument("--bench", type=Path, help="台架 CSV，省略时生成合成数据")
    args = parser.parse_args()
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = run(args.out, args.bench)
    except (OSError, ValueError, csv.Error, FloatingPointError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
