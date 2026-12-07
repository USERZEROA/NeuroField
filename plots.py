"""Figures P1-P5 of PROPOSAL.md step 5.4, from locate.json and eval.json.

    python plots.py --runs results/pilot_L20_s0 results/pilot_L16_s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8b949e"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {  # rule -> (label, colour)
    "S1D1": ("均值置信度（v1 的 A 和 B）", BLUE),
    "S2D2": ("硬投票", ORANGE),
    "S5": ("学习型（同时看两种信号）", AQUA),
    "S3D1": ("分歧度", YELLOW),
    "FIXD1": ("固定唤醒个数", GRAY),
}
CALIB = {"raw": "原始输出", "temp": "温度缩放后"}
FAMILY = {"clean": "无故障", "f1_zero": "F1 输入置零", "f2_noise": "F2 输入噪声", "f3_sat": "F3 输出饱和",
          "f4_weight": "F4 权重扰动", "f5": "F5 遮挡"}


def setup():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "figure.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True,
    })


def cond_label(name: str, m) -> str:
    if name == "clean":
        return "无故障"
    if name.startswith("f5_"):
        _, size, content, where = name.split("_")
        return f"F5 遮挡 {size}×{size} {'置零' if content == 'zero' else '噪声'} {'随机位置' if where == 'random' else '正中'}"
    fam, mm = name.rsplit("_m", 1)
    return f"{FAMILY[fam]}，{mm} 个模块"


def load(run: Path):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    loc = json.loads((run / "locate.json").read_text(encoding="utf-8"))
    ev = json.loads((run / "eval.json").read_text(encoding="utf-8"))
    return cfg, loc, ev


def rule(block: dict, cond: dict, key: str) -> dict:
    return cond["rules"][block["s5_headline"] if key == "S5" else key]


def draw_curves(ax, block, cond, keys, annotate_votes=False):
    for key in keys:
        r = rule(block, cond, key)
        pts = sorted(zip(r["cost"], r["acc"]))
        xs, ys = [p[0] for p in pts], [100 * p[1] for p in pts]
        label, color = SERIES[key]
        discrete = key in ("S2D2", "FIXD1")
        ax.plot(xs, ys, color=color, lw=2, label=label, solid_capstyle="round", zorder=3 if key != "FIXD1" else 2,
                marker="o" if discrete else None, ms=5.5 if key == "S2D2" else 4.5, mec="white", mew=1.2)
        if annotate_votes and key == "S2D2":
            r2 = cond["rules"]["S2D2"]
            for q in (2, 3):  # thresholds are 1..9 votes, in order
                ax.annotate(f"{q} 票", (r2["cost"][q - 1], 100 * r2["acc"][q - 1]), textcoords="offset points",
                            xytext=(-6, 7), ha="right", fontsize=8, color=INK)
    ax.set_xlim(2.9, 8.1)
    ax.set_xticks(range(3, 9))


def fig_p1(runs, out):
    """Where honest and faulty modules sit: mean max-probability, per fault family."""
    fig, axes = plt.subplots(1, len(runs), figsize=(6.4 * len(runs), 5.6), squeeze=False)
    for ax, (cfg, loc, _) in zip(axes[0], runs):
        raw, temp = loc["calibration"]["raw"], loc["calibration"]["temp"]
        rows = [r for r in raw["conditions"] if r["name"] != "clean" and (r["family"] == "f5" or r["m"] == 1)]
        rows_t = {r["name"]: r for r in temp["conditions"]}
        ys = list(range(len(rows)))[::-1]
        for y, r in zip(ys, rows):
            ft = rows_t[r["name"]]["faulty"]
            ax.plot([r["faulty"]["conf"], ft["conf"]], [y, y], color=AXIS, lw=1, zorder=1)
            ax.scatter(r["faulty"]["conf"], y, s=52, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=3)
            ax.scatter(ft["conf"], y, s=52, facecolor="white", edgecolor=ORANGE, linewidth=1.8, zorder=3)
            ax.text(1.03, y, f"精度 {r['faulty']['acc']:.2f}　同类率 {r['faulty']['same_class_rate']:.2f}",
                    va="center", fontsize=8.5, color=INK2, transform=ax.get_yaxis_transform())
        ax.axvline(raw["honest"]["conf"], color=BLUE, lw=2)
        ax.axvline(temp["honest"]["conf"], color=BLUE, lw=2, ls=(0, (4, 3)))
        ax.set_yticks(ys)
        labels = [cond_label(r["name"], r["m"]).replace("，1 个模块", "") for r in rows]
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 1)
        ax.set_xlabel("平均最大概率")
        ax.set_title(f"视野边长 {cfg['layout']}：正常模块单模块精度 {raw['honest']['acc_single']:.3f}", loc="left")
        ax.grid(axis="y", visible=False)
    handles = [
        plt.Line2D([], [], color=BLUE, lw=2, label="正常模块（原始输出）"),
        plt.Line2D([], [], color=BLUE, lw=2, ls=(0, (4, 3)), label="正常模块（温度缩放后）"),
        plt.Line2D([], [], marker="o", ls="", color=ORANGE, mec="white", ms=8, label="故障模块（原始输出）"),
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=ORANGE, mew=1.8, ms=8, label="故障模块（温度缩放后）"),
    ]
    one = len(runs) == 1
    fig.legend(handles=handles, loc="lower center", ncol=2 if one else 4, frameon=False)
    fig.suptitle("图 P1　定位：正常模块和故障模块各有多自信（验证集）", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.11 if one else 0.06, 0.74 if one else 0.9, 0.95), w_pad=12)
    fig.savefig(out / "fig_P1_locate.png")
    plt.close(fig)


def fig_p2(runs, out):
    """Clean data: accuracy vs average wake count, with the two oracle reference points."""
    fig, axes = plt.subplots(len(runs), 2, figsize=(11.5, 4.3 * len(runs)), squeeze=False)
    for row, (cfg, _, ev) in zip(axes, runs):
        for ax, calib in zip(row, ("raw", "temp")):
            block = ev["calibration"][calib]
            cond = block["conditions"]["clean"]
            draw_curves(ax, block, cond, ["FIXD1", "S3D1", "S1D1", "S2D2", "S5"], annotate_votes=True)
            o = cond["oracle"]
            ax.scatter(o["stability"]["cost"], 100 * o["stability"]["acc"], marker="D", s=46, color=INK, zorder=4,
                       label="上界：事先知道答案何时不再变")
            ax.scatter(o["correct"]["cost"], 100 * o["correct"]["acc"], marker="^", s=52, color=INK2, zorder=4,
                       label="上界：事先知道何时答对")
            ax.set_title(f"视野边长 {cfg['layout']}，{CALIB[calib]}", loc="left")
            ax.set_xlabel("平均唤醒的模块数")
            ax.set_ylabel("测试精度（%）")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("图 P2　无故障时各停止信号的精度与平均唤醒数", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.75 / (4.3 * len(runs)), 1, 0.95))
    fig.savefig(out / "fig_P2_clean.png")
    plt.close(fig)


def fig_p3(run, out, calib):
    """Every fault condition as a small panel."""
    cfg, _, ev = run
    block = ev["calibration"][calib]
    names = [n for n in block["conditions"] if n != "clean"]
    cols = 4
    rows = (len(names) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.9 * rows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        cond = block["conditions"][name]
        draw_curves(ax, block, cond, ["FIXD1", "S1D1", "S2D2", "S5"])
        ax.set_title(cond_label(name, cond["m"]), loc="left", fontsize=9.5)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("平均唤醒的模块数")
    for ax in axes[:, 0]:
        ax.set_ylabel("测试精度（%）")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"图 P3　故障条件下的曲线（视野边长 {cfg['layout']}，{CALIB[calib]}）", x=0.02, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out / f"fig_P3_faults_L{cfg['layout']}_{calib}.png")
    plt.close(fig)


def fig_p4(run, out):
    """Summary gaps with bootstrap intervals, and the pre-registered toy prediction."""
    cfg, loc, ev = run
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 9.2), sharey=True)
    for ax, calib in zip(axes, ("raw", "temp")):
        block = ev["calibration"][calib]
        s5 = block["s5_headline"]
        toy = {r["name"]: r["toy_gap_pp"] for r in loc["calibration"][calib]["conditions"]}
        names = list(block["conditions"])
        comps = [("S2D2-S1D1", "硬投票 − 均值置信度", ORANGE), (f"{s5}-S1D1", "学习型 − 均值置信度", AQUA),
                 (f"{s5}-S2D2", "学习型 − 硬投票", BLUE)]
        for i, name in enumerate(names):
            y0 = len(names) - 1 - i
            for j, (key, _, color) in enumerate(comps):
                g = block["conditions"][name]["gaps"][key]
                y = y0 + 0.24 - 0.24 * j
                ax.plot([g["lo_pp"], g["hi_pp"]], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.scatter(g["gap_pp"], y, s=30, color=color, edgecolor="white", linewidth=1, zorder=3)
            ax.scatter(toy[name], y0 + 0.24, marker="|", s=110, color=INK, zorder=4)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([cond_label(n, block["conditions"][n]["m"]) for n in names][::-1])
        ax.set_xlabel("精度差（百分点），平均唤醒 3.5 到 5 个模块的区间")
        ax.set_title(CALIB[calib], loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xscale("symlog", linthresh=5)
        ax.set_xticks([-30, -10, -5, -2, 0, 2, 5, 10, 30])
        ax.set_xticklabels(["−30", "−10", "−5", "−2", "0", "2", "5", "10", "30"])
    handles = [plt.Line2D([], [], color=c, lw=2, marker="o", mec="white", label=lab) for _, lab, c in comps]
    handles.append(plt.Line2D([], [], color=INK, marker="|", ls="", ms=11, label="合成模型对“硬投票 − 均值置信度”的预判"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"图 P4　各条件下的精度差与 95% 置信区间（视野边长 {cfg['layout']}，测试集）", x=0.02, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out / f"fig_P4_gaps_L{cfg['layout']}.png")
    plt.close(fig)


def fig_p5(runs, out):
    """How many directions one occluder touches, by layout."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    colors = [BLUE, ORANGE]
    for ax, size in zip(axes, (6, 10)):
        width = 0.8 / len(runs)
        for i, (cfg, _, ev) in enumerate(runs):
            hist = ev["calibration"]["raw"]["conditions"][f"f5_{size}_zero_random"]["affected_hist"]
            xs = [k + (i - (len(runs) - 1) / 2) * width for k in range(9)]
            ax.bar(xs, [100 * h for h in hist], width=width * 0.9, color=colors[i], label=f"视野边长 {cfg['layout']}")
        ax.set_xticks(range(9))
        ax.set_xlabel("被遮挡波及的方向数")
        ax.set_title(f"遮挡 {size}×{size}，位置随机", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("样本占比（%）")
    axes[0].legend(frameon=False)
    fig.suptitle("图 P5　一处遮挡会波及几个方向", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig_P5_occlusion_reach.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", type=str, default="report")
    args = ap.parse_args()
    setup()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [load(Path(r)) for r in args.runs]
    fig_p1(runs, out)
    fig_p2(runs, out)
    for run in runs:
        for calib in ("raw", "temp"):
            fig_p3(run, out, calib)
        fig_p4(run, out)
    fig_p5(runs, out)
    print("wrote figures to", out)


if __name__ == "__main__":
    main()
