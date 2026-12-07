"""Figures for README.md (written to docs/).

    python viz/readme_figures.py

Reads only the small JSON files under results/ (no checkpoints, no logits):
  results/<run>/eval_tmlr_fine.json   stopping and decision rules, fine confidence-threshold grid
  results/tmlr_rep_*.json             reputation table
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "docs"

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, RED, GRAY = "#257de0", "#f47230", "#00b894", "#ec4647", "#efefef"

BANKS = {  # label -> run directories
    "CIFAR-100\n8 个小模块": ["pilot_L20_s0", "pilot_L20_s1", "pilot_L20_s2"],
    "CIFAR-100\n8 个 ResNet-18": ["strong_r18_s0", "strong_r18_s1", "strong_r18_s2"],
    "ImageNetV2\n8 个较弱模型": ["imnet_weak"],
    "ImageNetV2\n8 个较强模型": ["imnet_strong"],
}
FAMILIES = {
    "f6_perm": "把握正常的错答案",
    "f3_sat": "输出饱和（极度自信）",
    "f4_weight": "权重扰动",
    "f1_zero": "输入置零",
    "f2_noise": "输入换成噪声",
}


def style():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "legend.frameon": False, "legend.fontsize": 9.5,
    })


def load_eval(run: str) -> dict:
    return json.loads((RES / run / "eval_tmlr_fine.json").read_text(encoding="utf-8"))["calibration"]["raw"]["conditions"]


def gap(run: str, cond: str, key: str) -> float:
    return load_eval(run)[cond]["gaps"][key]["gap_pp"]


def save(fig, name: str):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote docs/" + name)


# ------------------------------------------------------------------ 1. the idea

def fig_idea():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax in (a, b):
        ax.set_axis_off()
        ax.set_aspect("equal")
    # (a) centre + 8 members
    a.set_xlim(-1.45, 1.45)
    a.set_ylim(-1.62, 1.45)
    a.set_title("结构：一个中心 + 8 个成员（像章鱼的脑和 8 条腕）", loc="left")
    a.add_patch(Circle((0, 0), 0.34, facecolor="#f4f4f4", edgecolor=INK2, lw=1.2))
    a.text(0, 0.03, "中心", ha="center", va="center", fontsize=11, fontweight="bold")
    a.text(0, -0.15, "汇总 · 决定何时停", ha="center", va="center", fontsize=7.5, color=INK2)
    awake, bad = {0, 2, 5}, {2}
    for i in range(8):
        ang = np.pi / 2 - i * 2 * np.pi / 8
        x, y = 1.05 * np.cos(ang), 1.05 * np.sin(ang)
        is_awake, is_bad = i in awake, i in bad
        ec = RED if is_bad else (BLUE if is_awake else AXIS)
        a.add_patch(Circle((x, y), 0.2, facecolor="white", edgecolor=ec, lw=2.2 if is_awake else 1.2,
                           linestyle="-" if is_awake else (0, (3, 2))))
        a.text(x, y, str(i + 1), ha="center", va="center", fontsize=10, color=INK if is_awake else INK2)
        if is_awake:
            a.add_patch(FancyArrowPatch((0.8 * x, 0.8 * y), (0.4 * x, 0.4 * y), arrowstyle="-|>", mutation_scale=11,
                                        color=RED if is_bad else BLUE, lw=1.4))
        if is_bad:
            a.text(x, y - 0.33, "坏了，但不报错", fontsize=8.5, color=INK, ha="center", va="top")
    a.text(-1.42, -1.58, "实线 = 已叫醒　虚线 = 还在休眠　红框 = 悄悄出错的成员", fontsize=8.5, color=INK2)

    # (b) two stopping rules
    b.set_xlim(0, 10)
    b.set_ylim(0, 7.6)
    b.set_title("每张图：先叫醒 3 个，不够再一个一个加（最多 8 个）", loc="left")

    def box(x, y, w, h, text, ec=AXIS, fc="white", bold=False, size=9.5):
        b.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", facecolor=fc, edgecolor=ec, lw=1.4))
        b.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal")

    def arrow(p, q, color=INK2):
        b.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.2))

    box(3.2, 6.35, 3.6, 0.9, "叫醒 3 个成员，各自给出答案", bold=True)
    box(0.2, 3.9, 4.3, 1.5, "规则 A：平均把握够了就停\n（醒着的成员概率平均，\n最高的一类超过阈值）", ec=ORANGE)
    box(5.5, 3.9, 4.3, 1.5, "规则 B：两个答案相同就停\n（至少两个成员说的是同一类）", ec=BLUE)
    arrow((4.4, 6.3), (2.4, 5.45))
    arrow((5.6, 6.3), (7.6, 5.45))
    box(0.2, 1.75, 2.0, 1.25, "是：停下\n交出答案", size=9)
    box(2.5, 1.75, 2.0, 1.25, "否：再叫醒\n1 个", size=9)
    box(5.5, 1.75, 2.0, 1.25, "是：停下\n交出答案", size=9)
    box(7.8, 1.75, 2.0, 1.25, "否：再叫醒\n1 个", size=9)
    for x0, x1 in ((1.6, 1.2), (3.1, 3.5), (6.9, 6.5), (8.4, 8.8)):
        arrow((x0, 3.85), (x1, 3.05))
    b.text(0.2, 0.75, "比较方式：两条规则调到「平均叫醒的成员数」相同（3.5 到 5 个），再比准确率。", fontsize=8.8, color=INK2)
    b.text(0.2, 0.2, "坏成员若照常显得有把握，规则 A 容易被它一个人带偏而提前停下。", fontsize=8.8, color=INK2)
    save(fig, "fig1_idea.png")


# ------------------------------------------------------------------ 2. the main result

def fig_main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.35]})
    # (a) accuracy against cost, CIFAR-100 ResNet-18 bank, mean of 3 seeds
    runs = BANKS["CIFAR-100\n8 个 ResNet-18"]
    xs = [3.5, 4.0, 4.5, 5.0]

    def mean_curve(cond, rule):
        return 100 * np.mean([load_eval(r)[cond]["rules"][rule]["acc_at_xs"] for r in runs], axis=0)

    for cond, ls, tag in (("clean", (0, (4, 3)), "没有坏成员"), ("f6_perm_m3", "-", "3 个坏成员")):
        for rule, color, name in (("S2D2", BLUE, "B 两个相同就停"), ("S1D1", ORANGE, "A 平均把握够了就停")):
            ys = mean_curve(cond, rule)
            a.plot(xs, ys, color=color, lw=2, ls=ls, marker="o", ms=5, label=f"{name}（{tag}）")
    a.set_xticks(xs)
    a.set_xlabel("平均每张图叫醒的成员数")
    a.set_ylabel("准确率（%）")
    a.set_title("同样的成本：CIFAR-100、8 个 ResNet-18", loc="left")
    a.legend(loc="lower right", fontsize=8.3)

    # (b) effect of changing only the stopping rule, f6_perm with 3 of 8 members faulty
    labels = list(BANKS)
    width = 0.36
    for j, (key, color, name) in enumerate((("S2D2-S1D2", BLUE, "表决都用投票"), ("S2D1-S1D1", ORANGE, "表决都用平均"))):
        for i, lab in enumerate(labels):
            vals = [gap(r, "f6_perm_m3", key) for r in BANKS[lab]]
            x = i + (j - 0.5) * width
            b.bar(x, np.mean(vals), width * 0.92, color=color, label=name if i == 0 else None, zorder=2)
            if len(vals) > 1:
                b.scatter([x] * len(vals), vals, s=12, color=INK, zorder=3, label="每个种子" if (i == 0 and j == 0) else None)
            b.text(x, np.mean(vals) + 0.25, f"+{np.mean(vals):.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    b.axhline(0, color=AXIS, lw=1)
    b.set_xticks(range(len(labels)), labels, fontsize=8.8)
    b.set_ylabel("准确率提高（百分点）")
    b.set_title("只把停止规则从 A 换成 B：3/8 个成员给出「把握正常的错答案」", loc="left")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.5)
    b.set_ylim(0, 8.2)
    b.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=3)
    save(fig, "fig2_main_result.png")


# ------------------------------------------------------------------ 3. where it holds and where it fails

def fig_map():
    rows = [("clean", "没有坏成员")] + [(f"{f}_m3", name) for f, name in FAMILIES.items()]
    cols = list(BANKS)
    m = np.array([[np.mean([gap(r, cond, "S2D2-S1D1") for r in BANKS[c]]) for c in cols] for cond, _ in rows])
    lim = np.ceil(np.abs(m).max())
    cmap = LinearSegmentedColormap.from_list("div", [RED, GRAY, BLUE])
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.imshow(m, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=10.5,
                    color="white" if abs(v) > 0.55 * lim else INK, fontweight="bold" if abs(v) >= 2 else "normal")
    ax.set_xticks(range(len(cols)), cols, fontsize=9)
    ax.set_yticks(range(len(rows)), [name for _, name in rows], fontsize=9.5)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.set_title("规则 B 减规则 A 的准确率（百分点），8 个成员里 3 个坏\n蓝 = 两个相同就停更好　红 = 平均把握更好　同样的平均叫醒数",
                 loc="left", fontsize=10.5, pad=34)
    save(fig, "fig3_where_it_holds.png")
    return rows, cols, m


# ------------------------------------------------------------------ 4. reputation table

def rep_cifar(bank: str, exp: str, key: str) -> dict:
    vals = {"none": [], "table": [], "oracle": []}
    for s in range(3):
        d = json.loads((RES / f"tmlr_rep_{bank}_s{s}.json").read_text(encoding="utf-8"))
        r = next(iter(d.values()))[exp][key]
        vals["none"].append(r["none_mean"])
        vals["table"].append(r["table_mean"]["acc"])
        vals["oracle"].append(r["oracle"])
    return {k: float(np.mean(v)) for k, v in vals.items()}


def fig_reputation():
    imn = json.loads((RES / "tmlr_rep_imnet.json").read_text(encoding="utf-8"))

    def imnet(bank):
        r = imn[bank]["f3_sat_m3"]
        return {"none": r["none_mean"], "table": r["table"]["acc"], "oracle": r["oracle"]}

    rows = [
        ("CIFAR-100 小模块 · 坏的各说各的", rep_cifar("weak", "R2", "k3_m3")),
        ("CIFAR-100 ResNet-18 · 坏的各说各的", rep_cifar("strong", "R2", "k3_m3")),
        ("ImageNetV2 较弱模型 · 坏的各说各的", imnet("weak")),
        ("ImageNetV2 较强模型 · 坏的各说各的", imnet("strong")),
        ("CIFAR-100 小模块 · 坏的串通成同一答案", rep_cifar("weak", "R3", "k3_m3")),
        ("CIFAR-100 ResNet-18 · 坏的串通成同一答案", rep_cifar("strong", "R3", "k3_m3")),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    for i, (name, v) in enumerate(rows):
        y = len(rows) - 1 - i
        a.plot([v["none"], v["oracle"]], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        a.scatter(v["none"], y, s=60, color=AXIS, zorder=3, label="不用信誉表" if i == 0 else None)
        a.scatter(v["oracle"], y, s=70, facecolor="white", edgecolor=INK, lw=1.5, zorder=3, label="事先知道谁坏了（上限）" if i == 0 else None)
        a.scatter(v["table"], y, s=60, color=BLUE, zorder=4, label="用信誉表" if i == 0 else None)
    a.axhline(1.5, color=AXIS, lw=0.8, ls=(0, (2, 2)))
    a.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=8.8)
    a.set_xlabel("准确率（%）")
    a.set_title("信誉表：8 个里 3 个持续出错，每张图问 3 个", loc="left")
    a.legend(loc="lower left", bbox_to_anchor=(0.0, -0.36), ncol=3, fontsize=8.5)
    a.grid(axis="y", visible=False)

    # (b) how many faulty members the table survives, CIFAR-100 ResNet-18
    ms = list(range(1, 8))
    curves = {k: [] for k in ("none", "table", "oracle")}
    for mm in ms:
        v = rep_cifar("strong", "R2", f"k3_m{mm}")
        for k in curves:
            curves[k].append(v[k])
    b.plot(ms, curves["oracle"], color=INK, lw=2, marker="o", ms=5, mfc="white", label="事先知道谁坏了")
    b.plot(ms, curves["table"], color=BLUE, lw=2, marker="o", ms=5, label="用信誉表")
    b.plot(ms, curves["none"], color=AXIS, lw=2, marker="o", ms=5, label="不用信誉表")
    b.axvspan(3.5, 7.5, color="#f6f6f6", zorder=0)
    b.text(3.65, 20, "坏成员到一半以上：\n信誉表失效", fontsize=8.8, color=INK2)
    b.set_xticks(ms)
    b.set_xlabel("8 个成员里坏了几个")
    b.set_ylabel("准确率（%）")
    b.set_title("坏成员越来越多：CIFAR-100、8 个 ResNet-18", loc="left")
    b.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout(w_pad=3)
    save(fig, "fig4_reputation.png")


if __name__ == "__main__":
    style()
    fig_idea()
    fig_main()
    rows, cols, m = fig_map()
    for (cond, name), vals in zip(rows, m):
        print(f"{name:20s}", " ".join(f"{v:+6.2f}" for v in vals))
    fig_reputation()
