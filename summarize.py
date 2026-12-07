"""Markdown tables for report/pilot.md, from each run's metrics.json, locate.json and eval.json.

    python summarize.py --runs results/pilot_L20_s0 results/pilot_L16_s0 > report/pilot_tables.md
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

from plots import CALIB, cond_label


def fmt_gap(g: dict) -> str:
    return f"{g['gap_pp']:+.1f} [{g['lo_pp']:+.1f}, {g['hi_pp']:+.1f}]"


def call_of(gap: float) -> str:
    return "硬投票占优" if gap >= 1 else "均值置信度占优" if gap <= -1 else "接近"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    out = io.StringIO()
    w = lambda s="": print(s, file=out)

    for run in map(Path, args.runs):
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        loc = json.loads((run / "locate.json").read_text(encoding="utf-8"))
        ev = json.loads((run / "eval.json").read_text(encoding="utf-8"))
        L = cfg["layout"]
        w(f"## 视野边长 {L}（`{run.as_posix()}`）")
        w()
        w(f"- 每个方向 {cfg['params_per_direction']:,} 个参数，{cfg['macs_per_direction'] / 1e6:.1f} M 次乘加。")
        w(f"- 训练 {cfg['epochs']} 个 epoch，共 {met['seconds_total'] / 60:.1f} 分钟，峰值显存 {met['peak_memory_mib']} MiB。")
        w(f"- 验证集：单方向精度 {met['val']['acc_single_mean']:.4f}"
          f"（各方向 {', '.join(f'{a:.3f}' for a in met['val']['acc_per_direction'])}），"
          f"8 个方向等权平均 {met['val']['acc_all8_mean_prob']:.4f}。")
        w()

        w("### 定位（验证集）")
        w()
        w("| 输出 | 单模块精度 | 8 个平均的精度 | 平均最大概率 | ECE | 两个正常模块选同一类 | 两个都错且选同一类 | 各方向温度 |")
        w("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for calib, block in loc["calibration"].items():
            h = block["honest"]
            w(f"| {CALIB[calib]} | {h['acc_single']:.3f} | {h['acc_all8']:.3f} | {h['conf']:.3f} | {h['ece']:.3f} | "
              f"{h['pair_same_class_rate']:.3f} | {h['pair_both_wrong_same_class']:.3f} | "
              f"{', '.join(f'{t:.2f}' for t in block['temperatures'])} |")
        w()
        w("故障模块（原始输出 / 温度缩放后）：")
        w()
        w("| 条件 | 波及方向数 | 故障模块精度 | 故障模块平均最大概率 | 同类率 |")
        w("| --- | --- | --- | --- | --- |")
        raw_rows = loc["calibration"]["raw"]["conditions"]
        temp_rows = {r["name"]: r for r in loc["calibration"]["temp"]["conditions"]}
        for r in raw_rows:
            if r["name"] == "clean" or (r["family"] != "f5" and r["m"] != 1):
                continue
            f, ft = r["faulty"], temp_rows[r["name"]]["faulty"]
            label = cond_label(r["name"], r["m"]).replace("，1 个模块", "")
            m = "1 到 3（随机选）" if r["family"] != "f5" else f"{r['m']:.2f}"
            w(f"| {label} | {m} | {f['acc']:.3f} / {ft['acc']:.3f} | {f['conf']:.3f} / {ft['conf']:.3f} | "
              f"{f['same_class_rate']:.3f} / {ft['same_class_rate']:.3f} |")
        w()

        for calib in ("raw", "temp"):
            block = ev["calibration"][calib]
            s5 = block["s5_headline"]
            toy = {r["name"]: r for r in loc["calibration"][calib]["conditions"]}
            w(f"### 测试集结果：{CALIB[calib]}")
            w()
            clean = block["conditions"]["clean"]
            o = clean["oracle"]
            w(f"- 无故障：8 个全唤醒的精度 {100 * clean['acc_all8_D1']:.2f}%（均值表决）/ {100 * clean['acc_all8_D2']:.2f}%（投票表决）。")
            w(f"- 稳定性上界：平均唤醒 {o['stability']['cost']:.2f} 个即可得到与 8 个相同的答案（精度 {100 * o['stability']['acc']:.2f}%）。"
              f"正确性上界：平均唤醒 {o['correct']['cost']:.2f} 个，精度 {100 * o['correct']['acc']:.2f}%。")
            g = clean["gap_to_stability_pp"]
            w(f"- 在稳定性上界的那个平均唤醒数上，各信号离上界的差距（百分点）：均值置信度 {g['S1D1']:.2f}，硬投票 {g['S2D2']:.2f}，"
              f"分歧度 {g['S3D1']:.2f}，学习型 {g[s5]:.2f}。")
            w(f"- 学习型规则的表决方式在验证集上选定为 {s5}（验证集得分 {block['s5_val_score']}）。")
            w()
            w("精度差的单位是百分点，口径是平均唤醒 3.5、4、4.5、5 个模块四处的平均；方括号里是自助法 95% 置信区间。")
            w()
            w("| 条件 | 8 个全开（均值 / 投票） | 硬投票 − 均值置信度 | 合成模型预判 | 预判方向 | 学习型 − 均值置信度 | 学习型 − 硬投票 | 学习型 − 两者中较好的 |")
            w("| --- | --- | --- | --- | --- | --- | --- | --- |")
            hits = total = 0
            for name, c in block["conditions"].items():
                gaps = c["gaps"]
                actual = gaps["S2D2-S1D1"]["gap_pp"]
                t = toy[name]
                same = call_of(actual) == t["toy_call"]
                unreliable = bool(t.get("note"))
                if not unreliable:
                    total += 1
                    hits += same
                verdict = ("对" if same else "错") + ("（预判时已标注不可靠）" if unreliable else "")
                w(f"| {cond_label(name, c['m'])} | {100 * c['acc_all8_D1']:.1f} / {100 * c['acc_all8_D2']:.1f} | "
                  f"{fmt_gap(gaps['S2D2-S1D1'])} | {t['toy_gap_pp']:+.1f}（{t['toy_call']}） | {verdict} | "
                  f"{fmt_gap(gaps[s5 + '-S1D1'])} | {fmt_gap(gaps[s5 + '-S2D2'])} | {fmt_gap(gaps[s5 + '-best_single'])} |")
            w()
            w(f"合成模型的方向预判（不含预判时已标注不可靠的条件）：{hits} / {total} 对。")
            w()
            w("拆开何时停与怎么表决（硬投票 − 均值置信度的差值来自哪一部分）：")
            w()
            w("| 条件 | 只换表决（S1D2 − S1D1） | 只换停止信号（S2D1 − S1D1） | 两者都换（S2D2 − S1D1） | 分歧度 − 均值置信度 | 乘积融合 − 均值置信度 |")
            w("| --- | --- | --- | --- | --- | --- |")
            for name, c in block["conditions"].items():
                gaps = c["gaps"]
                w(f"| {cond_label(name, c['m'])} | {fmt_gap(gaps['S1D2-S1D1'])} | {fmt_gap(gaps['S2D1-S1D1'])} | "
                  f"{fmt_gap(gaps['S2D2-S1D1'])} | {fmt_gap(gaps['S3D1-S1D1'])} | {fmt_gap(gaps['S4-S1D1'])} |")
            w()

    sys.stdout.buffer.write(out.getvalue().encode("utf-8"))


if __name__ == "__main__":
    main()
