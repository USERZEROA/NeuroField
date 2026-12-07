"""Print every number quoted in report/tmlr_hw.md from results/hw_census.json and results/hw_transient.json.

    python hw_digest.py            # no GPU needed
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

CATS = ("harmless", "detectable", "silent")
NAMES = {"bf16": "float32 storage / bf16 compute (existing)", "fp32": "float32 / float32", "fp32_ranger": "float32 / float32 + range restriction",
         "fp16": "float16 / float16", "int8": "int8 weights / float32"}


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


def corr(a, c):
    if len(a) < 3:
        return float("nan")
    ma, mc = st.mean(a), st.mean(c)
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mc) ** 2 for y in c)) ** 0.5
    return sum((x - ma) * (y - mc) for x, y in zip(a, c)) / den if den else float("nan")


def sgn(v):
    return 1 if v > 0 else -1


def census(hw):
    print("== E4. census per condition ==")
    for cond, blk in hw["conditions"].items():
        line = f"[{cond}] {NAMES[cond]}; bits per module {blk['bits_per_module']}"
        if "clean" in blk:
            single = [st.mean(c["acc"]) for c in blk["clean"].values()]
            all8 = [c["acc_all8"] for c in blk["clean"].values()]
            line += f"; fault-free single {[round(100 * v, 2) for v in single]} mean {100 * st.mean(single):.2f}, all-8 {[round(100 * v, 2) for v in all8]} mean {100 * st.mean(all8):.2f}"
        print(line)
        tot = {c: 0 for c in CATS} | {"total": 0}
        for ber, e in blk["summary"].items():
            t = e["total"]
            for c in CATS:
                tot[c] += e[c]
            tot["total"] += t
            extra = ""
            if "silent_conf_median" in e:
                extra = (f" | silent: accuracy median {e['silent_acc_median']:.2f}, mean max-prob median {e['silent_conf_median']:.2f}, "
                         f"> 0.5: {e['silent_conf_over_half']}/{e['silent']}, > 0.9: {e['silent_conf_over_09']}/{e['silent']}")
            print(f"   ber {ber} (~{e['flips_per_module']:.1f} flips/module): harmless {e['harmless']} ({pct(e['harmless'], t)}), "
                  f"detectable {e['detectable']} ({pct(e['detectable'], t)}), silent {e['silent']} ({pct(e['silent'], t)}) of {t}; "
                  f"silent with drop >= 2: {e['silent_drop2']}, >= 10: {e['silent_drop10']}{extra}")
        t = tot["total"]
        print(f"   all rates: harmless {tot['harmless']} ({pct(tot['harmless'], t)}), detectable {tot['detectable']} ({pct(tot['detectable'], t)}), "
              f"silent {tot['silent']} ({pct(tot['silent'], t)}) of {t}")


def share_diff(hw, a, b):
    print(f"== shares: {a} against {b} (percentage points, same bit error rates) ==")
    worst = 0.0
    for ber, ea in hw["conditions"][a]["summary"].items():
        eb = hw["conditions"][b]["summary"].get(ber)
        if not eb:
            continue
        d = {c: 100 * ea[c] / ea["total"] - 100 * eb[c] / eb["total"] for c in CATS}
        worst = max(worst, max(abs(v) for v in d.values()))
        print(f"   ber {ber}: " + ", ".join(f"{c} {100 * ea[c] / ea['total']:.0f}% vs {100 * eb[c] / eb['total']:.0f}% ({d[c]:+.0f})" for c in CATS))
    print(f"   largest difference {worst:.1f} points")


def transitions(hw):
    for name, t in hw["transitions"].items():
        print(f"== paired transitions {name} (rows: before, columns: after) ==")
        for x in CATS:
            row = t["all"][x]
            print(f"   {x:10s} -> " + ", ".join(f"{z} {row[z]}" for z in CATS) + f"   (of {sum(row.values())})")
        for ber, tb in t["by_ber"].items():
            print(f"      ber {ber}: " + "; ".join(f"{x}->" + "/".join(str(tb[x][z]) for z in CATS) for x in CATS))
    if hw.get("protected_accuracy"):
        print("   accuracy change of protected instances with finite output, by category before protection:", json.dumps(hw["protected_accuracy"]))


def ranger_detail(seeds):
    rows = []
    for s in seeds:
        f = Path(f"results/pilot_L20_s{s}/hw_part_fp32.json")
        if f.exists():
            p = json.loads(f.read_text(encoding="utf-8"))
            rows += [i for i in p["instances"] if i["cond"] == "fp32_ranger"]
            c = p["clean"]
            print(f"   seed {s} fault-free: single {100 * st.mean(c['fp32']['acc']):.2f} -> {100 * st.mean(c['fp32_ranger']['acc']):.2f} with restriction; "
                  f"all-8 {100 * c['fp32']['acc_all8']:.2f} -> {100 * c['fp32_ranger']['acc_all8']:.2f}")
    if rows:
        print(f"   protected instances {len(rows)}: with any non-finite output {sum(i['nonfinite'] > 0 for i in rows)}, "
              f"with >= 1% non-finite {sum(i['nonfinite'] >= 0.01 for i in rows)}, mean non-finite share {100 * st.mean(i['nonfinite'] for i in rows):.2f}%")


def silent(hw):
    print("== voting rules on silent instances (one persistently faulty module, the other seven healthy) ==")
    for cond in NAMES:
        inst = [i for i in hw["silent"] if i["cond"] == cond]
        if not inst:
            print(f"[{cond}] no silent instances scored")
            continue
        g = [i["sv"]["gap_pp"] for i in inst]
        toy = [i["toy"] for i in inst]
        conf = [i["conf"] for i in inst]
        sig = [i for i in inst if i["sv"]["lo_pp"] > 0 or i["sv"]["hi_pp"] < 0]
        print(f"[{cond}] n {len(inst)}; module accuracy median {st.median(i['acc'] for i in inst):.2f}; mean max-prob median {st.median(conf):.2f}, "
              f"< 0.5: {sum(c < 0.5 for c in conf)}, > 0.5: {sum(c > 0.5 for c in conf)}, > 0.9: {sum(c > 0.9 for c in conf)}")
        print(f"   measured gap: mean {st.mean(g):+.2f}, median {st.median(g):+.2f}, min {min(g):+.2f}, max {max(g):+.2f}; vote significantly better {sum(i['sv']['lo_pp'] > 0 for i in inst)}, "
              f"confidence significantly better {sum(i['sv']['hi_pp'] < 0 for i in inst)}, neither {len(inst) - len(sig)}; vote better by 5+: {sum(v >= 5 for v in g)}; |gap| < 1: {sum(abs(v) < 1 for v in g)}")
        print(f"   direction, all: V0 {sum(sgn(a) == sgn(b) for a, b in zip(toy, g))}/{len(inst)}, H {sum(i['h_sign'] == sgn(i['sv']['gap_pp']) for i in inst)}/{len(inst)}, "
              f"always 'confidence' {sum(v < 0 for v in g)}/{len(inst)}, always 'vote' {sum(v > 0 for v in g)}/{len(inst)}")
        if sig:
            print(f"   direction, significant only ({len(sig)}): V0 {sum(sgn(i['toy']) == sgn(i['sv']['gap_pp']) for i in sig)}, "
                  f"H {sum(i['h_sign'] == sgn(i['sv']['gap_pp']) for i in sig)}, always 'confidence' {sum(i['sv']['gap_pp'] < 0 for i in sig)}, always 'vote' {sum(i['sv']['gap_pp'] > 0 for i in sig)}")
        print(f"   magnitude: V0 mean absolute error {st.mean(abs(a - b) for a, b in zip(toy, g)):.2f}, predicting 0: {st.mean(abs(b) for b in g):.2f}, correlation {corr(toy, g):.2f}")
        for ber in sorted({i["ber"] for i in inst}, key=float):
            sub = [i for i in inst if i["ber"] == ber]
            print(f"      ber {ber}: n {len(sub)}, mean max-prob median {st.median(i['conf'] for i in sub):.2f}, > 0.5: {sum(i['conf'] > 0.5 for i in sub)}, "
                  f"mean gap {st.mean(i['sv']['gap_pp'] for i in sub):+.2f}, mean V0 {st.mean(i['toy'] for i in sub):+.2f}")


def attrib(hw):
    if not hw["attrib"]:
        return
    print("== A7. attribution: exactly 4 flips per module ==")
    for name, e in hw["attrib"].items():
        t = e["total"]
        print(f"   {name:18s} harmless {e['harmless']} ({pct(e['harmless'], t)}), detectable {e['detectable']} ({pct(e['detectable'], t)}), "
              f"silent {e['silent']} ({pct(e['silent'], t)}) of {t}; mean non-finite share {100 * e['nonfinite_mean']:.1f}%")


def transient():
    f = Path("results/hw_transient.json")
    if not f.exists():
        print("== S1. transient faults: no result file ==")
        return
    tr = json.loads(f.read_text(encoding="utf-8"))
    print(f"== S1. transient faults (seeds {tr['seeds']}, {tr['draws']} draws each; mean over seeds) ==")
    m = tr["mean"]
    ref = m["fault_free"]
    print(f"   fault-free: k=3 mean {100 * ref['k3']['mean']:.2f} vote {100 * ref['k3']['vote']:.2f}; k=8 mean {100 * ref['k8']['mean']:.2f} vote {100 * ref['k8']['vote']:.2f}; "
          f"adaptive gap {ref['adaptive']['gap_pp']:+.2f}")
    for nf in tr["flips"]:
        e = m[str(nf)]
        per_seed = [tr["per_seed"][str(s)][str(nf)] for s in tr["seeds"]]
        print(f"   {nf} flips per image: non-finite {100 * e['nonfinite']:.2f}%, answer changed with finite output {100 * e['changed_finite']:.2f}%, "
              f"either {100 * e['changed_or_nonfinite']:.2f}% (per seed {[round(100 * p['changed_or_nonfinite'], 2) for p in per_seed]}); "
              f"module accuracy {100 * e['module_acc_clean']:.2f} -> {100 * e['module_acc_fault_finite']:.2f} (finite outputs); "
              f"changed finite answers: mean max-prob {e['conf_changed_finite']:.2f}, share above 0.9: {100 * e['conf_over_09_among_changed_finite']:.0f}%")
        for k in (3, 8):
            r, q = e[f"k{k}"], ref[f"k{k}"]
            print(f"      k={k}: mean {100 * r['mean']:.2f} ({100 * (r['mean'] - q['mean']):+.2f}), vote {100 * r['vote']:.2f} ({100 * (r['vote'] - q['vote']):+.2f}), "
                  f"vote - mean {100 * (r['vote'] - r['mean']):+.2f} (fault-free {100 * (q['vote'] - q['mean']):+.2f}); with non-finite check: mean {100 * r['mean_checked']:.2f}, "
                  f"vote {100 * r['vote_checked']:.2f}, vote - mean {100 * (r['vote_checked'] - r['mean_checked']):+.2f}")
        a = e["adaptive"]
        print(f"      adaptive: vote - confidence {a['gap_pp']:+.2f} [{a['lo_pp']:+.2f}, {a['hi_pp']:+.2f}] (mean of per-seed intervals); rule accuracies {100 * a['acc_mean_rule']:.2f} / {100 * a['acc_vote_rule']:.2f}")
        if "by_bit_group" in e:
            print(f"      chosen value was exactly 0 in {100 * e['value_was_zero']:.0f}% of flips; changed-or-non-finite: {100 * e['changed_or_nonfinite_if_zero']:.2f}% if zero, "
                  f"{100 * e['changed_or_nonfinite_if_nonzero']:.2f}% if not")
            for g, b in e["by_bit_group"].items():
                print(f"         bits {g:10s}: changed or non-finite {100 * b['changed_or_nonfinite']:.2f}%, non-finite {100 * b['nonfinite']:.2f}%")
        print(f"      healthy modules: largest output difference to the fault-free run {e['healthy_modules_max_abs_diff']:.1e}")


def main():
    f = Path("results/hw_census.json")
    if f.exists():
        hw = json.loads(f.read_text(encoding="utf-8"))
        print("seeds", hw["seeds"])
        census(hw)
        if "fp32" in hw["conditions"]:
            share_diff(hw, "fp32", "bf16")
        if "fp16" in hw["conditions"]:
            share_diff(hw, "fp16", "bf16")
            if "fp32" in hw["conditions"]:
                share_diff(hw, "fp16", "fp32")
        transitions(hw)
        ranger_detail(hw["seeds"])
        silent(hw)
        attrib(hw)
    else:
        print("results/hw_census.json not found")
    transient()


if __name__ == "__main__":
    main()
