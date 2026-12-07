"""Print every number quoted in report/robust.md from results/robust.json.

    python robust_digest.py
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

R1_CONDS = ["clean"] + [f"{f}_m{m}" for f in ("f2_noise", "f3_sat", "f4_weight") for m in (1, 2, 3)] + ["f1_zero_m2", "f1_zero_m3"]


def fmt(v, d=1):
    return f"{v:+.{d}f}"


def main():
    rb = json.loads(Path("results/robust.json").read_text(encoding="utf-8"))
    seeds = [str(s) for s in rb["seeds"]]
    print("seeds", seeds)

    print("\n== A. seeds ==")
    for calib in ("raw", "temp"):
        a = rb["A"][calib]
        print(f"[{calib}] all-8 clean: {[round(100 * a['clean_all8'][s], 1) for s in seeds]}  toy hits: {[a['toy_hits'][s] for s in seeds]}  S5: {[a['s5_headline'][s] for s in seeds]}")
        ok_sign = ok_sd = 0
        for name in R1_CONDS:
            r = a["conditions"][name]
            ok_sign += r["same_sign"]
            ok_sd += r["sv_sd"] <= 1.5
        sds = [a["conditions"][n]["sv_sd"] for n in R1_CONDS]
        print(f"   R1 conditions ({len(R1_CONDS)}): same sign {ok_sign}, sd <= 1.5 {ok_sd}, max sd {max(sds):.2f}, median sd {st.median(sds):.2f}")
        flips = [n for n, r in a["conditions"].items() if not r["same_sign"]]
        print(f"   all 21: same sign {sum(r['same_sign'] for r in a['conditions'].values())}; sign differs in: {flips}")
        lb_ok = sum(r["lb_mean"] >= -0.5 for r in a["conditions"].values())
        lbs = [r["lb_mean"] for r in a["conditions"].values()]
        print(f"   learned - better single rule: mean of means {st.mean(lbs):+.2f}, worst {min(lbs):+.2f}, best {max(lbs):+.2f}; conditions with mean >= -0.5: {lb_ok}/21")
        for name, r in a["conditions"].items():
            print(f"   {name:22s} sv {[round(v, 1) for v in r['sv']]} mean {r['sv_mean']:+.2f} sd {r['sv_sd']:.2f} | ls {r['ls_mean']:+.2f} | lb {[round(v, 1) for v in r['lb']]} mean {r['lb_mean']:+.2f}")

    print("\n== B. bit flips ==")
    b = rb["B"]
    for ber, c in b["summary"].items():
        t = c["total"]
        print(f"   ber {ber} (~{c['flips_per_module']:.0f} flips): harmless {c['harmless']} ({100 * c['harmless'] / t:.0f}%), "
              f"detectable {c['detectable']} ({100 * c['detectable'] / t:.0f}%), silent {c['silent']} ({100 * c['silent'] / t:.0f}%) of {t}")
    tot = {k: sum(c[k] for c in b["summary"].values()) for k in ("harmless", "detectable", "silent", "total")}
    print("   all rates:", tot, f"silent share of damaged (detectable+silent): {100 * tot['silent'] / (tot['silent'] + tot['detectable']):.0f}%")
    inst = b["instances"]
    for s in rb["seeds"]:
        print(f"   seed {s}: {sum(1 for i in inst if i['seed'] == s)} silent instances")
    honest = 0.5
    loud = [i for i in inst if i["conf"] >= 0.5]
    quiet = [i for i in inst if i["conf"] < 0.5]
    print(f"   silent instances {len(inst)}: conf >= 0.5: {len(loud)}, conf >= 0.9: {sum(i['conf'] >= 0.9 for i in inst)}, conf < 0.5: {len(quiet)}, median conf {st.median(i['conf'] for i in inst):.2f}")
    hi = [i for i in inst if i["ber"] == "1e-5"]
    if hi:
        print(f"   R2 at 1e-5: {len(hi)} silent, mean conf {st.mean(i['conf'] for i in hi):.2f}, conf > 0.9: {sum(i['conf'] > 0.9 for i in hi)}")
    print(f"   vote better by 5+: {sum(i['sv']['gap_pp'] >= 5 for i in inst)}; vote significantly better: {sum(i['sv']['lo_pp'] > 0 for i in inst)}; "
          f"conf significantly better: {sum(i['sv']['hi_pp'] < 0 for i in inst)}; neither: {sum(i['sv']['lo_pp'] <= 0 <= i['sv']['hi_pp'] for i in inst)}")
    xs, ys = [i["toy"] for i in inst], [i["sv"]["gap_pp"] for i in inst]

    def corr(a, c):
        ma, mc = st.mean(a), st.mean(c)
        den = (sum((x - ma) ** 2 for x in a) * sum((y - mc) ** 2 for y in c)) ** 0.5
        return sum((x - ma) * (y - mc) for x, y in zip(a, c)) / den if den else float("nan")

    call = lambda g: "vote" if g >= 1 else "conf" if g <= -1 else "near"
    print(f"   toy vs measured: corr {corr(xs, ys):.2f}, MAE {st.mean(abs(x - y) for x, y in zip(xs, ys)):.2f}, same sign {sum((x > 0) == (y > 0) for x, y in zip(xs, ys))}/{len(inst)}, "
          f"same 3-way call {sum(call(x) == call(y) for x, y in zip(xs, ys))}/{len(inst)}")
    for label, grp in (("module accuracy < 20%", [i for i in inst if i["acc"] < 0.2]), ("module accuracy >= 20%", [i for i in inst if i["acc"] >= 0.2])):
        if len(grp) > 2:
            gx, gy = [i["toy"] for i in grp], [i["sv"]["gap_pp"] for i in grp]
            print(f"     {label}: n {len(grp)}, corr {corr(gx, gy):.2f}, MAE {st.mean(abs(x - y) for x, y in zip(gx, gy)):.2f}, mean toy {st.mean(gx):+.2f}, mean measured {st.mean(gy):+.2f}, "
                  f"same sign {sum((x > 0) == (y > 0) for x, y in zip(gx, gy))}/{len(grp)}")
    for key, name in (("ls", "learned - conf"), ("lv", "learned - vote"), ("lb", "learned - better")):
        v = [i[key]["gap_pp"] for i in inst]
        print(f"   {name}: mean {st.mean(v):+.2f}, min {min(v):+.2f}, max {max(v):+.2f}; >= -0.5: {sum(x >= -0.5 for x in v)}/{len(v)}; within +-2: {sum(abs(x) <= 2 for x in v)}/{len(v)}")
    for i in sorted(inst, key=lambda r: r["conf"]):
        print(f"     seed {i['seed']} {i['key']:10s} acc {i['acc']:.2f} conf {i['conf']:.2f} | toy {i['toy']:+5.1f} measured {i['sv']['gap_pp']:+5.1f} "
              f"[{i['sv']['lo_pp']:+.1f},{i['sv']['hi_pp']:+.1f}] | L-conf {i['ls']['gap_pp']:+5.1f} L-vote {i['lv']['gap_pp']:+5.1f} L-best {i['lb']['gap_pp']:+5.1f}")

    print("\n== C. reputation table ==")
    c = rb["C"]
    tags = list(c[seeds[0]].keys())
    for k in (3, 8):
        print(f" -- {k} asked (mean over seeds; table-mean range over seeds)")
        for tag in tags:
            rows = [c[s][tag] for s in seeds if tag in c[s]]
            g = lambda key, field="acc": [r[f"k{k}_{key}"][field] for r in rows if field in r[f"k{k}_{key}"]]
            tm = g("table_mean")
            line = (f"   {tag:20s} mean {100 * st.mean(g('none_mean')):5.1f} vote {100 * st.mean(g('none_vote')):5.1f} "
                    f"table {100 * st.mean(tm):5.1f} ({100 * min(tm):.1f}-{100 * max(tm):.1f}) tvote {100 * st.mean(g('table_vote')):5.1f} "
                    f"known {100 * st.mean(g('oracle_mean')):5.1f} asked {st.mean(g('table_mean', 'asked')):.2f}")
            cf, ch = g("table_mean", "caught_faulty"), g("table_mean", "caught_honest")
            if cf:
                line += f" caught {st.mean(cf):.2f} wrongly max {max(ch):.2f}"
            if f"k{k}_recovered" in rows[0]:
                line += (f" | loose {[round(100 * r[f'k{k}_recovered']) for r in rows]} mean {100 * st.mean(r[f'k{k}_recovered'] for r in rows):.0f}%"
                         f" strict {[round(100 * r[f'k{k}_recovered_strict']) for r in rows]} mean {100 * st.mean(r[f'k{k}_recovered_strict'] for r in rows):.0f}%")
            print(line)
        worst = max(st.mean([c[s][t][f"k{k}_oracle_mean"]["acc"] for s in seeds]) - st.mean([c[s][t][f"k{k}_table_mean"]["acc"] for s in seeds])
                    for t in tags if not t.startswith("intermittent") and t != "clean")
        print(f"   largest gap to known (persistent faults): {100 * worst:.1f} pp")
    print("   silent bit-flip instances per seed:", [c[s].get("bitflip_silent_m1", {}).get("instances") for s in seeds])


if __name__ == "__main__":
    main()
