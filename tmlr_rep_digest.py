"""Print the reputation-table study (rep_ablate.py) as means over seeds.

    python tmlr_rep_digest.py results/tmlr_rep_weak_s0.json results/tmlr_rep_weak_s1.json results/tmlr_rep_weak_s2.json
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path


def load(paths):
    runs = []
    for p in paths:
        runs.extend(json.loads(Path(p).read_text(encoding="utf-8")).values())
    return runs


def avg(runs, *keys):
    vals = []
    for r in runs:
        v = r
        for k in keys:
            v = v[k]
        vals.append(v)
    return st.mean(vals)


def main():
    runs = load(sys.argv[1:])
    print(f"{len(runs)} run(s)")

    print("\n== R1 sensitivity (3 faulty nodes, 3 asked): accuracy / faulty caught / honest excluded")
    for fam in runs[0]["R1"]:
        rf = {k: avg(runs, "R1", fam, "refs", k) for k in ("none_mean", "none_vote", "oracle")}
        print(f" {fam}: no table {rf['none_mean']:.1f} (mean) {rf['none_vote']:.1f} (vote), known {rf['oracle']:.1f}")
        for name in ("eta", "theta", "probe", "batch"):
            cells = []
            for v in runs[0]["R1"][fam][name]:
                cells.append(f"{v}: {avg(runs, 'R1', fam, name, v, 'acc'):.1f}/{avg(runs, 'R1', fam, name, v, 'caught_faulty'):.1f}/{avg(runs, 'R1', fam, name, v, 'caught_honest'):.2f}")
            print(f"   {name:6s} " + "   ".join(cells))

    for tag, title in (("R2", "scattered wrong answers"), ("R3", "all faulty nodes point at the same wrong class")):
        print(f"\n== {tag} number of faulty nodes, output saturation, {title}")
        print("   k  m | none mean  none vote | table (caught faulty / honest) | known | gap to known")
        for key in runs[0][tag]:
            a = lambda *ks: avg(runs, tag, key, *ks)
            k, m = key.split("_")
            print(f"   {k[1:]}  {m[1:]} | {a('none_mean'):9.1f} {a('none_vote'):10.1f} | {a('table_mean', 'acc'):5.1f} ({a('table_mean', 'caught_faulty'):.1f} / {a('table_mean', 'caught_honest'):.2f})"
                  f"            | {a('oracle'):5.1f} | {a('oracle') - a('table_mean', 'acc'):+5.1f}")

    print("\n== R4 smaller banks (n members, k asked, m persistently saturated)")
    for key in runs[0]["R4"]:
        a = lambda f: avg(runs, "R4", key, f)
        print(f"   {key}: none {a('none_mean'):.1f}/{a('none_vote'):.1f}  table {a('table'):.1f}  known {a('oracle'):.1f}  caught {a('caught_faulty'):.2f}  honest excluded {a('caught_honest'):.2f}")

    print("\n== R6 no faults, class-sorted stream")
    for key in runs[0]["R6"]:
        print(f"   {key}: " + "  ".join(f"{f} {avg(runs, 'R6', key, f):.2f}" for f in runs[0]["R6"][key]))

    print("\n== A4 ablation (3 asked unless stated): accuracy / faulty caught / honest excluded")
    variants = [v for v in runs[0]["A4"]["f3_sat_m3"] if v != "refs"]
    conds = list(runs[0]["A4"])
    print("   " + " " * 22 + " ".join(f"{c[:16]:>18s}" for c in conds))
    print("   " + f"{'no table (mean/vote)':22s}" + " ".join(f"{avg(runs, 'A4', c, 'refs', 'none_mean'):9.1f}/{avg(runs, 'A4', c, 'refs', 'none_vote'):<8.1f}" for c in conds))
    print("   " + f"{'known faulty':22s}" + " ".join(f"{avg(runs, 'A4', c, 'refs', 'oracle'):18.1f}" for c in conds))
    for v in variants:
        print("   " + f"{v:22s}" + " ".join(f"{avg(runs, 'A4', c, v, 'acc'):8.1f}/{avg(runs, 'A4', c, v, 'caught_faulty'):.1f}/{avg(runs, 'A4', c, v, 'caught_honest'):<5.2f}" for c in conds))

    print("\n== S3 intermittent faults (3 asked): harm = known - better rule without table; recovered share (strict)")
    keys = list(runs[0]["S3"])
    for fam in ("f3_sat", "f4_weight", "f2_noise", "f1_zero"):
        for combo in sorted({k.rsplit("_b", 1)[0] for k in keys if k.startswith(fam)}):
            cells = []
            for burst in (1, 20, 200, 2000):
                key = f"{combo}_b{burst}"
                cells.append(f"b{burst}: harm {avg(runs, 'S3', key, 'harm'):4.1f} rec {100 * avg(runs, 'S3', key, 'recovered_strict'):4.0f}%")
            print(f"   {combo:28s} " + "   ".join(cells))

    print("\n== B6 Dawid-Skene against the table, persistent faults")
    for key in runs[0]["B6"]:
        a = lambda f: avg(runs, "B6", key, f)
        print(f"   {key:18s} none {a('none_mean'):5.1f}/{a('none_vote'):5.1f}  table {a('table_mean'):5.1f} (vote {a('table_vote'):5.1f})  Dawid-Skene {a('dawid_skene'):5.1f}  known {a('oracle'):5.1f}")


if __name__ == "__main__":
    main()
