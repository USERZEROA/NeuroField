"""Post hoc follow-up to R2/R3 (report/tmlr_plan.md): the table broke at 4 faulty nodes of 8 because its threshold is
relative to the MEDIAN reputation, which is itself a faulty node's value once half the nodes are faulty.
Variant: threshold relative to the BEST node's reputation. Not pre-registered.

    python rep_posthoc.py results/pilot_L20_s0 results/pilot_L20_s1 results/pilot_L20_s2
"""
import json, statistics as st, sys
from pathlib import Path
import torch
import rep_ablate as R

torch.set_num_threads(8)
out = {}
for run in sys.argv[1:]:
    data = R.load(Path(run))
    block = {}
    for fam in ("f3_sat", "f3c_sat", "f1_zero", "f2_noise"):
        for k in (3, 8):
            for m in range(1, 8):
                sets = R.all_sets(m)
                rf = R.refs(data, fam, sets, k)
                block[f"{fam}_k{k}_m{m}"] = {**rf, "median": R.table(data, fam, sets, k), "best": R.table(data, fam, sets, k, thresh="relative_max")}
    block["clean_k3"] = {"best": R.table(data, "f3_sat", torch.zeros(1, 8, dtype=torch.bool), 3, thresh="relative_max")}
    out[Path(run).name] = block
    print(Path(run).name, "done", flush=True)
Path("results/tmlr_rep_posthoc.json").write_text(json.dumps(out), encoding="utf-8")
runs = list(out.values())
a = lambda key, *ks: st.mean(__import__("functools").reduce(lambda v, k: v[k], ks, r[key]) for r in runs)
print("clean, 3 asked, threshold relative to best: acc %.1f, honest excluded %.2f" % (a("clean_k3", "best", "acc"), a("clean_k3", "best", "caught_honest")))
for fam in ("f3_sat", "f3c_sat", "f1_zero", "f2_noise"):
    for k in (3, 8):
        print(f"{fam} ask {k}:  m | none(mean/vote) | median-threshold (caught f/h) | best-threshold (caught f/h) | known")
        for m in range(1, 8):
            key = f"{fam}_k{k}_m{m}"
            print(f"   {m} | {a(key, 'none_mean'):5.1f}/{a(key, 'none_vote'):5.1f} | {a(key, 'median', 'acc'):5.1f} ({a(key, 'median', 'caught_faulty'):.1f}/{a(key, 'median', 'caught_honest'):.2f}) | "
                  f"{a(key, 'best', 'acc'):5.1f} ({a(key, 'best', 'caught_faulty'):.1f}/{a(key, 'best', 'caught_honest'):.2f}) | {a(key, 'oracle'):5.1f}")
