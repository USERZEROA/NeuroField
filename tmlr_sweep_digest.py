"""Mean over seeds of tmlr_sweeps.py results.   python tmlr_sweep_digest.py results/pilot_L20_s0 results/pilot_L20_s1 ..."""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path
rows, r5 = defaultdict(list), defaultdict(list)
for run in sys.argv[1:]:
    d = json.loads((Path(run) / "sweeps_tmlr.json").read_text(encoding="utf-8"))
    for r in d["rows"]:
        if "total" in r:
            rows[(r["sweep"], r["level"], r["m"])].append(r)
    for r in d.get("R5", []):
        r5[r["sigma"]].append(r)
m = lambda xs, k: st.mean(x[k] if not isinstance(x[k], dict) else x[k]["gap_pp"] for x in xs)
for sweep in ("f3_p", "f4_sigma", "f2_mix", "honest_conf"):
    print(f"\n== {sweep}  (level, m: faulty conf | measured total = decision + stopping | V0 V1)")
    for (sw, lv, mm), xs in sorted(rows.items(), key=lambda t: (t[0][0], t[0][2], t[0][1])):
        if sw != sweep:
            continue
        extra = f" honest conf {m(xs, 'h_conf'):.2f}" if sweep == "honest_conf" else f" f.acc {m(xs, 'f_acc'):.2f}"
        print(f"   {lv:<5} m{mm}: f.conf {m(xs, 'f_conf'):.2f}{extra} | {m(xs, 'total'):+6.1f} = {m(xs, 'decision'):+5.1f} + {m(xs, 'stopping'):+5.1f} | {m(xs, 'v0'):+6.1f} {m(xs, 'v1'):+6.1f}")
print("\n== R5 reputation table vs weight-perturbation strength (1 faulty, 3 asked)")
for s, xs in sorted(r5.items()):
    print(f"   sigma {s:<5} faulty acc {m(xs, 'faulty_acc'):5.1f}  none {m(xs, 'none_mean'):5.1f}/{m(xs, 'none_vote'):5.1f}  table {m(xs, 'table'):5.1f}  known {m(xs, 'oracle'):5.1f}  caught {m(xs, 'caught'):.2f}  honest excl {m(xs, 'caught_honest'):.2f}")
