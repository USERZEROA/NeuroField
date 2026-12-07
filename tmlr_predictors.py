"""Which inputs of the synthetic model carry its predictive power (report/tmlr_plan.md, D5).

    python tmlr_predictors.py --out results/tmlr_predictors.json results/pilot_L20_s0 results/pilot_L20_s1 ...

For every run, calibration and condition of bank_eval.py, recompute the fitted prediction V1 with one
input removed at a time, and compare everything with the measured gap (hard vote - mean confidence):
    full         V1 as written by `bank_eval.py locate`
    no_f_conf    the faulty members' confidence replaced by 0.99
    no_same      the faulty members' same-class rate replaced by 0
    no_h_conf    the honest members' mean max-probability replaced by 0.5
    no_acc       the honest members' accuracy replaced by the fixed table's (59% single, 71% all eight)
    V0           the fixed table;   H: the one-line rule (sign only);   zero: always predict 0
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import toy_sim

VARIANTS = ("full", "no_f_conf", "no_same", "no_h_conf", "no_acc", "V0", "zero")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for run in map(Path, args.runs):
        loc = json.loads((run / "locate_tmlr.json").read_text(encoding="utf-8"))
        ev = json.loads((run / "eval_tmlr.json").read_text(encoding="utf-8"))
        c = loc["classes"]
        for calib, block in loc["calibration"].items():
            h = block["honest"]
            fits = {"no_h_conf": toy_sim.fit_honest(h["acc_single"], 0.5, h["acc_all8"], c),
                    "no_acc": toy_sim.fit_honest(0.59, h["conf"], 0.71, c), "base": block["fit"]}
            for r in block["conditions"]:
                g = ev["calibration"][calib]["conditions"][r["name"]]["gaps"]["S2D2-S1D1"]
                f = r["faulty"]
                row = {"run": run.name, "calib": calib, "name": r["name"], "family": r["family"], "m": r["m"], "measured": g["gap_pp"],
                       "significant": g["lo_pp"] > 0 or g["hi_pp"] < 0, "full": r["v1"], "V0": r["v0"], "H": r["h"], "zero": 0.0}
                if f is None:
                    row.update(no_f_conf=r["v1"], no_same=r["v1"], no_h_conf=toy_sim.predict_fitted(fits["no_h_conf"], None, 0, 0.0),
                               no_acc=toy_sim.predict_fitted(fits["no_acc"], None, 0, 0.0))
                else:
                    row["no_f_conf"] = toy_sim.predict_fitted(fits["base"], 0.99, r["m"], f["same_class_rate"])
                    row["no_same"] = toy_sim.predict_fitted(fits["base"], f["conf"], r["m"], 0.0)
                    row["no_h_conf"] = toy_sim.predict_fitted(fits["no_h_conf"], f["conf"], r["m"], f["same_class_rate"])
                    row["no_acc"] = toy_sim.predict_fitted(fits["no_acc"], f["conf"], r["m"], f["same_class_rate"])
                rows.append(row)
        print(f"{run.name} done", flush=True)
    Path(args.out).write_text(json.dumps(rows), encoding="utf-8")

    def table(sel, label):
        if not sel:
            return
        print(f"\n{label}: {len(sel)} condition-seed pairs, {sum(r['significant'] for r in sel)} with an interval that excludes 0")
        for v in VARIANTS:
            mae = st.mean(abs(r[v] - r["measured"]) for r in sel)
            sign = sum((r[v] > 0) == (r["measured"] > 0) for r in sel if r["significant"])
            print(f"   {v:10s} mean absolute error {mae:5.2f}   sign correct on significant {sign}")
        print(f"   {'H':10s} {'':26s} sign correct on significant {sum((r['H'] > 0) == (r['measured'] > 0) for r in sel if r['significant'])}")

    for calib in ("raw", "temp"):
        sel = [r for r in rows if r["calib"] == calib]
        table(sel, f"[{calib}] all conditions")
        for fam in ("f1_zero", "f2_noise", "f3_sat", "f4_weight", "f6_perm"):
            table([r for r in sel if r["family"] == fam], f"[{calib}] {fam}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
