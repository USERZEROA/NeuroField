"""Summarise bank_eval.py results over seeds and score the three predictors.

    python tmlr_digest.py results/pilot_L20_s0 results/pilot_L20_s1 results/pilot_L20_s2
    python tmlr_digest.py --json results/tmlr_rules_weak.json results/pilot_L20_s*      (also writes a summary)

For every calibration and condition: per-seed gaps (hard vote - mean confidence, points), their mean and
standard deviation, the split into the decision part (S1D2 - S1D1) and the stopping part (S2D2 - S1D2), the
fixed-k gap, and the predictions V0, V1, H written by `bank_eval.py locate`.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

KEYS = {"total": "S2D2-S1D1", "decision": "S1D2-S1D1", "stopping": "S2D2-S1D2", "fixed": "FIXD2-FIXD1"}


def sd(v):
    return st.stdev(v) if len(v) > 1 else 0.0


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / den if den else float("nan")


def collect(runs: list[Path]) -> dict:
    out = {}
    for calib in ("raw", "temp"):
        rows, honest = {}, []
        for run in runs:
            loc = json.loads((run / "locate_tmlr.json").read_text(encoding="utf-8"))["calibration"][calib]
            ev = json.loads((run / "eval_tmlr.json").read_text(encoding="utf-8"))["calibration"][calib]["conditions"]
            honest.append(loc["honest"])
            for r in loc["conditions"]:
                e = ev[r["name"]]
                row = rows.setdefault(r["name"], {"family": r["family"], "m": r["m"], "v0": [], "v1": [], "h": [], "f_conf": [],
                                                  "f_same": [], "lo": [], "hi": [], "all8_mean": [], "all8_vote": [],
                                                  **{k: [] for k in KEYS}})
                for k, key in KEYS.items():
                    row[k].append(e["gaps"][key]["gap_pp"])
                row["lo"].append(e["gaps"][KEYS["total"]]["lo_pp"])
                row["hi"].append(e["gaps"][KEYS["total"]]["hi_pp"])
                row["v0"].append(r["v0"]); row["v1"].append(r["v1"]); row["h"].append(r["h"])
                row["f_conf"].append(r["faulty"]["conf"] if r["faulty"] else None)
                row["f_same"].append(r["faulty"]["same_class_rate"] if r["faulty"] else None)
                row["all8_mean"].append(e["acc_all8_D1"]); row["all8_vote"].append(e["acc_all8_D2"])
        out[calib] = {"honest": honest, "conditions": rows}
    return out


def score(block: dict, families=None) -> dict:
    """Predictor scores over (condition, seed) pairs."""
    meas, v0, v1, h, sig = [], [], [], [], []
    for name, r in block["conditions"].items():
        if families and r["family"] not in families:
            continue
        for i in range(len(r["total"])):
            meas.append(r["total"][i]); v0.append(r["v0"][i]); v1.append(r["v1"][i]); h.append(r["h"][i])
            sig.append(r["lo"][i] > 0 or r["hi"][i] < 0)
    n, ns = len(meas), sum(sig)
    sign = lambda p, m: (p > 0) == (m > 0)
    return {"n": n, "significant": ns,
            "mae_v0": st.mean(abs(a - b) for a, b in zip(v0, meas)), "mae_v1": st.mean(abs(a - b) for a, b in zip(v1, meas)),
            "mae_zero": st.mean(abs(b) for b in meas), "corr_v0": corr(v0, meas), "corr_v1": corr(v1, meas),
            "sign_v0": sum(sign(a, b) for a, b, s in zip(v0, meas, sig) if s), "sign_v1": sum(sign(a, b) for a, b, s in zip(v1, meas, sig) if s),
            "sign_h": sum(sign(a, b) for a, b, s in zip(h, meas, sig) if s),
            "sign_const_vote": sum(b > 0 for b, s in zip(meas, sig) if s), "sign_const_mean": sum(b < 0 for b, s in zip(meas, sig) if s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    runs = [Path(r) for r in args.runs]
    data = collect(runs)
    for calib, block in data.items():
        hs = block["honest"]
        print(f"\n[{calib}] honest members over {len(runs)} run(s): single {[round(100 * h['acc_single'], 1) for h in hs]}  "
              f"all-8 {[round(100 * h['acc_all8'], 1) for h in hs]}  mean max-prob {[round(h['conf'], 2) for h in hs]}  ECE {[round(h['ece'], 3) for h in hs]}")
        print(f"  {'condition':14s} {'f.conf':>6s} {'same':>5s} | {'total (per seed)':>22s} {'mean':>6s} {'sd':>4s} | {'decis.':>6s} {'stop.':>6s} {'fixed':>6s} | {'V0':>6s} {'V1':>6s} {'H':>3s}")
        for name, r in block["conditions"].items():
            fc = "" if r["f_conf"][0] is None else f"{st.mean(r['f_conf']):.2f}"
            fs = "" if r["f_same"][0] is None else f"{st.mean(r['f_same']):.2f}"
            per = " ".join(f"{v:+5.1f}" for v in r["total"])
            print(f"  {name:14s} {fc:>6s} {fs:>5s} | {per:>22s} {st.mean(r['total']):+6.1f} {sd(r['total']):4.1f} | {st.mean(r['decision']):+6.1f} "
                  f"{st.mean(r['stopping']):+6.1f} {st.mean(r['fixed']):+6.1f} | {st.mean(r['v0']):+6.1f} {st.mean(r['v1']):+6.1f} {r['h'][0]:+3d}")
        for label, fams in (("all conditions", None), ("f1-f4 and clean", ("clean", "f1_zero", "f2_noise", "f3_sat", "f4_weight")), ("f6 only", ("f6_perm",))):
            s = score(block, fams)
            print(f"  score [{label}]: n {s['n']} (CI excludes 0: {s['significant']}) | MAE V0 {s['mae_v0']:.2f} V1 {s['mae_v1']:.2f} zero {s['mae_zero']:.2f} | "
                  f"corr V0 {s['corr_v0']:.2f} V1 {s['corr_v1']:.2f} | sign on significant: V0 {s['sign_v0']} V1 {s['sign_v1']} H {s['sign_h']} "
                  f"always-vote {s['sign_const_vote']} always-mean {s['sign_const_mean']}")
            block.setdefault("scores", {})[label] = s
    if args.json:
        Path(args.json).write_text(json.dumps({"runs": [str(r).replace("\\", "/") for r in runs], **data}, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
