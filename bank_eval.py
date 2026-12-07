"""Stopping and decision rules on any bank of 8 members (report/tmlr_plan.md, E1, A1, A3).

    python bank_eval.py locate --run results/strong_r18_s0     # validation split: statistics and predictions
    python bank_eval.py curves --run results/strong_r18_s0     # test split: measured gaps
    python bank_eval.py curves --run results/strong_r18_s0 --fine   # same, fine threshold grid (eval_tmlr_fine.json)

Works on every run directory that holds logits_val.pt / logits_test.pt with the keys y, clean, f1_zero,
f2_noise, f4_weight (the small direction modules, the ResNet-18 bank, the ImageNet banks; any number of
classes). It is the generic version of evaluate.py, without the occlusion conditions and without the
learned stopping rule, and with three additions:
  * a fifth fault family f6_perm: the member's probability vector is rearranged by a fixed permutation
    without fixed points, so its confidence is distributed exactly like an honest member's and only its
    answer is wrong;
  * the 2 x 2 split of stopping signal and decision rule, and the fixed-k comparison (no stopping rule);
  * three predictors written before any test-split curve exists: V0 (toy_table), V1 (toy_sim, fitted to
    the bank's validation statistics) and H (the one-line rule).
`locate` writes <run>/locate_tmlr.json; `curves` refuses to run without it and writes <run>/eval_tmlr.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import signals as S
import toy_sim
from evaluate import module_stats, pair_same_rate
from faults import choose_faulty, saturated_probs
from toy_table import predict_clean, predict_gap

DEV = "cuda"
REPEATS = 5
FAULT_M = (1, 2, 3)
KEYS = ("clean", "f1_zero", "f2_noise", "f4_weight")
FAMILIES = ("f1_zero", "f2_noise", "f3_sat", "f4_weight", "f6_perm")
RULES = {"S1D1": ("conf", "ok_mean"), "S1D2": ("conf", "ok_vote"), "S2D2": ("votes", "ok_vote"), "S2D1": ("votes", "ok_mean")}
# total gap, then its two decompositions, then the comparison without any stopping rule
GAPS = [("S2D2", "S1D1"), ("S1D2", "S1D1"), ("S2D2", "S1D2"), ("S2D1", "S1D1"), ("S2D2", "S2D1"), ("FIXD2", "FIXD1")]
PERM_SEED = 777


def load_store(run_dir: Path, split: str) -> dict:
    raw = torch.load(run_dir / f"logits_{split}.pt", map_location="cpu", weights_only=True)
    out = {"y": raw["y"].to(DEV)}
    for k in KEYS:
        out[k] = raw[k].to(DEV).float()
    return out


def to_probs(logits: torch.Tensor, temps: torch.Tensor) -> torch.Tensor:
    return (logits / temps.view(1, -1, 1)).softmax(-1)


def temperatures(run_dir: Path) -> dict:
    val = load_store(run_dir, "val")
    d = val["clean"].shape[1]
    return {"raw": torch.ones(d, device=DEV), "temp": S.fit_temperatures(val["clean"], val["y"])}


def derangements(d: int, c: int, seed: int = PERM_SEED) -> torch.Tensor:
    """(D, C): for each member a permutation of the classes that moves every class."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(d):
        while True:
            p = torch.randperm(c, generator=g)
            if not (p == torch.arange(c)).any():
                break
        rows.append(p)
    return torch.stack(rows).to(DEV)


def permuted(clean_probs: torch.Tensor) -> torch.Tensor:
    """F6: move the probability of class c to class perm[c]; the max-probability is unchanged."""
    n, d, c = clean_probs.shape
    perms = derangements(d, c)
    return torch.zeros_like(clean_probs).scatter_(2, perms[None].expand(n, d, c), clean_probs)


def fault_tensors(store: dict, temps: torch.Tensor, seed: int) -> dict:
    """Per-family probabilities with EVERY member faulty: family -> (N, D, C)."""
    n, d, c = store["clean"].shape
    gen = torch.Generator(device=DEV).manual_seed(seed)
    return {
        "f1_zero": to_probs(store["f1_zero"], temps),
        "f2_noise": to_probs(store["f2_noise"], temps),
        "f3_sat": saturated_probs(n, d, c, gen, DEV),
        "f4_weight": to_probs(store["f4_weight"], temps),
        "f6_perm": permuted(to_probs(store["clean"], temps)),
    }


def build_conditions(store: dict, temps: torch.Tensor, seed: int) -> list[dict]:
    n, d, _ = store["clean"].shape
    clean = to_probs(store["clean"], temps)
    faulty = fault_tensors(store, temps, seed)
    gen = torch.Generator(device=DEV).manual_seed(seed + 7)
    conds = [{"name": "clean", "family": "clean", "m": 0, "probs": clean}]
    for fam, pf in faulty.items():
        for m in FAULT_M:
            mask = choose_faulty(n, d, m, gen, DEV)
            conds.append({"name": f"{fam}_m{m}", "family": fam, "m": m, "probs": torch.where(mask[..., None], pf, clean)})
    return conds


# ---------------------------------------------------------------- locate

def honest_stats(clean: torch.Tensor, y: torch.Tensor) -> dict:
    pmax, arg = clean.max(-1)
    ok = arg == y[:, None]
    return {"acc_single": ok.float().mean().item(), "acc_per_member": [round(v, 4) for v in ok.float().mean(0).tolist()],
            "acc_all8": (clean.mean(1).argmax(-1) == y).float().mean().item(), "conf": pmax.mean().item(),
            "ece": S.ece(pmax.reshape(-1), ok.reshape(-1)), "pair_same_class_rate": pair_same_rate(arg)}


def locate(run_dir: Path):
    store = load_store(run_dir, "val")
    y = store["y"]
    c = store["clean"].shape[-1]
    out = {"split": "val", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "classes": c, "calibration": {}}
    for calib, t in temperatures(run_dir).items():
        clean = to_probs(store["clean"], t)
        hon = honest_stats(clean, y)
        fit = toy_sim.fit_honest(hon["acc_single"], hon["conf"], hon["acc_all8"], c)
        rows = [{"name": "clean", "family": "clean", "m": 0, "faulty": None,
                 "v0": predict_clean(hon["conf"]), "v1": toy_sim.predict_fitted(fit, None, 0, 0.0), "h": -1}]
        for fam, pf in fault_tensors(store, t, seed=101).items():
            st = module_stats(pf, y)
            for m in FAULT_M:
                rows.append({"name": f"{fam}_m{m}", "family": fam, "m": m, "faulty": st,
                             "v0": predict_gap(hon["conf"], st["conf"], m, st["same_class_rate"]),
                             "v1": toy_sim.predict_fitted(fit, st["conf"], m, st["same_class_rate"]),
                             "h": toy_sim.heuristic_sign(hon["conf"], st["conf"])})
        out["calibration"][calib] = {"temperatures": [round(v, 3) for v in t.tolist()], "honest": hon,
                                     "fit": {k: v for k, v in fit.items()}, "conditions": rows}
        print(f"\n[{calib}] honest: single {hon['acc_single']:.3f}  all-8 {hon['acc_all8']:.3f}  mean max-prob {hon['conf']:.3f}  "
              f"ECE {hon['ece']:.3f} | fit: s_mean {fit['s_mean']:.2f} kappa {fit['kappa']:.2f} rho {fit['rho']:.3f}", flush=True)
        print(f"  {'condition':16s} {'f.acc':>6s} {'f.conf':>7s} {'same':>6s} {'V0':>7s} {'V1':>7s} {'H':>3s}")
        for r in rows:
            f = r["faulty"] or {"acc": float("nan"), "conf": float("nan"), "same_class_rate": float("nan")}
            print(f"  {r['name']:16s} {f['acc']:6.3f} {f['conf']:7.3f} {f['same_class_rate']:6.3f} {r['v0']:+7.1f} {r['v1']:+7.1f} {r['h']:+3d}")
    (run_dir / "locate_tmlr.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {run_dir / 'locate_tmlr.json'}", flush=True)


# ---------------------------------------------------------------- curves

def conf_thresholds(fine: bool) -> torch.Tensor:
    """Thresholds of the mean-confidence rule. The coarse grid (steps of 0.01) cannot resolve the point
    masses that saturated members create (a prefix holding one member at 0.99 has mean confidence just
    above 0.33), so linear interpolation then underestimates the confidence rule. `fine` uses 2001 steps
    plus points just below 1."""
    if not fine:
        return torch.cat([torch.linspace(0, 1, 101, device=DEV), torch.tensor([float("inf")], device=DEV)])
    near1 = torch.tensor([1 - 1e-4, 1 - 1e-5, 1 - 1e-6], device=DEV)
    return torch.cat([torch.linspace(0, 1, 2001, device=DEV), near1, torch.tensor([float("inf")], device=DEV)]).sort().values


FINE = False


def rule_matrices(probs: torch.Tensor, y: torch.Tensor, orders: torch.Tensor, chunk: int) -> dict:
    """Per-sample (cost, accuracy) matrices of every rule, computed in chunks of samples."""
    thr = {"conf": conf_thresholds(FINE),
           "votes": torch.arange(1, probs.shape[1] + 2, device=DEV, dtype=torch.float32)}
    parts = {k: ([], []) for k in list(RULES) + ["FIXD1", "FIXD2"]}
    all8 = {"D1": 0.0, "D2": 0.0}
    for i in range(0, len(y), chunk):
        st = S.prefix_stats(probs[i:i + chunk], y[i:i + chunk], orders[i:i + chunk])
        for name, (score, ok) in RULES.items():
            cost, acc = S.stop_matrices(st[score], st[ok], thr[score])
            parts[name][0].append(cost)
            parts[name][1].append(acc)
        for name, ok in (("FIXD1", "ok_mean"), ("FIXD2", "ok_vote")):
            cost, acc = S.fixed_matrices(st[ok])
            parts[name][0].append(cost)
            parts[name][1].append(acc)
        all8["D1"] += st["ok_mean"][..., -1].float().sum().item()
        all8["D2"] += st["ok_vote"][..., -1].float().sum().item()
    mats = {k: (torch.cat(v[0]), torch.cat(v[1])) for k, v in parts.items()}
    denom = len(y) * orders.shape[1]
    return mats, {k: v / denom for k, v in all8.items()}


def evaluate_condition(probs: torch.Tensor, y: torch.Tensor, orders: torch.Tensor, chunk: int) -> dict:
    mats, all8 = rule_matrices(probs, y, orders, chunk)
    res = {"rules": {}, "gaps": {}, "acc_all8_D1": all8["D1"], "acc_all8_D2": all8["D2"]}
    for name, m in mats.items():
        cost, acc = S.curve(*m)
        res["rules"][name] = {"acc_at_xs": [round(v, 4) for v in S.acc_at(cost, acc).tolist()]}
    for a, b in GAPS:
        res["gaps"][f"{a}-{b}"] = {k: round(v, 2) for k, v in S.bootstrap_gap(mats[a], mats[b]).items()}
    return res


def chunk_for(c: int) -> int:
    return 2000 if c <= 100 else 250


def curves(run_dir: Path):
    if not (run_dir / "locate_tmlr.json").exists():
        raise SystemExit("run `bank_eval.py locate` first: predictions must be written before curves are computed")
    test = load_store(run_dir, "test")
    y = test["y"]
    n, d, c = test["clean"].shape
    gen = torch.Generator(device=DEV).manual_seed(2026)
    orders = S.make_orders(n, REPEATS, d, gen, DEV)
    out = {"split": "test", "repeats": REPEATS, "xs": list(S.XS), "calibration": {}}
    for calib, t in temperatures(run_dir).items():
        t0 = time.time()
        block = {"conditions": {}}
        for cnd in build_conditions(test, t, seed=23):
            r = evaluate_condition(cnd["probs"], y, orders, chunk_for(c))
            r["family"], r["m"] = cnd["family"], cnd["m"]
            block["conditions"][cnd["name"]] = r
        out["calibration"][calib] = block
        print(f"[{calib}] done in {time.time() - t0:.0f}s", flush=True)
        print(f"  {'condition':16s} {'vote-mean':>20s} {'decision part':>20s} {'stopping part':>20s} {'fixed k':>20s}")
        for name, r in block["conditions"].items():
            f = lambda key: "{gap_pp:+5.1f} [{lo_pp:+5.1f},{hi_pp:+5.1f}]".format(**r["gaps"][key])
            print(f"  {name:16s} {f('S2D2-S1D1'):>20s} {f('S1D2-S1D1'):>20s} {f('S2D2-S1D2'):>20s} {f('FIXD2-FIXD1'):>20s}")
    name = "eval_tmlr_fine.json" if FINE else "eval_tmlr.json"
    out["conf_grid"] = "fine" if FINE else "coarse"
    (run_dir / name).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {run_dir / name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["locate", "curves"])
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--fine", action="store_true", help="fine confidence-threshold grid; writes eval_tmlr_fine.json")
    args = ap.parse_args()
    global FINE
    FINE = args.fine
    torch.manual_seed(0)
    with torch.no_grad():
        (locate if args.stage == "locate" else curves)(Path(args.run))


if __name__ == "__main__":
    main()
