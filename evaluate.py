"""Post-hoc analysis on cached logits (PROPOSAL.md step 5).

    python evaluate.py locate --run results/pilot_L20_s0    # step 5.1, validation split
    python evaluate.py curves --run results/pilot_L20_s0    # steps 5.2-5.3, test split

`locate` measures how confident honest and faulty modules are, and writes the toy-model
prediction for every condition to <run>/locate.json BEFORE any curve is computed.
`curves` refuses to run until locate.json exists, then writes <run>/eval.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import signals as S
from cache_logits import OCC_CONTENTS, OCC_SIZES, OCC_WHERE
from data import NUM_CLASSES, NUM_DIR
from faults import choose_faulty, saturated_probs
from toy_table import predict_clean, predict_gap

DEV = "cuda"
REPEATS = 5
FAULT_M = (1, 2, 3)
FAMILY_NAMES = {
    "clean": "无故障", "f1_zero": "F1 输入置零", "f2_noise": "F2 输入噪声",
    "f3_sat": "F3 输出饱和", "f4_weight": "F4 权重扰动", "f5": "F5 局部遮挡",
}


def load_store(run_dir: Path, split: str) -> dict:
    raw = torch.load(run_dir / f"logits_{split}.pt", map_location=DEV, weights_only=True)
    return {k: (v.float() if v.dtype == torch.float16 else v) for k, v in raw.items()}


def to_probs(logits: torch.Tensor, temps: torch.Tensor) -> torch.Tensor:
    return (logits / temps.view(1, -1, 1)).softmax(-1)


def fault_tensors(store: dict, temps: torch.Tensor, seed: int) -> dict:
    """Per-family probabilities with EVERY module faulty: family -> (N, 8, C)."""
    n = len(store["y"])
    gen = torch.Generator(device=DEV).manual_seed(seed)
    return {
        "f1_zero": to_probs(store["f1_zero"], temps),
        "f2_noise": to_probs(store["f2_noise"], temps),
        # F3 saturates the module's final output, so calibration does not soften it
        "f3_sat": saturated_probs(n, NUM_DIR, NUM_CLASSES, gen, DEV),
        "f4_weight": to_probs(store["f4_weight"], temps),
    }


def build_conditions(store: dict, temps: torch.Tensor, seed: int) -> list[dict]:
    """Every evaluation condition as {name, family, m, probs (N,8,C), mask (N,8)}."""
    n = len(store["y"])
    clean = to_probs(store["clean"], temps)
    faulty = fault_tensors(store, temps, seed)
    gen = torch.Generator(device=DEV).manual_seed(seed + 7)
    conds = [{"name": "clean", "family": "clean", "m": 0, "probs": clean,
              "mask": torch.zeros(n, NUM_DIR, dtype=torch.bool, device=DEV)}]
    for fam, pf in faulty.items():
        for m in FAULT_M:
            mask = choose_faulty(n, NUM_DIR, m, gen, DEV)
            conds.append({"name": f"{fam}_m{m}", "family": fam, "m": m,
                          "probs": torch.where(mask[..., None], pf, clean), "mask": mask})
    for size in OCC_SIZES:
        for content in OCC_CONTENTS:
            for where in OCC_WHERE:
                key = f"f5_{size}_{content}_{where}"
                mask = store[key + "_hit"].to(DEV)
                conds.append({"name": key, "family": "f5", "m": mask.float().sum(1).mean().item(),
                              "probs": to_probs(store[key], temps), "mask": mask})
    return conds


def pair_same_rate(arg: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    """P(two modules of the same sample pick the same class), over pairs where both are in mask."""
    num = den = 0.0
    for a in range(NUM_DIR):
        for b in range(a + 1, NUM_DIR):
            both = torch.ones_like(arg[:, a], dtype=torch.bool) if mask is None else (mask[:, a] & mask[:, b])
            den += both.sum().item()
            num += (both & (arg[:, a] == arg[:, b])).sum().item()
    return num / den if den else float("nan")


def module_stats(probs: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None = None) -> dict:
    """Accuracy, mean max-probability and same-class rate of the modules selected by mask."""
    pmax, arg = probs.max(-1)
    ok = arg == y[:, None]
    sel = torch.ones_like(ok) if mask is None else mask
    if not sel.any():
        return {"acc": float("nan"), "conf": float("nan"), "same_class_rate": float("nan")}
    return {"acc": ok[sel].float().mean().item(), "conf": pmax[sel].mean().item(),
            "same_class_rate": pair_same_rate(arg, mask)}


def temperatures(run_dir: Path) -> dict:
    """Raw (all ones) and validation-fitted per-direction temperatures."""
    val = load_store(run_dir, "val")
    return {"raw": torch.ones(NUM_DIR, device=DEV), "temp": S.fit_temperatures(val["clean"], val["y"])}


# ---------------------------------------------------------------- locate

def locate(run_dir: Path):
    store = load_store(run_dir, "val")
    y = store["y"]
    temps = temperatures(run_dir)
    out = {"split": "val", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "calibration": {}}
    for calib, t in temps.items():
        clean = to_probs(store["clean"], t)
        pmax, arg = clean.max(-1)
        ok = arg == y[:, None]
        wrong_pairs_same = 0.0
        for a in range(NUM_DIR):
            for b in range(a + 1, NUM_DIR):
                wrong_pairs_same += ((~ok[:, a]) & (~ok[:, b]) & (arg[:, a] == arg[:, b])).float().mean().item()
        honest = {
            "acc_single": ok.float().mean().item(),
            "acc_all8": (clean.mean(1).argmax(-1) == y).float().mean().item(),
            "conf": pmax.mean().item(),
            "ece": S.ece(pmax.reshape(-1), ok.reshape(-1)),
            "pair_same_class_rate": pair_same_rate(arg),
            "pair_both_wrong_same_class": wrong_pairs_same / (NUM_DIR * (NUM_DIR - 1) / 2),
        }
        rows = [{"name": "clean", "family": "clean", "m": 0, "faulty": None,
                 "toy_gap_pp": predict_clean(honest["conf"]), "note": ""}]
        faulty = fault_tensors(store, t, seed=101)
        for fam, pf in faulty.items():
            st = module_stats(pf, y)
            for m in FAULT_M:
                rows.append({"name": f"{fam}_m{m}", "family": fam, "m": m, "faulty": st})
        for size in OCC_SIZES:
            for content in OCC_CONTENTS:
                for where in OCC_WHERE:
                    key = f"f5_{size}_{content}_{where}"
                    mask = store[key + "_hit"].to(DEV)
                    st = module_stats(to_probs(store[key], t), y, mask)
                    rows.append({"name": key, "family": "f5", "m": mask.float().sum(1).mean().item(), "faulty": st})
        for row in rows[1:]:
            f = row["faulty"]
            row["toy_gap_pp"] = predict_gap(honest["conf"], f["conf"], row["m"], f["same_class_rate"])
            notes = []
            if f["acc"] >= 0.5 * honest["acc_single"]:
                notes.append("故障模块仍保有一半以上精度，合成模型假设它们全错，预判不可靠")
            if row["m"] > 3.5:
                notes.append("平均波及方向数超出合成模型的范围（1 到 3）")
            row["note"] = "；".join(notes)
        for row in rows:
            g = row["toy_gap_pp"]
            row["toy_call"] = "硬投票占优" if g >= 1 else "均值置信度占优" if g <= -1 else "接近"
        out["calibration"][calib] = {"temperatures": [round(v, 3) for v in t.tolist()], "honest": honest, "conditions": rows}
    (run_dir / "locate.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for calib, block in out["calibration"].items():
        h = block["honest"]
        print(f"\n[{calib}] honest: single acc {h['acc_single']:.3f}  all-8 acc {h['acc_all8']:.3f}  "
              f"mean max-prob {h['conf']:.3f}  ECE {h['ece']:.3f}  pair same-class {h['pair_same_class_rate']:.3f}  "
              f"both-wrong-same {h['pair_both_wrong_same_class']:.3f}")
        print(f"  {'condition':26s} {'m':>5s} {'f.acc':>6s} {'f.conf':>7s} {'same':>6s} {'toy gap':>8s}  call")
        for r in block["conditions"]:
            f = r["faulty"] or {"acc": float('nan'), "conf": float('nan'), "same_class_rate": float('nan')}
            print(f"  {r['name']:26s} {r['m']:5.2f} {f['acc']:6.3f} {f['conf']:7.3f} {f['same_class_rate']:6.3f} "
                  f"{r['toy_gap_pp']:+8.1f}  {r['toy_call']}  {r['note']}")
    print(f"\nwrote {run_dir / 'locate.json'}")


# ---------------------------------------------------------------- curves

RULES = {
    "S1D1": ("conf", "ok_mean", "S1 均值置信度 + D1 均值表决"),
    "S1D2": ("conf", "ok_vote", "S1 均值置信度 + D2 投票表决"),
    "S2D2": ("votes", "ok_vote", "S2 硬投票 + D2 投票表决"),
    "S2D1": ("votes", "ok_mean", "S2 硬投票 + D1 均值表决"),
    "S3D1": ("negjsd", "ok_mean", "S3 分歧度 + D1 均值表决"),
    "S4": ("poe", "ok_poe", "S4 乘积融合"),
    "S5D1": ("learned_mean", "ok_mean", "S5 学习型 + D1 均值表决"),
    "S5D2": ("learned_vote", "ok_vote", "S5 学习型 + D2 投票表决"),
}
GAPS = [("S2D2", "S1D1"), ("S5D1", "S1D1"), ("S5D2", "S1D1"), ("S5D1", "S2D2"), ("S5D2", "S2D2"),
        ("S3D1", "S1D1"), ("S4", "S1D1"), ("S1D2", "S1D1"), ("S2D1", "S1D1")]


def thresholds_for(score_name: str, score: torch.Tensor) -> torch.Tensor:
    if score_name == "votes":
        return torch.arange(1, NUM_DIR + 2, device=DEV, dtype=torch.float32)
    if score_name in ("conf", "learned_mean", "learned_vote"):
        return torch.cat([torch.linspace(0, 1, 101, device=DEV), torch.tensor([float("inf")], device=DEV)])
    return S.quantile_thresholds(score)


def stopnet_training_set(conds: list[dict], y: torch.Tensor, orders: torch.Tensor, dec_key: str):
    xs, ts = [], []
    for c in conds:
        st = S.prefix_stats(c["probs"], y, orders)
        f = S.features(st)[:, :, :-1]                       # k = 3..7
        stable = (st[dec_key] == st[dec_key][..., -1:])[:, :, :-1]
        xs.append(f.reshape(-1, f.shape[-1]))
        ts.append(stable.reshape(-1))
    return torch.cat(xs), torch.cat(ts)


def evaluate_condition(c: dict, y: torch.Tensor, orders: torch.Tensor, nets: dict) -> dict:
    st = S.prefix_stats(c["probs"], y, orders)
    scores = {"conf": st["conf"], "votes": st["votes"], "negjsd": -st["jsd"], "poe": st["poe"],
              "learned_mean": S.stopnet_score(nets["dec_mean"], st), "learned_vote": S.stopnet_score(nets["dec_vote"], st)}
    mats, res = {}, {"rules": {}, "gaps": {}}
    for name, (score_name, ok_name, _) in RULES.items():
        mats[name] = S.stop_matrices(scores[score_name], st[ok_name], thresholds_for(score_name, scores[score_name]))
        cost, acc = S.curve(*mats[name])
        res["rules"][name] = {"cost": [round(v, 4) for v in cost.tolist()], "acc": [round(v, 4) for v in acc.tolist()],
                              "acc_at_xs": [round(v, 4) for v in S.acc_at(cost, acc).tolist()]}
    for name, ok_name in (("FIXD1", "ok_mean"), ("FIXD2", "ok_vote")):
        mats[name] = S.fixed_matrices(st[ok_name])
        cost, acc = S.curve(*mats[name])
        res["rules"][name] = {"cost": cost.tolist(), "acc": [round(v, 4) for v in acc.tolist()],
                              "acc_at_xs": [round(v, 4) for v in S.acc_at(cost, acc).tolist()]}
    for a, b in GAPS:
        res["gaps"][f"{a}-{b}"] = {k: round(v, 2) for k, v in S.bootstrap_gap(mats[a], mats[b]).items()}
    # S5 against whichever of S1D1 / S2D2 is better in this condition
    xs_mean = {k: sum(res["rules"][k]["acc_at_xs"]) / len(S.XS) for k in ("S1D1", "S2D2", "S5D1", "S5D2")}
    best_single = "S1D1" if xs_mean["S1D1"] >= xs_mean["S2D2"] else "S2D2"
    res["best_single"] = best_single
    for s5 in ("S5D1", "S5D2"):
        res["gaps"][f"{s5}-best_single"] = {k: round(v, 2) for k, v in S.bootstrap_gap(mats[s5], mats[best_single]).items()}
    res["oracle"] = S.oracle_points(st)
    stab_cost = res["oracle"]["stability"]["cost"]
    res["gap_to_stability_pp"] = {
        k: round(100 * (res["oracle"]["stability"]["acc"] - S.acc_at(*S.curve(*mats[k]), xs=(stab_cost,)).item()), 2)
        for k in ("S1D1", "S2D2", "S3D1", "S5D1", "S5D2")}
    res["family"], res["m"] = c["family"], c["m"]
    hits = torch.bincount(c["mask"].sum(1), minlength=NUM_DIR + 1).float() / len(y)
    res["affected_hist"] = [round(v, 4) for v in hits.tolist()]
    res["acc_all8_D1"] = st["ok_mean"][..., -1].float().mean().item()
    res["acc_all8_D2"] = st["ok_vote"][..., -1].float().mean().item()
    return res


def curves(run_dir: Path):
    if not (run_dir / "locate.json").exists():
        raise SystemExit("run `evaluate.py locate` first: predictions must be written before curves are computed")
    val, test = load_store(run_dir, "val"), load_store(run_dir, "test")
    temps = temperatures(run_dir)
    gen = torch.Generator(device=DEV).manual_seed(2026)
    orders_val = S.make_orders(len(val["y"]), REPEATS, NUM_DIR, gen, DEV)
    orders_test = S.make_orders(len(test["y"]), REPEATS, NUM_DIR, gen, DEV)
    out = {"split": "test", "repeats": REPEATS, "xs": list(S.XS), "rule_names": {k: v[2] for k, v in RULES.items()},
           "calibration": {}}
    for calib, t in temps.items():
        t0 = time.time()
        conds_val = build_conditions(val, t, seed=11)
        nets = {}
        for dec_key in ("dec_mean", "dec_vote"):
            x, lab = stopnet_training_set(conds_val, val["y"], orders_val, dec_key)
            nets[dec_key] = S.train_stopnet(x, lab)
        # which S5 variant to headline is chosen on validation data only
        val_score = {"S5D1": 0.0, "S5D2": 0.0}
        for c in conds_val:
            r = evaluate_condition(c, val["y"], orders_val, nets)
            for k in val_score:
                val_score[k] += sum(r["rules"][k]["acc_at_xs"]) / len(S.XS) / len(conds_val)
        headline = max(val_score, key=val_score.get)
        block = {"temperatures": [round(v, 3) for v in t.tolist()], "s5_headline": headline,
                 "s5_val_score": {k: round(v, 4) for k, v in val_score.items()}, "conditions": {}}
        for c in build_conditions(test, t, seed=23):
            block["conditions"][c["name"]] = evaluate_condition(c, test["y"], orders_test, nets)
        out["calibration"][calib] = block
        print(f"[{calib}] done in {time.time() - t0:.0f}s; S5 headline (chosen on val): {headline}", flush=True)
        print(f"  {'condition':26s} {'S2D2-S1D1':>18s} {'S5-S1D1':>18s} {'S5-S2D2':>18s} {'S5-best':>18s}")
        for name, r in block["conditions"].items():
            def fmt(key):
                g = r["gaps"][key]
                return f"{g['gap_pp']:+5.1f} [{g['lo_pp']:+5.1f},{g['hi_pp']:+5.1f}]"
            print(f"  {name:26s} {fmt('S2D2-S1D1'):>18s} {fmt(headline + '-S1D1'):>18s} {fmt(headline + '-S2D2'):>18s} "
                  f"{fmt(headline + '-best_single'):>18s}")
    (run_dir / "eval.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {run_dir / 'eval.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["locate", "curves"])
    ap.add_argument("--run", type=str, required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    (locate if args.stage == "locate" else curves)(Path(args.run))


if __name__ == "__main__":
    main()
