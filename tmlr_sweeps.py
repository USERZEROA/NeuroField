"""Sweeps of fault strength and of honest confidence (report/tmlr_plan.md, D3, D4, R5).

    python tmlr_sweeps.py cache --run results/pilot_L20_s0     # forward passes at every fault strength
    python tmlr_sweeps.py eval  --run results/pilot_L20_s0     # predictions (validation), then measured gaps (test)

Works for the small direction modules and for the ResNet-18 bank. Raw outputs only.
  D4  output saturation with the staked probability from 0.1 to 0.99 (synthesised);
      weight perturbation with strength 0.02 to 1; input mixed with noise, noise share 0.25 to 1.
  D3  honest members made sharper or flatter by one common temperature, so that their mean
      max-probability runs from 0.3 to 0.9 at unchanged accuracy; fault: output saturation.
  R5  reputation table against weight perturbation of growing strength (1 persistently faulty member, 3 asked).
Predictions V0 and V1 are computed from validation data and stored before the test split is touched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import signals as S
import toy_sim
from bank_eval import DEV, REPEATS, evaluate_condition, honest_stats, load_store
from data import NUM_CLASSES, NUM_DIR, load_cifar100, normalize, views
from evaluate import module_stats
from faults import choose_faulty, perturbed_copy, saturated_probs
from toy_table import predict_gap

SIGMAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
MIXES = (0.25, 0.5, 0.75, 1.0)
P_TOPS = (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.99)
CONF_TARGETS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MS = (1, 3)


def load_model(run_dir: Path):
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("arch") == "resnet18-cifar":
        from strong_cache import load_bank
        from strong_train import full_views
        return load_bank(run_dir, DEV), full_views
    from models import DirectionBank
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ckpt = torch.load(run_dir / "ckpt.pt", map_location=DEV, weights_only=True)
    model = DirectionBank(NUM_DIR, NUM_CLASSES).to(DEV).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    layout = cfg["layout"]
    return model.eval(), (lambda x: views(x, layout))


@torch.no_grad()
def forward(model, v_fn, x, batch=500, mix=0.0, gen=None):
    out = []
    for i in range(0, len(x), batch):
        v = v_fn(x[i:i + batch])
        if mix > 0:
            v = (1 - mix) * v + mix * torch.randn(v.shape, device=DEV, generator=gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(v).float())
    z = torch.cat(out)
    return torch.nan_to_num(z, nan=0.0, posinf=3e4, neginf=-3e4).clamp(-3e4, 3e4).half().cpu()


def cache(run_dir: Path):
    model, v_fn = load_model(run_dir)
    data = load_cifar100(device=DEV)
    for si, split in enumerate(("val", "test")):
        x = normalize(data[split][0])
        store = {}
        for sigma in SIGMAS:
            store[f"f4_s{sigma}"] = forward(perturbed_copy(model, sigma=sigma, seed=1234).eval(), v_fn, x)
        for mix in MIXES:
            gen = torch.Generator(device=DEV).manual_seed(4321 + si)
            store[f"f2_a{mix}"] = forward(model, v_fn, x, mix=mix, gen=gen)
        torch.save(store, run_dir / f"sweep_{split}.pt")
        print(f"{split}: cached {len(store)} sweep conditions", flush=True)


def with_temperature(logits: torch.Tensor, target: float) -> tuple[torch.Tensor, float]:
    """One common temperature such that the mean max-probability equals `target` (bisection)."""
    lo, hi = 0.02, 50.0
    for _ in range(40):
        t = (lo * hi) ** 0.5
        conf = (logits / t).softmax(-1).max(-1).values.mean().item()
        lo, hi = (t, hi) if conf > target else (lo, t)
    return (logits / t).softmax(-1), t


@torch.no_grad()
def evaluate(run_dir: Path):
    val, test = load_store(run_dir, "val"), load_store(run_dir, "test")
    sv = {k: v.to(DEV).float() for k, v in torch.load(run_dir / "sweep_val.pt", weights_only=True).items()}
    stt = {k: v.to(DEV).float() for k, v in torch.load(run_dir / "sweep_test.pt", weights_only=True).items()}
    n_v, d, c = val["clean"].shape
    n_t = len(test["y"])
    clean_v, clean_t = val["clean"].softmax(-1), test["clean"].softmax(-1)
    hon = honest_stats(clean_v, val["y"])
    fit = toy_sim.fit_honest(hon["acc_single"], hon["conf"], hon["acc_all8"], c)

    # ---- predictions, validation split only
    plan = []                                              # (name, m, faulty stats or None, v0, v1, builder of test probabilities)
    for p_top in P_TOPS:
        for m in MS:
            plan.append({"sweep": "f3_p", "level": p_top, "m": m, "f_conf": p_top, "f_same": 0.0, "f_acc": 1.0 / c,
                         "v0": predict_gap(hon["conf"], p_top, m, 0.0), "v1": toy_sim.predict_fitted(fit, p_top, m, 0.0)})
    for key, name, levels in (("f4_s", "f4_sigma", SIGMAS), ("f2_a", "f2_mix", MIXES)):
        for lv in levels:
            stf = module_stats(sv[f"{key}{lv}"].softmax(-1), val["y"])
            for m in MS:
                plan.append({"sweep": name, "level": lv, "m": m, "f_conf": stf["conf"], "f_same": stf["same_class_rate"], "f_acc": stf["acc"],
                             "v0": predict_gap(hon["conf"], stf["conf"], m, stf["same_class_rate"]),
                             "v1": toy_sim.predict_fitted(fit, stf["conf"], m, stf["same_class_rate"])})
    temps = {}
    for target in CONF_TARGETS:
        pv, t = with_temperature(val["clean"], target)
        h2 = honest_stats(pv, val["y"])
        f2 = toy_sim.fit_honest(h2["acc_single"], h2["conf"], h2["acc_all8"], c)
        temps[target] = t
        for m in MS:
            plan.append({"sweep": "honest_conf", "level": target, "m": m, "temperature": t, "f_conf": 0.99, "f_same": 0.0, "f_acc": 1.0 / c,
                         "h_conf": h2["conf"], "h_acc8": h2["acc_all8"], "v0": predict_gap(h2["conf"], 0.99, m, 0.0),
                         "v1": toy_sim.predict_fitted(f2, 0.99, m, 0.0)})
    out = {"honest": hon, "fit": fit, "rows": plan}
    (run_dir / "sweeps_tmlr.json").write_text(json.dumps(out), encoding="utf-8")       # predictions on disk before the test split is used
    print(f"predictions written for {len(plan)} conditions", flush=True)

    # ---- measured gaps, test split
    gen = torch.Generator(device=DEV).manual_seed(2028)
    orders = S.make_orders(n_t, REPEATS, d, gen, DEV)
    y = test["y"]
    for row in plan:
        if row["sweep"] == "f3_p":
            pf, base = saturated_probs(n_t, d, c, gen, DEV, p_top=row["level"]), clean_t
        elif row["sweep"] == "f4_sigma":
            pf, base = stt[f"f4_s{row['level']}"].softmax(-1), clean_t
        elif row["sweep"] == "f2_mix":
            pf, base = stt[f"f2_a{row['level']}"].softmax(-1), clean_t
        else:
            base = (test["clean"] / temps[row["level"]]).softmax(-1)
            pf = saturated_probs(n_t, d, c, gen, DEV)
        mask = choose_faulty(n_t, d, row["m"], gen, DEV)
        r = evaluate_condition(torch.where(mask[..., None], pf, base), y, orders, 2000)
        g = r["gaps"]
        row.update(total=g["S2D2-S1D1"], decision=g["S1D2-S1D1"]["gap_pp"], stopping=g["S2D2-S1D2"]["gap_pp"], fixed=g["FIXD2-FIXD1"]["gap_pp"],
                   acc_mean=sum(r["rules"]["S1D1"]["acc_at_xs"]) / 4, acc_vote=sum(r["rules"]["S2D2"]["acc_at_xs"]) / 4)
        print(f"  {row['sweep']:12s} level {row['level']:<5} m {row['m']}  f.conf {row['f_conf']:.2f}  measured {g['S2D2-S1D1']['gap_pp']:+6.1f}  "
              f"(decision {row['decision']:+5.1f}, stopping {row['stopping']:+5.1f})  V0 {row['v0']:+6.1f}  V1 {row['v1']:+6.1f}", flush=True)

    # ---- R5: reputation table against faults of growing strength (CPU, 1 persistently faulty member, 3 asked)
    import rep_ablate as R
    yc, cl = y.cpu(), clean_t.cpu()
    sets = R.all_sets(1)
    state = sets[:, None, :].expand(len(sets), n_t, d)
    r5 = []
    for sigma in SIGMAS:
        pf = stt[f"f4_s{sigma}"].softmax(-1).cpu()
        row = {"sigma": sigma, "faulty_acc": 100 * (pf.argmax(-1) == yc[:, None]).float().mean().item(),
               "honest_acc": 100 * (cl.argmax(-1) == yc[:, None]).float().mean().item()}
        for name, mode, dec in (("none_mean", "none", "mean"), ("none_vote", "none", "vote"), ("oracle", "oracle", "mean"), ("table", "table", "mean")):
            res = R.run_table(cl, pf, yc, state, 3, mode=mode, decide=dec)
            row[name] = 100 * res["acc"].mean().item()
            if mode == "table":
                row["caught"] = ((~res["trusted"]) & sets).float().sum(1).mean().item()
                row["caught_honest"] = ((~res["trusted"]) & ~sets).float().sum(1).mean().item()
        r5.append(row)
        print(f"  R5 sigma {sigma:<5} faulty acc {row['faulty_acc']:5.1f}  none {row['none_mean']:5.1f}/{row['none_vote']:5.1f}  table {row['table']:5.1f}  "
              f"known {row['oracle']:5.1f}  caught {row['caught']:.2f}", flush=True)
    out["R5"] = r5
    (run_dir / "sweeps_tmlr.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {run_dir / 'sweeps_tmlr.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cache", "eval"])
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    (cache if args.stage == "cache" else evaluate)(Path(args.run))


if __name__ == "__main__":
    main()
