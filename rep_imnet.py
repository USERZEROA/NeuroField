"""Reputation table on the ImageNet banks (report/tmlr_plan.md, I4). CPU.
    python rep_imnet.py
"""
import json, torch
from pathlib import Path
import rep_ablate as R
torch.set_num_threads(6)
out = {}
for bank in ("weak", "strong"):
    data = R.load(Path(f"results/imnet_{bank}"))
    acc = (data["clean"].argmax(-1) == data["y"][:, None]).float().mean(0)
    block = {"member_acc": [round(100 * v, 1) for v in acc.tolist()]}
    for fam in ("f3_sat", "f4_weight", "f6_perm", "f2_noise", "f1_zero"):
        for m in (1, 2, 3):
            sets = R.all_sets(m)
            block[f"{fam}_m{m}"] = {**R.refs(data, fam, sets, 3), "table": R.table(data, fam, sets, 3)}
            t = block[f"{fam}_m{m}"]
            print(f"{bank} {fam}_m{m}: none {t['none_mean']:.1f}/{t['none_vote']:.1f} table {t['table']['acc']:.1f} known {t['oracle']:.1f} "
                  f"caught {t['table']['caught_faulty']:.2f} honest excluded {t['table']['caught_honest']:.2f}", flush=True)
    t0 = R.table(data, "f3_sat", torch.zeros(1, 8, dtype=torch.bool), 3)
    block["clean"] = t0
    print(f"{bank} clean: table {t0['acc']:.1f} honest excluded {t0['caught_honest']:.2f}; member acc {block['member_acc']}", flush=True)
    out[bank] = block
Path("results/tmlr_rep_imnet.json").write_text(json.dumps(out), encoding="utf-8")
