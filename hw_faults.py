"""Hardware-style faults for the frozen direction modules (report/tmlr_plan.md, section 6).

Everything here works on a DirectionBank (models.py) without changing it:
  forward_bank    the same computation as DirectionBank.forward, with a hook after each of the 6 ReLUs
  run_bank        inference with a chosen compute precision: float32, bf16 autocast, or float16
  bit flips       float32 storage (robust_cache.bitflip_copy), float16 storage, int8 storage,
                  and an exact number of flips per module restricted to a group of bits / of layers
  range restriction   per-module, per-ReLU clamp to the largest fault-free activation (Ranger-style)
  Transient       per-image bit flips in the activations of one module
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from data import NUM_CLASSES, NUM_DIR, views
from models import DirectionBank
from robust_cache import bitflip_copy  # noqa: F401  (re-exported: float32 storage, same seeds as bitflip.json)

DEV = "cuda"
SITES = 6                                              # ReLU outputs per module
QUANT = ("stem", "r1a", "r1b", "down", "r2a", "r2b", "head")   # tensors whose weights are quantised to int8
LAYER_GROUPS = {
    "stem": ["stem.weight"],
    "convs": ["r1a.weight", "r1b.weight", "down.weight", "r2a.weight", "r2b.weight"],
    "bn": [f"{n}_bn.{k}" for n in ("stem", "r1a", "r1b", "down", "r2a", "r2b") for k in ("weight", "bias")],
    "head": ["head.weight", "head.bias"],
}
BIT_GROUPS = {
    "sign": [31], "exp_top": [30], "exp_27_29": [27, 28, 29], "exp_23_26": [23, 24, 25, 26],
    "man_12_22": list(range(12, 23)), "man_0_11": list(range(0, 12)),
}


def load_bank(run_dir: Path):
    layout = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["layout"]
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ckpt = torch.load(run_dir / "ckpt.pt", map_location=DEV, weights_only=True)
    model = DirectionBank(NUM_DIR, NUM_CLASSES).to(DEV).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    return model.eval(), layout


def forward_bank(model: DirectionBank, v: torch.Tensor, post=None) -> torch.Tensor:
    """DirectionBank.forward with post(site, tensor) applied to the output of every ReLU (site 0..5)."""
    b = v.shape[0]
    f = (lambda i, t: t) if post is None else post
    x = v.reshape(b, -1, v.shape[-2], v.shape[-1]).contiguous(memory_format=torch.channels_last)
    x = f(0, F.relu(model.stem_bn(model.stem(x))))
    y = f(1, F.relu(model.r1a_bn(model.r1a(x))))
    x = f(2, F.relu(x + model.r1b_bn(model.r1b(y))))
    x = f(3, F.relu(model.down_bn(model.down(x))))
    y = f(4, F.relu(model.r2a_bn(model.r2a(x))))
    x = f(5, F.relu(x + model.r2b_bn(model.r2b(y))))
    feat = x.mean(dim=(2, 3))
    return model.head(feat.unsqueeze(-1)).view(b, model.num_dir, model.num_classes)


@torch.no_grad()
def run_bank(model, x: torch.Tensor, layout: int, compute: str = "fp32", post=None, batch: int = 250, begin=None) -> torch.Tensor:
    """x: normalised images (N, 3, 32, 32), float32. Returns float32 logits (N, 8, C), possibly non-finite.

    compute: 'fp32' (no autocast), 'bf16' (autocast, as cache_logits.py does), 'fp16' (model already .half()).
    begin(a, b) is called before each batch so that a stateful hook knows which images are in flight."""
    out = []
    for i in range(0, len(x), batch):
        j = min(i + batch, len(x))
        v = views(x[i:j], layout)
        if begin is not None:
            begin(i, j)
        if compute == "bf16":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = forward_bank(model, v, post)
        elif compute == "fp16":
            z = forward_bank(model, v.half(), post)
        else:
            z = forward_bank(model, v, post)
        out.append(z.float())
    return torch.cat(out)


def clamp_logits(z: torch.Tensor) -> torch.Tensor:
    """The same replacement of non-finite logits as cache_logits.py and robust_cache.py."""
    return torch.nan_to_num(z, nan=0.0, posinf=3e4, neginf=-3e4).clamp(-3e4, 3e4)


def classify(z: torch.Tensor, y: torch.Tensor, clean_acc: torch.Tensor) -> tuple[list[dict], torch.Tensor]:
    """Per module: detectable (>= 1% of outputs non-finite) / silent (finite, accuracy down >= 5 points) / harmless.

    Same definitions as robust_cache.py. Returns the rows and the clamped logits (N, 8, C)."""
    finite = torch.isfinite(z).all(-1)
    zc = clamp_logits(z)
    p = zc.softmax(-1)
    rows = []
    for d in range(z.shape[1]):
        f = finite[:, d]
        nonfinite = 1 - f.float().mean().item()
        if f.any():
            acc = (p[f, d].argmax(-1) == y[f]).float().mean().item()
            conf = p[f, d].max(-1).values.mean().item()
        else:
            acc, conf = float("nan"), float("nan")
        if nonfinite >= 0.01:
            cat = "detectable"
        elif acc <= clean_acc[d].item() - 0.05:
            cat = "silent"
        else:
            cat = "harmless"
        rows.append({"direction": d, "nonfinite": round(nonfinite, 4), "acc_finite": None if acc != acc else round(acc, 4),
                     "conf_finite": None if conf != conf else round(conf, 4), "clean_acc": round(clean_acc[d].item(), 4),
                     "category": cat})
    return rows, zc


# ---------------------------------------------------------------- bit flips in stored weights

def xor_bits(ints: torch.Tensor, idx: torch.Tensor, bit: torch.Tensor, nbits: int) -> None:
    """Flip bit[i] of element idx[i] of a flat integer tensor, exactly (an element hit twice on the same
    bit is left unchanged, two different bits of one element are both flipped)."""
    top = nbits - 1
    for b in bit.unique().tolist():
        elems, counts = idx[bit == b].unique(return_counts=True)
        elems = elems[counts % 2 == 1]
        m = -(2 ** top) if b == top else (1 << b)
        ints[elems] = ints[elems] ^ torch.tensor(m, dtype=ints.dtype)


def _random_flips(ints: torch.Tensor, nbits: int, ber: float, gen: torch.Generator) -> int:
    n_bits = ints.numel() * nbits
    k = int(torch.poisson(torch.tensor(float(n_bits) * ber), generator=gen).item())
    if k:
        pos = torch.randint(0, n_bits, (k,), generator=gen)
        xor_bits(ints, pos // nbits, pos % nbits, nbits)
    return k


def flip_fp16(model_half, ber: float, seed: int):
    """Every bit of every float16 parameter is flipped independently with probability ber."""
    bad = copy.deepcopy(model_half)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in bad.parameters():
            ints = p.detach().cpu().contiguous().view(-1).view(torch.int16).clone()
            if _random_flips(ints, 16, ber, gen):
                p.copy_(ints.view(torch.float16).view(p.shape).to(p.device))
    return bad


def quantize_int8(model):
    """Symmetric int8 quantisation of the convolution and classifier weights, one scale per module and
    tensor (scale = max|w| / 127). BatchNorm parameters and the classifier bias stay float32.
    Returns the quantised model (weights replaced by their dequantised values) and the integer state."""
    q_model, state = copy.deepcopy(model), {}
    with torch.no_grad():
        for name in QUANT:
            w = getattr(q_model, name).weight
            flat = w.detach().reshape(NUM_DIR, -1)
            scale = flat.abs().amax(1, keepdim=True) / 127.0
            q = torch.round(flat / scale).clamp(-127, 127).to(torch.int8)
            state[name] = (q.cpu(), scale.cpu())
            w.copy_((q.float() * scale).view(w.shape))
    return q_model, state


def flip_int8(q_model, state: dict, ber: float, seed: int):
    """Every bit of every int8 weight is flipped independently with probability ber, then dequantised."""
    bad = copy.deepcopy(q_model)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name in QUANT:
            q, scale = state[name]
            ints = q.clone().view(-1)
            if _random_flips(ints, 8, ber, gen):
                w = getattr(bad, name).weight
                w.copy_((ints.view(q.shape).float() * scale).view(w.shape).to(w.device))
    return bad


def int8_bits_per_module(state: dict) -> int:
    return sum(q.shape[1] for q, _ in state.values()) * 8


def flip_exact(model, n_flips: int, bits: list[int], param_names: list[str] | None, seed: int):
    """Exactly n_flips distinct (element, bit) flips in EACH module's float32 parameters; the element is
    uniform over the module's parameters named in param_names (all parameters if None), the bit uniform
    over `bits`."""
    bad = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    params = [(n, p) for n, p in bad.named_parameters() if param_names is None or n in param_names]
    ints = [p.detach().cpu().contiguous().view(-1).view(torch.int32).clone().view(NUM_DIR, -1) for _, p in params]
    cum = torch.tensor([t.shape[1] for t in ints]).cumsum(0)
    total = int(cum[-1])
    bits_t = torch.tensor(bits)
    for d in range(NUM_DIR):
        chosen: set[tuple[int, int]] = set()
        while len(chosen) < n_flips:
            e = int(torch.randint(0, total, (1,), generator=gen))
            b = int(bits_t[torch.randint(0, len(bits), (1,), generator=gen)])
            chosen.add((e, b))
        for e, b in chosen:
            ti = int(torch.searchsorted(cum, torch.tensor(e), right=True))
            local = e - (int(cum[ti - 1]) if ti else 0)
            m = -(2 ** 31) if b == 31 else (1 << b)
            ints[ti][d, local] = ints[ti][d, local] ^ torch.tensor(m, dtype=torch.int32)
    with torch.no_grad():
        for (_, p), t in zip(params, ints):
            p.copy_(t.reshape(-1).view(torch.float32).view(p.shape).to(p.device))
    return bad


# ---------------------------------------------------------------- range restriction

@torch.no_grad()
def ranger_bounds(model, x_train: torch.Tensor, layout: int, batch: int = 250) -> torch.Tensor:
    """(6, 8): the largest fault-free activation of every module after every ReLU."""
    bounds = torch.zeros(SITES, NUM_DIR, device=DEV)

    def post(i, t):
        b, c = t.shape[0], t.shape[1]
        bounds[i] = torch.maximum(bounds[i], t.reshape(b, NUM_DIR, c // NUM_DIR, -1).amax(dim=(0, 2, 3)))
        return t

    run_bank(model, x_train, layout, "fp32", post, batch)
    return bounds


def ranger_post(bounds: torch.Tensor):
    """Hook: NaN becomes 0, then every activation is clamped to [0, the module's fault-free maximum]."""
    def post(i, t):
        c = t.shape[1]
        cap = bounds[i].repeat_interleave(c // NUM_DIR).view(1, c, 1, 1)
        return torch.minimum(torch.nan_to_num(t, nan=0.0), cap)
    return post


# ---------------------------------------------------------------- transient faults in activations

class Transient:
    """For every image: one module is faulty, and n_flips bits of its post-ReLU activations are flipped.

    Each flip picks one element uniformly among ALL post-ReLU activations of that module (the six
    feature maps together) and one of the 32 bits of its float32 value uniformly."""

    def __init__(self, n: int, layout: int, n_flips: int, seed: int, width: int = 64):
        gen = torch.Generator(device=DEV).manual_seed(seed)
        half = layout // 2
        self.ch = torch.tensor([width] * 3 + [2 * width] * 3, device=DEV)
        self.side = torch.tensor([layout] * 3 + [half] * 3, device=DEV)
        sizes = self.ch * self.side * self.side
        cum = sizes.cumsum(0)
        self.per_module = int(cum[-1])
        self.module = torch.randint(0, NUM_DIR, (n,), device=DEV, generator=gen)
        elem = torch.randint(0, self.per_module, (n, n_flips), device=DEV, generator=gen)
        self.bit = torch.randint(0, 32, (n, n_flips), device=DEV, generator=gen)
        self.site = torch.searchsorted(cum, elem, right=True)
        local = elem - (cum - sizes)[self.site]
        hw = (self.side * self.side)[self.site]
        self.c = local // hw
        self.h = (local % hw) // self.side[self.site]
        self.w = (local % hw) % self.side[self.site]
        self.was_zero = torch.zeros(n, n_flips, dtype=torch.bool, device=DEV)
        self.a = self.b = 0

    def begin(self, a: int, b: int) -> None:
        self.a, self.b = a, b

    def post(self, i: int, t: torch.Tensor) -> torch.Tensor:
        sel = self.site[self.a:self.b] == i
        if not sel.any():
            return t
        img, f = sel.nonzero(as_tuple=True)
        gi = img + self.a
        ch = self.module[gi] * (t.shape[1] // NUM_DIR) + self.c[gi, f]
        hh, ww = self.h[gi, f], self.w[gi, f]
        vals = t[img, ch, hh, ww].contiguous()
        self.was_zero[gi, f] = vals == 0
        bits = self.bit[gi, f]
        mask = torch.where(bits == 31, torch.full_like(bits, -(2 ** 31)), torch.ones_like(bits) << bits).to(torch.int32)
        t[img, ch, hh, ww] = (vals.view(torch.int32) ^ mask).view(torch.float32)
        return t
