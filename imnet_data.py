"""ImageNetV2 (matched-frequency) for the pretrained banks of report/tmlr_plan.md, E1b.

    python imnet_data.py extract     # check the archive, extract it into its own new directory
    python imnet_data.py build       # decode, resize to 256 / centre-crop 224, write one uint8 tensor
    python imnet_data.py check       # class-mapping check with a pretrained resnet18 (validation split)

The archive is treated as untrusted data: every entry is checked before anything is written, only
the expected image files are extracted (tarfile's "data" filter), and no code is run from inside
the extraction directory.

Layout of the archive: <top>/<class index 0..999>/<10 jpeg files>. The folder name is the class
index in the standard ILSVRC-2012 order used by torchvision (verified by `check`).
Split: inside each class the file names are sorted as plain strings; the first 2 are validation
(2,000 images), the other 8 are test (8,000 images).
"""
from __future__ import annotations

import re
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent / "data" / "imagenetv2"
ARCHIVE = ROOT / "imagenetv2-matched-frequency.tar.gz"
EXTRACTED = ROOT / "extracted"
TENSOR = ROOT / "imagenetv2_mf_224_uint8.pt"
SOURCE_URL = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"
NUM_CLASSES, PER_CLASS, VAL_PER_CLASS = 1000, 10, 2
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
ENTRY = re.compile(r"^([^/\\]+)/(\d{1,3})/([^/\\]+\.(?:jpe?g|JPE?G))$")


def extract():
    if not ARCHIVE.exists():
        raise SystemExit(f"archive not found: {ARCHIVE}")
    if EXTRACTED.exists() and any(EXTRACTED.iterdir()):
        raise SystemExit(f"{EXTRACTED} already exists and is not empty; remove it first")
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    wanted, odd, tops, per_class = [], [], set(), {}
    # despite its name the file is a plain (uncompressed) pax tar; "r:*" accepts either form
    with tarfile.open(ARCHIVE, "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            name = m.name.lstrip("./")
            if m.isdir():
                if name.count("/") > 1 or ".." in name.split("/"):
                    odd.append((m.name, "unexpected directory"))
                continue
            match = ENTRY.match(name)
            if not m.isfile() or match is None or ".." in name.split("/") or name.startswith("/"):
                odd.append((m.name, "not a regular image file at <top>/<class>/<file>"))
                continue
            top, cls, fname = match.group(1), int(match.group(2)), match.group(3)
            if cls >= NUM_CLASSES or fname.startswith("._"):
                odd.append((m.name, "class out of range or resource-fork file"))
                continue
            tops.add(top)
            per_class[cls] = per_class.get(cls, 0) + 1
            wanted.append(m)
        print(f"archive entries: {len(members)}; image files accepted: {len(wanted)}; entries rejected: {len(odd)}")
        for name, why in odd[:20]:
            print(f"  rejected: {name!r} ({why})")
        counts = sorted(set(per_class.values()))
        print(f"top-level folders: {sorted(tops)}; classes: {len(per_class)}; images per class: {counts}")
        if len(tops) != 1 or len(per_class) != NUM_CLASSES or counts != [PER_CLASS]:
            raise SystemExit("the archive does not have the expected structure (1000 classes x 10 images); nothing extracted")
        tar.extractall(EXTRACTED, members=wanted, filter="data")
    print(f"extracted {len(wanted)} files into {EXTRACTED}")


def file_table() -> list[tuple[int, str]]:
    """(class index, path relative to EXTRACTED) for all images: classes ascending, names sorted as strings."""
    tops = [p for p in EXTRACTED.iterdir() if p.is_dir()]
    if len(tops) != 1:
        raise SystemExit(f"expected exactly one top-level folder in {EXTRACTED}, found {len(tops)}")
    rows = []
    for cls in range(NUM_CLASSES):
        folder = tops[0] / str(cls)
        names = sorted(p.name for p in folder.iterdir() if p.is_file())
        if len(names) != PER_CLASS:
            raise SystemExit(f"class folder {folder} holds {len(names)} files, expected {PER_CLASS}")
        rows += [(cls, f"{tops[0].name}/{cls}/{n}") for n in names]
    return rows


def _load(rel: str) -> np.ndarray:
    from PIL import Image
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF

    with Image.open(EXTRACTED / rel) as im:
        im = im.convert("RGB")
        im = TF.resize(im, 256, interpolation=InterpolationMode.BILINEAR)     # shorter side -> 256; PIL resize antialiases
        im = TF.center_crop(im, 224)
        return np.asarray(im, dtype=np.uint8)


def build():
    rows = file_table()
    with ThreadPoolExecutor(max_workers=16) as pool:
        arrays = list(pool.map(_load, [r for _, r in rows], chunksize=64))
    x = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()               # (10000, 3, 224, 224) uint8
    y = torch.tensor([c for c, _ in rows], dtype=torch.long)
    rank = torch.arange(len(rows)) % PER_CLASS                                           # position inside its class
    val_idx = torch.nonzero(rank < VAL_PER_CLASS).squeeze(1)
    test_idx = torch.nonzero(rank >= VAL_PER_CLASS).squeeze(1)
    torch.save({"x": x, "y": y, "val_idx": val_idx, "test_idx": test_idx, "files": [r for _, r in rows],
                "preprocess": "RGB; resize shorter side to 256 (bilinear, antialiased); centre crop 224; uint8",
                "source": SOURCE_URL}, TENSOR)
    print(f"wrote {TENSOR}: x {tuple(x.shape)} {x.dtype}, val {len(val_idx)}, test {len(test_idx)}, "
          f"mean pixel {x.float().mean().item():.1f}")


def load(split: str):
    """uint8 images (N, 3, 224, 224) and labels (N,) of 'val' or 'test', on the CPU."""
    d = torch.load(TENSOR, map_location="cpu", weights_only=True)
    idx = d[f"{split}_idx"]
    return d["x"][idx], d["y"][idx]


def normalize(x_uint8: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=x_uint8.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x_uint8.device).view(1, 3, 1, 1)
    return (x_uint8.float() / 255.0 - mean) / std


@torch.no_grad()
def check():
    """Which labelling makes a pretrained model accurate? Uses the validation split only."""
    from torchvision import models

    d = torch.load(TENSOR, map_location="cpu", weights_only=True)
    idx = d["val_idx"]
    x, y = d["x"][idx], d["y"][idx]
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).cuda().eval()
    pred = torch.cat([model(normalize(x[i:i + 100].cuda())).argmax(-1).cpu() for i in range(0, len(x), 100)])
    as_int = (pred == y).float().mean().item()
    # the alternative reading: folders taken in string order ("0", "1", "10", "100", ...), as ImageFolder would
    order = sorted(str(c) for c in range(NUM_CLASSES))
    lexi = torch.tensor([order.index(str(c)) for c in y.tolist()])
    as_lexi = (pred == lexi).float().mean().item()
    print(f"resnet18 on the {len(x)} validation images: folder name read as the class index -> {100 * as_int:.1f}% top-1; "
          f"folders read in string order (ImageFolder) -> {100 * as_lexi:.1f}%; chance is 0.1%")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"extract": extract, "build": build, "check": check}.get(cmd, lambda: print(__doc__))()
