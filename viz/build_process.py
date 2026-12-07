"""Data for the process page (viz/process/index.html): real test images and every node's real outputs.

    python viz/build_process.py

Writes viz/process/data.js (window.PROC) and viz/process/sprite.jpg. CPU only.
For each bank and each of N test images: the three most likely classes of every node with their
probabilities (clean input), and the top class and probability when the node's input is zeroed or
replaced by noise. Faults are composed in the page from these.
"""
import base64, json, pickle, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
N, COLS = 600, 30
ZH = ("苹果 观赏鱼 婴儿 熊 河狸 床 蜜蜂 甲虫 自行车 瓶子 碗 男孩 桥 公交车 蝴蝶 骆驼 罐头 城堡 毛毛虫 牛 椅子 黑猩猩 钟 云 蟑螂 沙发 螃蟹 鳄鱼 杯子 恐龙 "
      "海豚 大象 比目鱼 森林 狐狸 女孩 仓鼠 房子 袋鼠 键盘 台灯 割草机 豹 狮子 蜥蜴 龙虾 男人 枫树 摩托车 山 老鼠 蘑菇 橡树 橙子 兰花 水獭 棕榈树 梨 皮卡 松树 "
      "平原 盘子 罂粟花 豪猪 负鼠 兔子 浣熊 鳐鱼 公路 火箭 玫瑰 海 海豹 鲨鱼 鼩鼱 臭鼬 摩天楼 蜗牛 蛇 蜘蛛 松鼠 有轨电车 向日葵 甜椒 桌子 坦克 电话 电视 老虎 拖拉机 "
      "火车 鳟鱼 郁金香 乌龟 衣柜 鲸 柳树 狼 女人 蠕虫").split()
assert len(ZH) == 100

def b64(a): return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

with open(ROOT / "data/cifar-100-python/test", "rb") as f:
    te = pickle.load(f, encoding="latin1")
x = te["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
y_all = np.array(te["fine_labels"])
idx = np.random.default_rng(7).permutation(len(x))[:N]
rows = (N + COLS - 1) // COLS
sprite = np.zeros((rows * 32, COLS * 32, 3), np.uint8)
for j, i in enumerate(idx):
    sprite[(j // COLS) * 32:(j // COLS + 1) * 32, (j % COLS) * 32:(j % COLS + 1) * 32] = x[i]
Image.fromarray(sprite).save(ROOT / "viz/process/sprite.jpg", quality=93, subsampling=0)

banks = {}
for name, run in (("weak", "results/pilot_L20_s0"), ("strong", "results/strong_r18_s0")):
    raw = torch.load(ROOT / run / "logits_test.pt", map_location="cpu", weights_only=True)
    assert (raw["y"].numpy()[idx] == y_all[idx]).all()
    sel = torch.from_numpy(idx)
    p = raw["clean"][sel].float().softmax(-1)
    top = p.topk(3, dim=-1)
    out = {"topc": b64(top.indices.numpy().astype(np.uint8)), "topp": b64((top.values.numpy() * 255).round().astype(np.uint8))}
    for key, short in (("f1_zero", "z"), ("f2_noise", "n")):
        q = raw[key][sel].float().softmax(-1).max(-1)
        out[short + "c"] = b64(q.indices.numpy().astype(np.uint8))
        out[short + "p"] = b64((q.values.numpy() * 255).round().astype(np.uint8))
    full = raw["clean"].float().softmax(-1)
    out["single"] = round(100 * (full.argmax(-1) == raw["y"][:, None]).float().mean().item(), 1)
    out["conf"] = round(full.max(-1).values.mean().item(), 2)
    banks[name] = out
data = {"n": N, "cols": COLS, "classes": ZH, "labels": y_all[idx].tolist(), "banks": banks,
        "views": [[0, 0], [0, 6], [0, 12], [6, 0], [6, 12], [12, 0], [12, 6], [12, 12]], "viewSize": 20}
(ROOT / "viz/process/data.js").write_text("window.PROC = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";", encoding="utf-8")
print("wrote data.js", round((ROOT / "viz/process/data.js").stat().st_size / 1024), "KB; sprite", round((ROOT / "viz/process/sprite.jpg").stat().st_size / 1024), "KB;",
      {k: (v["single"], v["conf"]) for k, v in banks.items()})
