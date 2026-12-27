"""直接使用官方 CIFAR-10 Python 版解压目录，不联网。"""
from pathlib import Path
import hashlib
import pickle
import numpy as np
import torch

CHECKS = dict(zip([f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"], [
    "c99cafc152244af753f735de768cd75f", "d4bba439e000b95fd0a9bffe97cbabec",
    "54ebc095f3ab1f0389bbae665268c751", "634d18415352ddfa80567beed471001a",
    "482c414d41f54cd18b22e5b47cb7c3cb", "40351d587109b95175f43aff81a1287e"]))
NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def load(path, cfg):
    root = Path(path)
    if (root / "cifar-10-batches-py").is_dir():
        root = root / "cifar-10-batches-py"
    xs, ys = [], []
    for name, digest in CHECKS.items():
        raw = (root / name).read_bytes()
        if hashlib.md5(raw).hexdigest() != digest:
            raise ValueError(f"请核对官方原始数据文件 {name}")
        item = pickle.loads(raw, encoding="bytes")
        xs.append(item[b"data"])
        ys.extend(item[b"labels"])
    x = np.concatenate(xs).reshape(-1, 3, 32, 32)
    y = np.array(ys, dtype=np.int64)
    rng = np.random.default_rng(3407)
    splits = {s: [] for s in ("train", "val", "test")}
    for c in range(10):
        ids = rng.permutation(np.flatnonzero(y[:50000] == c))
        test = rng.permutation(np.flatnonzero(y[50000:] == c)) + 50000
        # 小规模方案与完整方案共用相同的训练、验证和测试候选池
        splits["train"].extend(ids[:cfg["train"]//10])
        splits["val"].extend(ids[4500:4500+cfg["val"]//10])
        splits["test"].extend(test[:cfg["test"]//10])
    ids = {s: rng.permutation(rows) for s, rows in splits.items()}
    assert len(np.unique(np.concatenate(list(ids.values())))) == sum(cfg[s] for s in ids)
    data = {s: (torch.tensor(x[z], dtype=torch.float32).div_(255),
                torch.tensor(y[z])) for s, z in ids.items()}
    std, mean = torch.std_mean(data["train"][0], (0, 2, 3), correction=0, keepdim=True)
    for a, _ in data.values():
        a.sub_(mean).div_(std)
    perm = torch.randperm(1024, generator=torch.Generator().manual_seed(2718))
    return data, ids, perm, mean, std


def augment(x, gen):
    # 先补零、裁剪、翻转，再标准化。调用方传入还原为原始颜色的张量
    b = len(x)
    off = torch.randint(9, (2, b, 1, 1), generator=gen)
    flip = torch.rand((b, 1, 1), generator=gen) < .5
    cols = torch.arange(32)
    rows = cols[:, None] + off[0]
    cols = torch.where(flip, 31-cols, cols) + off[1]
    padded = torch.nn.functional.pad(x, (4, 4, 4, 4)).permute(0, 2, 3, 1)
    return padded[torch.arange(b)[:, None, None], rows, cols].permute(0, 3, 1, 2)


def spatial(x, perm):
    # 一个位置的 RGB 同步移动，所有集合及种子使用同一个排列
    if perm is not None:
        x = x.flatten(2).index_select(2, perm).view_as(x)
    return x.contiguous(memory_format=torch.channels_last)
