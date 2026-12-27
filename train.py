"""按组与种子独立训练。按轮原子保存，可重启。"""
import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dataset import load, augment, spatial
from models import build, IDS, SEEDS, SHUFFLED

ROOT = Path(__file__).resolve().parent


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, pair, perm, device):
    model.eval()
    x, labels = pair
    scores, features = [], []
    for part in x.split(128):
        logits, h = model(spatial(part, perm).to(device))
        scores.append(logits.cpu())
        features.append(h.cpu())
    z = torch.cat(scores)
    acc = 100 * int(z.argmax(1).eq(labels).sum()) / len(labels)
    return acc, nn.functional.cross_entropy(z, labels).item(), z, torch.cat(features)


def run(key, seed, folder, cfg, bundle, device):
    out = folder / f"{key}_{seed}"
    out.mkdir(exist_ok=True)
    if (out / "result.json").exists():
        return
    data, ids, permutation, mean, std = bundle
    perm = permutation if key in SHUFFLED else None
    torch.manual_seed(seed)
    model = build(key).to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if amp:
        torch.cuda.reset_peak_memory_stats()
    # 分别监测首、中、末层的权重梯度，CNN 使用卷积层
    layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if len(layers) < 3:
        layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    watch = [layers[i].weight for i in (0, len(layers)//2, -1)]
    last, best = out/"last.pt", out/"best.pt"
    history, top = [], -1
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optim"])
        scaler.load_state_dict(state["scaler"])
        history, top = state["history"], state["top"]
    x, y = data["train"]
    epochs, warm, batch = cfg["epochs"], cfg["warmup"], cfg["batch"]
    steps = math.ceil(len(y)/batch)
    print(f"Start {key} seed={seed}", flush=True)
    for ep in range(len(history), epochs):
        # 数据增强的随机流与网络内部 dropout 解耦
        gen = torch.Generator().manual_seed(seed*1000+ep)
        torch.manual_seed(seed*1000+ep+5000000)
        model.train()
        t0 = time.perf_counter()
        stats = torch.zeros(6, device=device)
        for j, idx in enumerate(torch.randperm(len(y), generator=gen).split(batch)):
            u = ep + (j+1)/steps
            scale = u/warm if u <= warm else .5*(1+math.cos(math.pi*(u-warm)/(epochs-warm)))
            opt.param_groups[0]["lr"] = lr = .001 * scale
            im = (augment(x[idx]*std+mean, gen)-mean)/std
            xb, yb = spatial(im, perm).to(device), y[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits, _ = model(xb)
                loss = nn.functional.cross_entropy(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad = [w.grad.detach().norm()/math.sqrt(w.numel()) for w in watch]
            total = torch.stack([p.grad.detach().norm() for p in model.parameters()
                                 if p.grad is not None]).norm()
            stats += torch.stack([loss.detach()*len(idx), logits.argmax(1).eq(yb).sum(),
                                  *grad, total])
            scaler.step(opt)
            scaler.update()
        loss_sum, correct, first, mid, end, norm = stats.tolist()
        elapsed = time.perf_counter()-t0
        val, vl, _, _ = evaluate(model, data["val"], perm, device)
        row = dict(epoch=ep+1, lr=lr, seconds=elapsed, train_loss=loss_sum/len(y),
                   train_acc=100*correct/len(y), val_acc=val, val_loss=vl,
                   first=first/steps, middle=mid/steps, last=end/steps, grad_norm=norm/steps)
        if not all(math.isfinite(v) for v in row.values()):
            raise FloatingPointError(row)
        history.append(row)
        # 验证集最优，若相同则取更早一轮
        if val > top:
            top = val
            save(model.state_dict(), best)
        with (out/"epochs.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row)
            writer.writeheader()
            writer.writerows(history)
        save(dict(model=model.state_dict(), optim=opt.state_dict(), scaler=scaler.state_dict(),
                  history=history, top=top), last)
        print(f"{key}/{seed} {ep+1}/{epochs} val={val:.2f} train_s={elapsed:.2f}", flush=True)
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    # 选定权重后才使用测试集
    start = time.perf_counter()
    acc, loss, z, h = evaluate(model, data["test"], perm, device)
    seconds = time.perf_counter()-start
    train_acc = evaluate(model, data["train"], perm, device)[0]
    np.savez_compressed(out/"test.npz", index=ids["test"]-50000, y=data["test"][1].numpy(),
                        prob=z.softmax(-1).numpy(), features=h.numpy())
    result = dict(model=key, seed=seed, params=sum(p.numel() for p in model.parameters()),
                  epoch=max(history, key=lambda r:r["val_acc"])["epoch"], val=top,
                  train=train_acc, test=acc, loss=loss, train_s=sum(r["seconds"] for r in history),
                  eval_s=seconds, peak_mb=torch.cuda.max_memory_allocated()/2**20 if amp else None)
    tmp = out/"result.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(out/"result.json")
    print(f"Done {key}/{seed} test={acc:.2f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path.home()/"Desktop/BJH/cifar-10-batches-py")
    p.add_argument("--profile", choices=["cpu", "full"], default="cpu")
    p.add_argument("--ids", nargs="+", choices=IDS, default=IDS)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu" if not torch.cuda.is_available() else "cuda")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    cfg = json.loads((ROOT/"protocol.json").read_text())[args.profile]
    folder = ROOT/"runs"/args.profile
    folder.mkdir(parents=True, exist_ok=True)
    info = dict(cfg=cfg, torch=str(torch.__version__), python=platform.python_version(),
                numpy=np.__version__, device=str(device), threads=args.threads)
    manifest = folder/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != info:
        raise ValueError("配置或环境不一致，请先备份并移走旧的输出目录")
    manifest.write_text(json.dumps(info, indent=2))
    bundle = load(args.data, cfg)
    data, ids, perm, mean, std = bundle
    np.savez(folder/"split.npz", **ids, perm=perm.numpy(), mean=mean.numpy(), std=std.numpy(),
             samples=(data["test"][0]*std+mean).mul(255).round().byte().numpy())
    for key in args.ids:
        for seed in args.seeds:
            run(key, seed, folder, cfg, bundle, device)


if __name__ == "__main__":
    main()
