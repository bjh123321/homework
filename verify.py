"""结构、划分及训练结果复核。无网络请求，不训练参数。"""
import argparse
import copy
import json
import numpy as np
import torch
from torch import nn
from models import IDS, SEEDS, CNN_SPEC, build, Encoder, SHUFFLED
from dataset import load, spatial
from metrics import collect, write_csv, ROOT
from train import evaluate


@torch.no_grad()
def architecture(folder):
    rows = []
    x = torch.randn(2, 3, 32, 32)
    for key in IDS:
        torch.manual_seed(42)
        model = build(key).eval()
        counts = []
        def count(layer, inputs, output):
            # 每个输出元素的乘加次数，不计偏置、激活、池化及归一化
            if isinstance(layer, (nn.Conv2d,nn.Linear)):
                counts.append(output[0].numel()*layer.weight[0].numel())
            if isinstance(layer, Encoder):
                # QK 转置和注意力加权 V
                counts.append(2*64*64*128)
        hooks = [m.register_forward_hook(count) for m in model.modules()]
        z, h = model(x)
        for handle in hooks:
            handle.remove()
        assert z.shape == (2,10) and torch.isfinite(z).all()
        assert h.shape == (2,4*CNN_SPEC[key][1] if key in CNN_SPEC else 128)
        conv = sum(isinstance(m,nn.Conv2d) for m in model.modules())
        if key in CNN_SPEC:
            assert conv == CNN_SPEC[key][0]*6 + 3
        rows.append(dict(model=key, params=sum(p.numel() for p in model.parameters()),
                         conv_layers=conv, feature_dim=h.shape[1], mac=sum(counts),
                         flops=2*sum(counts)))
    for a,b in (("E07","E08"),("E09","E02"),("E10","E11"),
                ("E01","E04"),("E02","E05"),("E03","E06")):
        torch.manual_seed(42)
        plain = build(a).state_dict()
        torch.manual_seed(42)
        other = build(b).state_dict()
        assert plain.keys()==other.keys()
        assert all(torch.equal(plain[k],other[k]) for k in plain)
    write_csv(folder/"tables"/"architecture.csv",rows)


@torch.no_grad()
def spatial_check(folder, data, perm):
    assert torch.equal(perm.sort().values, torch.arange(1024))
    grid = perm.view(32,32)
    # 新图每一对横纵邻居在原图中的曼哈顿距离
    dist = []
    for axis in [0,1]:
        dist.append((torch.diff(grid//32,dim=axis).abs()+torch.diff(grid%32,dim=axis).abs()).flatten())
    dist = torch.cat(dist)
    rows = []
    for seed in SEEDS:
        model = build("E01").double().eval()
        model.load_state_dict(torch.load(folder/f"E01_{seed}/best.pt",map_location="cpu",weights_only=True))
        aligned = copy.deepcopy(model)
        # 输入列和首层权重列作相同重排，验证恒等式 W'Px=Wx
        cols = (perm[None,:]+torch.arange(3)[:,None]*1024).flatten()
        aligned.body[1].weight.copy_(model.body[1].weight[:,cols])
        delta = 0.
        changes = 0
        for part in data["test"][0].double().split(128):
            a = model(part)[0]
            b = aligned(spatial(part,perm))[0]
            delta = max(delta,(a-b).abs().max().item())
            changes += int((a.argmax(1)!=b.argmax(1)).sum())
        assert delta < 1e-10 and changes==0
        rows.append(dict(seed=seed, retained=int((dist==1).sum()), total=len(dist),
                         max_logit_diff=delta, changed=changes))
    write_csv(folder/"tables"/"permutation_check.csv",rows)
    print(rows)


def main():
    p = argparse.ArgumentParser()
    from pathlib import Path
    p.add_argument("--data", type=Path, default=Path.home()/"Desktop/BJH/cifar-10-batches-py")
    p.add_argument("--profile", choices=["cpu","full"], default="cpu")
    p.add_argument("--all", action="store_true", help="重新加载全部最优模型复核测试预测")
    args = p.parse_args()
    torch.set_num_threads(3)
    folder = ROOT/"runs"/args.profile
    (folder/"tables").mkdir(exist_ok=True)
    info = json.loads((folder/"manifest.json").read_text())
    data, ids, perm, mean, std = load(args.data,info["cfg"])
    saved = np.load(folder/"split.npz")
    for name,z in ids.items():
        assert np.array_equal(z,saved[name])
    assert np.array_equal(perm.numpy(),saved["perm"])
    assert np.allclose(mean.numpy(),saved["mean"]) and np.allclose(std.numpy(),saved["std"])
    architecture(folder)
    spatial_check(folder,data,perm)
    if args.all:
        summaries = collect(folder)
        device = torch.device(info["device"])
        torch.set_num_threads(info["threads"])
        for k in IDS:
            for r in summaries[k]["runs"]:
                path = folder/f"{k}_{r['row']['seed']}"
                net = build(k).to(device=device, memory_format=torch.channels_last)
                net.load_state_dict(torch.load(path/"best.pt",map_location=device,weights_only=True))
                acc, _, z, _ = evaluate(net,data["test"],perm if k in SHUFFLED else None,device)
                assert np.isclose(acc,r["row"]["test"])
                assert np.allclose(z.softmax(1).numpy(),r["prob"],atol=1e-5)
            print("OK",k,flush=True)
    print("Checks passed")


if __name__=="__main__":
    main()
