"""从逐图预测重算指标。所有准确率、查准率、召回率和 F1 均用百分数。"""
import csv
import json
from pathlib import Path
import numpy as np

SEEDS = (42, 123, 2026)
MAIN = ("E01", "E02", "E03")
IDS = tuple(f"E{i:02d}" for i in range(1, 14))
PAIRS = {
    "spatial_mlp": ("E01", "E04"), "spatial_cnn": ("E02", "E05"),
    "spatial_vit": ("E03", "E06"), "skip9": ("E08", "E07"),
    "skip15": ("E02", "E09"), "skip27": ("E11", "E10"),
    "plain15-9": ("E09", "E07"), "plain27-15": ("E10", "E09"),
    "res15-9": ("E02", "E08"), "res27-15": ("E11", "E02"),
    "budget15-9": ("E02", "E12"), "budget27-15": ("E13", "E02"),
    "cnn-mlp": ("E02", "E01"), "cnn-vit": ("E02", "E03"),
}
ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def classify(y, prob):
    pred = prob.argmax(1)
    cm = np.bincount(y*10+pred, minlength=100).reshape(10, 10)
    tp = np.diag(cm)
    prec = tp / np.maximum(1, cm.sum(0))
    rec = tp / np.maximum(1, cm.sum(1))
    f1 = 2*tp / np.maximum(1, cm.sum(0)+cm.sum(1))
    return cm, dict(precision=100*prec.mean(), recall=100*rec.mean(), f1=100*f1.mean())


def stat(vals):
    return dict(mean=np.mean(vals), var=np.var(vals, ddof=1), sd=np.std(vals, ddof=1))


def collect(folder, keys=IDS):
    cfg = json.loads((folder/"manifest.json").read_text())["cfg"]
    table = folder/"tables"
    table.mkdir(exist_ok=True)
    split = np.load(folder/"split.npz")
    rows, epoch_rows, summary, contrasts, classes = [], [], [], [], []
    data = {}
    for key in keys:
        runs = []
        for seed in SEEDS:
            path = folder/f"{key}_{seed}"
            if not (path/"result.json").exists():
                raise RuntimeError(f"未完成 {key}/{seed}，请先执行 train.py")
            r = json.loads((path/"result.json").read_text())
            assert (r["model"], r["seed"]) == (key, seed)
            with (path/"epochs.csv").open() as f:
                logs = [{k: float(v) for k, v in line.items()} for line in csv.DictReader(f)]
            assert len(logs) == cfg["epochs"]
            assert max(logs, key=lambda e: e["val_acc"])["epoch"] == r["epoch"]
            for row in logs:
                epoch_rows.append(dict(model=key, seed=seed, **row))
            with np.load(path/"test.npz") as p:
                y, prob = p["y"], p["prob"]
                assert np.array_equal(p["index"], split["test"]-50000)
                assert np.array_equal(np.bincount(y), np.full(10, cfg["test"]//10))
                assert np.allclose(prob.sum(1), 1., atol=1e-5)
                assert np.isclose(np.mean(prob.argmax(1)==y)*100, r["test"])
                if runs:
                    assert np.array_equal(y, runs[0]["y"])
                if data:
                    assert np.array_equal(y, data[keys[0]]["y"])
                cm, extra = classify(y, prob)
                r.update(extra, gap=r["train"]-r["test"], throughput=len(y)/r["eval_s"])
                for c in range(10):
                    classes.append(dict(model=key,seed=seed,label=c,
                                        recall=100*cm[c,c]/cm[c].sum(),
                                        **{f"pred_{i}":v for i,v in enumerate(cm[c])}))
                rows.append(r)
                runs.append(dict(row=r, logs=logs, y=y, prob=prob, cm=cm))
        group = dict(model=key, params=r["params"])
        for k in ["test","train","gap","loss","precision","recall","f1","train_s","eval_s","throughput"]:
            for metric, v in stat([a["row"][k] for a in runs]).items():
                group[k+"_"+metric] = float(v)
        for s, a in zip(SEEDS, runs):
            group[f"seed_{s}"] = a["row"]["test"]
        summary.append(group)
        data[key] = dict(runs=runs, summary=group, y=y, cm=np.mean([a["cm"] for a in runs], 0),
                         scores=np.array([a["row"]["test"] for a in runs]),
                         pred=np.array([a["prob"].argmax(1) for a in runs]),
                         conf=np.array([a["prob"].max(1) for a in runs]))
    for name, (a,b) in PAIRS.items():
        if a not in data or b not in data:
            continue
        diff = data[a]["scores"]-data[b]["scores"]
        contrasts.append(dict(contrast=name, left=a, right=b, **stat(diff),
                              **{f"seed_{s}":v for s,v in zip(SEEDS,diff)}))
    for name, contents in [("runs",rows),("history",epoch_rows),("summary",summary),
                           ("paired",contrasts),("class_counts",classes)]:
        if contents:
            write_csv(table/(name+".csv"), contents)
    return data


def cases(data, folder):
    # 对每张图像、每个模型，以三个种子中至少两个是否预测正确分组
    y = data["E01"]["y"]
    correct = np.stack([(data[k]["pred"] == y).sum(0) >= 2 for k in MAIN])
    code = correct.T @ np.array([4, 2, 1])
    index = np.load(folder/"split.npz")["test"]-50000
    chosen, rows = [], []
    for group in range(8):
        members = np.flatnonzero(code == group)
        if not len(members):
            continue
        # 从每种组合选择原测试集编号最小的一个，避免挑选有利的个例
        i = members[index[members].argmin()]
        if group in (3, 5, 6, 0):
            chosen.append(i)
        rows.append(dict(pattern=f"{group:03b}", count=len(members),
                         sample_id=index[i], y=y[i], **{f"{k}_{s}":data[k]["pred"][j,i]
                         for k in MAIN for j,s in enumerate(SEEDS)}))
    write_csv(folder/"tables"/"cases.csv", rows)
    return chosen, code
