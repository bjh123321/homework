"""生成论文插图与逐图诊断。图像读取 split.npz，绘图无需访问原始目录。"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","2")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import fontManager
from metrics import MAIN, SEEDS, ROOT, IDS, collect, cases, write_csv

C = ["#27698b", "#bb501f", "#36816e"]
LABEL = ["MLP","CNN","ViT"]
CN = ["飞机","汽车","鸟","猫","鹿","狗","蛙","马","船","卡车"]
fonts = {f.name for f in fontManager.ttflist}
plt.rcParams.update({"font.family": ["DejaVu Sans"] + [f for f in
    ["Microsoft YaHei","SimHei","Noto Sans CJK SC","PingFang SC","SimSun"] if f in fonts],
    "font.size":10, "axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#8c9ca5","axes.labelcolor":"#263c47","text.color":"#1c303a",
    "xtick.color":"#354b58","ytick.color":"#354b58","axes.unicode_minus":False,
    "pdf.fonttype":42,"axes.axisbelow":True})


def save(fig, folder, name):
    for ext in ("png","pdf"):
        fig.savefig(folder/"figures"/(name+"."+ext), dpi=250, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def series(d, key, field):
    return np.array([[row[field] for row in r["logs"]] for r in d[key]["runs"]])


def primary(d, folder):
    samples = np.load(folder/"split.npz")
    imgs = samples["samples"].transpose(0,2,3,1)
    y = d["E01"]["y"]
    fig, ax = plt.subplots(2,10,figsize=(8.2,1.9),layout="constrained")
    for c in range(10):
        im = imgs[np.flatnonzero(y==c)[0]]
        ax[0,c].set_title(CN[c],fontsize=10,pad=3)
        ax[0,c].imshow(im,interpolation="nearest")
        ax[1,c].imshow(im.reshape(-1,3)[samples["perm"]].reshape(32,32,3),interpolation="nearest")
    for a in ax.flat:
        a.axis("off")
    save(fig,folder,"samples")
    fig, ax = plt.subplots(1,2,figsize=(8.6,2.9),layout="constrained")
    for a,field,label in zip(ax,["train_loss","val_acc"],["训练交叉熵","验证准确率（%）"]):
        for i,key in enumerate(MAIN):
            arr = series(d,key,field)
            m,s = arr.mean(0),arr.std(0,ddof=1)
            x = np.arange(1,len(m)+1)
            a.plot(x,m,color=C[i],lw=2,marker="o" if len(m)<10 else None,label=LABEL[i],ms=4)
            a.fill_between(x,m-s,m+s,color=C[i],alpha=.10)
        a.set(xlabel="训练轮次",ylabel=label)
        if len(m)<10:
            a.set_xticks(x)
        a.grid(axis="y",alpha=.23)
    ax[0].legend(frameon=False,ncol=3,fontsize=9)
    save(fig,folder,"learning")
    fig, ax = plt.subplots(1,2,figsize=(8,2.45),layout="constrained")
    for a,field,label in zip(ax,["test","train_s"],["测试准确率（%）","累计训练时间（秒）"]):
        for i,k in enumerate(MAIN):
            v = [r["row"][field] for r in d[k]["runs"]]
            a.bar(i,np.mean(v),width=.55,color=C[i],alpha=.85)
            a.errorbar(i,np.mean(v),np.std(v,ddof=1),color="#162b37",capsize=4)
            a.text(i,np.mean(v)+np.std(v,ddof=1)+1,f"{np.mean(v):.2f}",ha="center")
        a.set_xticks(range(3),LABEL)
        a.set_ylim(0,a.get_ylim()[1]*1.18)
        a.set_ylabel(label)
        a.grid(axis="y",alpha=.25)
    save(fig,folder,"cost")
    fig,ax = plt.subplots(1,3,figsize=(10,3.6),layout="constrained")
    for i,k in enumerate(MAIN):
        cm = d[k]["cm"]
        rate = cm/cm.sum(1,keepdims=True)*100
        a=ax[i]
        a.imshow(rate,cmap="Blues",vmin=0,vmax=60)
        a.set_xticks(range(10), CN, rotation=60,fontsize=9)
        a.set_yticks(range(10), CN if not i else [""]*10,fontsize=9)
        a.set_title(LABEL[i])
        a.tick_params(length=0)
        for row,col in np.ndindex(rate.shape):
            v=rate[row,col]
            if v>=5 or row==col:
                a.text(col,row,f"{v:.0f}",color="white" if v>35 else "#172f3e",
                       ha="center",va="center",fontsize=8)
    save(fig,folder,"confusion")
    picks, code = cases(d, folder)
    index = samples["test"]-50000
    fig,axes=plt.subplots(1,len(picks),figsize=(8.2,2.25),squeeze=False,layout="constrained")
    output=[]
    for i,a in zip(picks,axes.flat):
        a.imshow(imgs[i],interpolation="nearest")
        a.axis("off")
        a.set_title(f"#{index[i]}   {CN[y[i]]}",fontsize=11)
        for j,k in enumerate(MAIN):
            row=dict(sample_id=index[i],actual=CN[y[i]],model=k)
            preds=d[k]["pred"][:,i]
            mode=np.bincount(preds,minlength=10).argmax()
            for n,seed in enumerate(SEEDS):
                row[f"pred_{seed}"]=CN[preds[n]]
                row[f"conf_{seed}"]=100*d[k]["conf"][n,i]
            output.append(row)
            label = CN[mode] if (preds==mode).sum()>=2 else "分歧"
            a.text(.5,-.13-j*.17,f"{LABEL[j]}   {label}",ha="center",va="center",
                   transform=a.transAxes,color=C[2] if label==CN[y[i]] else C[1],fontsize=10)
    write_csv(folder/"tables"/"example_predictions.csv",output)
    save(fig,folder,"examples")


def ablations(d,folder):
    fig,ax=plt.subplots(1,2,figsize=(8.5,3.05),layout="constrained")
    for a in ax:
        a.grid(axis="y",alpha=.23)
        a.set_ylabel("测试准确率（%）")
    for j,keys in enumerate([MAIN,("E04","E05","E06")]):
        vals=np.stack([d[k]["scores"] for k in keys])
        ax[0].bar(np.arange(3)+(j-.5)*.36,vals.mean(1),.34,yerr=vals.std(1,ddof=1),
                  color=C[j],label=["原图","固定置乱"][j],capsize=3)
    ax[0].set_xticks(range(3),LABEL)
    ax[0].set_ylim(0,ax[0].get_ylim()[1]*1.23)
    for j,keys in enumerate([("E07","E09","E10"),("E08","E02","E11"),("E12","E02","E13")]):
        vals=np.stack([d[k]["scores"] for k in keys])
        ax[1].errorbar([9,15,27],vals.mean(1),vals.std(1,ddof=1),color=C[j],
                       fmt=["o-","s-","^--"][j],label=["普通","残差","等预算残差"][j],capsize=3)
    ax[1].set_xticks([9,15,27],["9 层","15 层","27 层"])
    ax[1].set_ylim(ax[1].get_ylim()[0]-1,ax[1].get_ylim()[1]+7)
    for a in ax:
        a.legend(fontsize=8.5,ncol=3,loc="upper center",frameon=False,columnspacing=.8)
    save(fig,folder,"ablation")
    fig,ax=plt.subplots(1,3,figsize=(8.6,2.7),layout="constrained",sharey=True)
    for i,(k,r) in enumerate([("E07","E08"),("E09","E02"),("E10","E11")]):
        for j,key in enumerate([k,r]):
            arr=series(d,key,"first")
            x=np.arange(1,arr.shape[1]+1)
            ax[i].plot(x,arr.mean(0),color=C[j],label=["普通","残差"][j],lw=2)
            for v in arr:
                ax[i].plot(x,v,color=C[j],alpha=.23,lw=.75)
        ax[i].set_yscale("log")
        if len(x)<10:
            ax[i].set_xticks(x)
        ax[i].set_title(["9 层","15 层","27 层"][i],fontsize=11)
        ax[i].grid(axis="y",alpha=.23)
        ax[i].set_xlabel("训练轮次")
    ax[0].set_ylabel("首层梯度 RMS")
    ax[0].legend(frameon=False,fontsize=8)
    save(fig,folder,"gradients")


def project(folder):
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    from threadpoolctl import threadpool_limits
    fig, axes=plt.subplots(1,3,figsize=(9,3.3),layout="constrained")
    rows=[]
    # 同一批图像、同一种子。轮廓系数在投影前的特征空间计算
    with threadpool_limits(limits=2):
        for i,k in enumerate(MAIN):
            for seed in SEEDS:
                with np.load(folder/f"{k}_{seed}"/"test.npz") as p:
                    f,y=p["features"],p["y"]
                ids=np.concatenate([np.flatnonzero(y==c)[:200] for c in range(10)])
                f,y=f[ids],y[ids]
                rows.append(dict(model=k,seed=seed,silhouette=silhouette_score(f,y)))
                if seed!=42:
                    continue
                z=TSNE(n_components=2,perplexity=30,init="pca",random_state=42,
                       learning_rate="auto",max_iter=1000).fit_transform(f)
                a=axes[i]
                for c in range(10):
                    a.scatter(*z[y==c].T,s=5,alpha=.65,label=CN[c],color=plt.cm.tab10(c),linewidths=0)
                a.set_title(LABEL[i],fontsize=11)
                a.set_xticks([])
                a.set_yticks([])
                a.set_frame_on(False)
        axes[1].legend(loc="upper center",bbox_to_anchor=(.5,.015),ncol=10,markerscale=2.4,
                       frameon=False,fontsize=9,handletextpad=.05,columnspacing=.5)
    write_csv(folder/"tables"/"silhouette.csv",rows)
    save(fig,folder,"features")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--profile",choices=["cpu","full"],default="cpu")
    p.add_argument("--primary-only",action="store_true")
    p.add_argument("--skip-tsne",action="store_true")
    args=p.parse_args()
    folder=ROOT/"runs"/args.profile
    (folder/"figures").mkdir(exist_ok=True)
    d=collect(folder,MAIN if args.primary_only else IDS)
    primary(d,folder)
    if not args.primary_only:
        ablations(d,folder)
    if not args.skip_tsne:
        project(folder)
    print(folder)
