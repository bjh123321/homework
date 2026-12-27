# CIFAR-10 图像分类实验

比较多层感知机、卷积神经网络与视觉 Transformer。对同一组训练、验证和测试样本，分别改变像素邻接关系、卷积层数、通道数和恒等连接。每个配置从头训练三次，种子为 42、123、2026。

## 复现实测结果

在项目根目录打开 PowerShell。实测环境为 Windows、Python 3.11.18、PyTorch 2.15.0+cpu、7 个计算线程。若当前环境已经有 requirements.txt 中的依赖，可直接运行测试与训练。无需 torchvision。

```powershell
conda create -n mpg-ann python=3.11 -y
conda activate mpg-ann
python -m pip install -r requirements.txt
python -m unittest -v test_project
python run_all.py --profile cpu --device cpu --threads 7 --data "$HOME\Desktop\BJH\cifar-10-batches-py"
```

从[多伦多大学官网](https://www.cs.toronto.edu/~kriz/cifar.html)下载 CIFAR-10 Python 版并解压。默认读取当前用户桌面的 BJH/cifar-10-batches-py，也可用 --data 指定解压目录或其父目录。脚本先核对 5 个训练批次和 1 个测试批次的官方 MD5。仅使用可信来源的数据与自己生成的检查点。

| protocol.json 方案 | 训练 | 验证 | 测试 | 批大小 | 轮数 | 预热轮数 |
|---|---:|---:|---:|---:|---:|---:|
| cpu，报告实测 | 1,280 | 500 | 2,000 | 64 | 4 | 1 |
| full，扩展方案 | 45,000 | 5,000 | 10,000 | 128 | 100 | 5 |

两套方案独立存于 runs/cpu 和 runs/full。cpu 用于比较低样本、短训练条件下的学习表现，不能用于推断充分训练后的排名。full 的耗时显著增加。若使用 NVIDIA GPU，先在独立环境中按 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 选择合适的 CUDA 版本，保持相同的 PyTorch 主版本及其余依赖，然后运行以下命令。仅在 CPU 环境中执行过实测。

```powershell
python run_all.py --profile full --device cuda
```

## 分步执行

```powershell
python train.py --device cpu --ids E01 E02 E03
python plots.py --primary-only
python train.py --device cpu
python plots.py
python verify.py --all
```

- 未指定种子时依次使用全部三个种子。可用 --seeds 42 先做单次试跑。每轮保存 last.pt，中断后用相同配置重复命令可按轮恢复。含 result.json 的实验视为已完成，修改模型代码后请将原 runs 目录移到独立备份位置。
- plots.py 默认要求 39 次运行齐全。只绘制主模型需 E01 至 E03 的 9 次运行。只有绘图阶段需要 Matplotlib 和 scikit-learn，建议安装微软雅黑、黑体或 Noto Sans CJK SC。
- verify.py 检查各模型初始化、参数量、主要乘加运算数、划分和 MLP 置换恒等式。--all 会重新加载全部最佳权重，逐图复核分类概率和准确率。它不参与选择模型。
- 默认 cpu 方案采用单精度，CUDA 训练启用混合精度。设备、线程和库实现会影响数值及耗时。训练按轮重设伪随机流，数据增强和样本顺序独立于模型内部的随机操作。

## 实验编号

| 编号 | 模型 | 结构或对照 |
|---|---|---|
| E01 / E04 | MLP | 原图 / 置乱，3072 → 256 → 128 → 10 |
| E02 / E05 | CNN | 原图 / 置乱，15 层残差卷积 |
| E03 / E06 | ViT | 原图 / 置乱，4×4 分块，6 层，4 个头 |
| E07 / E08 | CNN | 9 层，普通 / 残差 |
| E09 / E02 | CNN | 15 层，普通 / 残差 |
| E10 / E11 | CNN | 27 层，普通 / 残差 |
| E12 / E13 | CNN | 9 层加宽、27 层缩窄，均有残差，参数量与 E02 接近 |

固定数据划分种子 3407，先从每类 5,000 张原训练图中划出 4,500 张训练候选和 500 张验证候选，再分别取前若干张。测试图仅取自官方测试集。仅训练集进行水平翻转和四周补零后的随机裁剪。训练集统计量用于所有集合。置乱组在增强之后按种子 2718 固定排列 1,024 个 RGB 位置。各组使用 AdamW、峰值学习率 0.001、权重衰减 0.0001、线性预热和余弦退火，以验证准确率最高的轮次选模，同分取较早者。

## 结果与核对方法

- manifest.json、split.npz 保存环境、方案、样本索引和排列。split 中测试索引为拼接索引，减 50000 后为官方测试批次中从 0 起的行号。
- 每个实验目录中的 epochs.csv 是逐轮原始日志，result.json 是最终指标，test.npz 包含测试行号、标签、概率与分类前特征。best.pt 保存验证集最优权重。
- tables/runs.csv、history.csv、summary.csv、paired.csv 分别汇总逐次结果、逐轮记录、组内统计和同种子差值。方差分母为 2。百分数作差得到百分点，配对方向为 left 减 right。
- class_counts.csv 按真实类别统计预测计数。cases.csv 的三位标记依次代表 MLP、CNN、ViT，每位表示该模型三个种子中至少两个分类正确。各组合取原始测试编号最小者作为示例，example_predictions.csv 给出各次预测与最大概率。
- architecture.csv 将乘加一次计作两次浮点运算，仅统计卷积、线性层、注意力矩阵乘法。train_s 累加训练循环耗时，包含数据增强和梯度记录，不含验证及写盘。eval_s 包含测试推理、特征收集与指标计算。
- figures 保存 PNG 和 PDF。t-SNE 使用种子 42，每类至多 200 张，轮廓系数用投影前特征计算。梯度图采用首层梯度的均方根，细线为各次运行，粗线为均值。

## 实现来源与引用

本项目在 ChatGPT Codex 辅助下编写。models.py 自行组合全连接层、卷积模块、Q/K/V 投影、多头注意力和编码器，未套用现成分类网络或预训练参数。dataset.py、train.py、metrics.py、plots.py、verify.py 实现数据处理、训练、统计、作图和核对逻辑。复用 PyTorch 的基础层、自动微分、交叉熵、AdamW 和混合精度，NumPy 的数组运算，Matplotlib 的绘图功能，以及 scikit-learn 的 t-SNE 与轮廓系数。测试中的 PyTorch 注意力函数仅用于独立校验。

1. Krizhevsky, A. [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/cifar.html). University of Toronto, 2009.
2. He, K. et al. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR, 2016.
3. Vaswani, A. et al. [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS, 2017.
4. Dosovitskiy, A. et al. [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929). ICLR, 2021.
5. Loshchilov, I. and Hutter, F. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). ICLR, 2019.
