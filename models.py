"""CIFAR-10 分类模型。卷积模块、注意力和编码器直接由基础算子组成。"""
import torch
from torch import nn

SEEDS = (42, 123, 2026)
IDS = tuple(f"E{i:02d}" for i in range(1, 14))
# 每阶段模块数、第一阶段通道数、是否相加
CNN_SPEC = {
    "E02": (2, 32, True),  "E05": (2, 32, True),
    "E07": (1, 32, False), "E08": (1, 32, True),
    "E09": (2, 32, False), "E10": (4, 32, False),
    "E11": (4, 32, True),  "E12": (1, 45, True), "E13": (4, 23, True),
}
SHUFFLED = {"E04", "E05", "E06"}


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Flatten(), nn.Linear(3072, 256), nn.GELU(), nn.Dropout(.1),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(.1))
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        # 同时返回分类分数和可用于可视化的特征
        h = self.body(x)
        return self.head(h), h


def conv(a, b, k=3):
    return nn.Sequential(nn.Conv2d(a, b, k, padding=k//2, bias=False),
                         nn.BatchNorm2d(b))


class Block(nn.Module):
    def __init__(self, c, residual):
        super().__init__()
        self.residual = residual
        self.branch = nn.Sequential(conv(c, c), nn.ReLU(), conv(c, c))

    def forward(self, x):
        # 两组共用相同的卷积路径，唯一差别为是否加入恒等映射
        y = self.branch(x)
        return torch.relu(y + x if self.residual else y)


class CNN(nn.Module):
    def __init__(self, n, width, residual):
        super().__init__()
        layers = [conv(3, width), nn.ReLU()]
        for stage in range(3):
            c = width * 2**stage
            if stage:
                layers.extend([nn.MaxPool2d(2), conv(c//2, c, 1), nn.ReLU()])
            layers.extend(Block(c, residual) for _ in range(n))
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(c, 10)

    def forward(self, x):
        h = self.body(x).mean((2, 3))
        return self.head(h), h


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384)
        self.out = nn.Sequential(nn.Linear(128, 128), nn.Dropout(.1))
        self.ff = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256),
                                nn.GELU(), nn.Dropout(.1),
                                nn.Linear(256, 128), nn.Dropout(.1))

    def forward(self, x):
        # 每个注意力头使用 32 维特征，softmax 对键所在维度归一化
        b, n, _ = x.shape
        z = self.qkv(self.norm1(x)).reshape(b, n, 3, 4, 32)
        q, k, v = z.permute(2, 0, 3, 1, 4).unbind(0)
        a = ((q @ k.transpose(-1, -2)) / (32 ** .5)).softmax(-1)
        h = (a @ v).transpose(1, 2).reshape(b, n, 128)
        x = x + self.out(h)
        return x + self.ff(x)


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        # 步长等于核大小，相当于对每个无重叠图像块做共享线性投影
        self.patch = nn.Conv2d(3, 128, 4, 4)
        self.pos = nn.Parameter(torch.randn(1, 64, 128) * .02)
        self.blocks = nn.Sequential(*(Encoder() for _ in range(6)), nn.LayerNorm(128))
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        h = self.blocks(tokens + self.pos).mean(1)
        return self.head(h), h


def build(key):
    if key in ("E01", "E04"):
        return MLP()
    if key in ("E03", "E06"):
        return ViT()
    return CNN(*CNN_SPEC[key])
