"""
main.py —— 定义卷积神经网络 VisionNet

这是整个项目的「骨架」。它只负责定义「图片进来，10 个类别的打分出去」这条通路，
不涉及数据加载、训练、评估。那些在 train.py 和 test.py 里。

阅读建议：先把 forward 里的 x.shape 打印出来，手算每一层的形状，见学习手册阶段 2。
"""

import torch
from torch import nn


class VisionNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            # ---------- 卷积块 1：3 通道 -> 64 通道，尺寸 32 -> 16 ----------
            nn.Conv2d(3, 64, 5, 1, 2),   # 64 个 5x5 卷积核，步长 1，填充 2（保持尺寸）
            nn.BatchNorm2d(64),          # 批量归一化：把输出拉回均值 0 方差 1，训练更稳
            nn.ReLU(),                   # 激活函数：负数归零，引入非线性
            nn.MaxPool2d(2),             # 2x2 池化：边长减半，保留最强特征

            # ---------- 卷积块 2：64 -> 64 通道，尺寸 16 -> 8 ----------
            nn.Conv2d(64, 64, 5, 1, 2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # ---------- 卷积块 3：64 -> 128 通道，尺寸 8 -> 4 ----------
            nn.Conv2d(64, 128, 5, 1, 2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # ---------- 卷积块 4：128 -> 128 通道，尺寸 4 -> 2 ----------
            nn.Conv2d(128, 128, 5, 1, 2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # ---------- 分类头：把特征图变成 10 个类别的打分 ----------
            nn.Flatten(),                # (N, 128, 2, 2) -> (N, 512)
            nn.Linear(128 * 2 * 2, 128),  # 512 -> 128。改上面任何一层池化，这里都要跟着改
            nn.ReLU(),
            nn.Dropout(0.5),             # 训练时随机丢弃一半神经元，抑制过拟合
            nn.Linear(128, 10),          # 10 个类别，输出的是 logits（未归一化的打分）
        )

    def forward(self, x):
        # nn.Sequential 已经把层的连接关系写死了，这里直接顺序执行即可
        x = self.model(x)
        return x


if __name__ == '__main__':
    # 简单验证：喂一个 64 张 32x32 彩色图的假 batch，看输出形状对不对
    model = VisionNet()
    x = torch.ones((64, 3, 32, 32))
    out = model(x)
    print("输入形状:", x.shape)
    print("输出形状:", out.shape)
    print("参数量:", f"{sum(p.numel() for p in model.parameters()):,}")
