"""
也就是说，这个项目的 main 里定义的是一个模型类（子类），
在 self.model 这个模型对象其实是由 Sequential
串联起来的许许多多的模型对象组成的模型对象，而 forward
负责给模型输入，返回输出吗。

一个模型接收上一个模型的输入，其输入被下一个模型接收，
Sequential() 建立顺序模型执行流，并将其抽象为一个模型。

那么这个模块为什么叫 main，叫 model 不是更好？
"""

"""
在以上的理解中，Squential 中的那些顺序的小模型对象叫做
子模块（submodule）或层（Layer），都是 nn.Model 的实例
"""

import torch
from torch import nn


class VisionNet(nn.Module):
    def __init__(self):
        super().__init__()

        """ 卷积块：
        每过一块，长宽减半、通道翻倍。这背后是一个核心思想——用空间换语义：
        尺寸变小 = 位置信息越来越不重要（猫在左上还是右下都是猫）
        通道变多 = 每一层能表达的特征种类越来越多
        通道数变化：3 -> 64 -> 64 -> 128 -> 128
        # TODO (通道数为什么要这样变化) 
        """

        """ 批量归一化：# TODO
        是一种用于加速深层神经网络训练的技术。
        它通过在每一层的输入数据上进行归一化处理，
        使得数据分布更加稳定，从而提高训练速度和模型的泛化能力。
        """

        self.model = nn.Sequential(
            # ---------- 卷积块 1：3 通道 -> 64 通道，尺寸 32 -> 16 ----------
            nn.Conv2d(3, 64, 5, 1, 2),   # 64 个 5x5 卷积核，步长 1，填充 2（保持尺寸）
            nn.BatchNorm2d(64),          # 批量归一化：把输出拉回均值 0 方差 1，训练更稳 # TODO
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
            # 全连接层只接收一维向量，而卷积的输出是三维的，(通道, 高, 宽)
            nn.Flatten(),                # (N, 128, 2, 2) -> (N, 512)
            nn.Linear(128 * 2 * 2, 128),  # 512 -> 128。改上面任何一层池化，这里都要跟着改
            nn.ReLU(),
            nn.Dropout(0.5),             # 训练时随机丢弃一半神经元，抑制过拟合
            nn.Linear(128, 10),          # 10 个类别，输出的是 logits（未归一化的打分）
        )

        """
        卷积层 * 4 + 全连接层 * 1

        每个卷积块包含 4 层：
            卷积层：卷积操作、变化通道
            批量归一化（batchnorm）：用于加速卷积神经网络的训练 ？ （类似地，全连接神经网络用 dropout）
            激活函数：使用 ReLU 函数，负值归零，正值不变，引入非线性（线性层和线性层之间直接叠加没有意义，可以直接用一个线性层代替，在中间引入非线性层才有意义）
            池化层：图片长宽缩小一半，保留最重要的特征
        全连接层包含 5 层：
            摊平卷积层输出的三维张量，因为全连接层只能接受一维的
            全连接层
            激活函数
            dropout：为了防止神经网络过拟合（差不多是死记硬背的意思？），节点会在每次训练过程中以一定概率关闭，全连接神经网络专用，类似 CNN 的 batchnorm
            全连接层
        """

    def forward(self, x):  # TODO
        # nn.Sequential 已经把层的连接关系写死了，这里直接顺序执行即可
        x = self.model(x)
        return x


if __name__ == '__main__':

    """
    model 是 VisionNet 的对象，是 nn.Model 的对象，是一个模型，
    其中包含了 Sequential 所定义的顺序，其中依序包含 17 个 nn.Model
    的子类的模型对象（层）

    x 为测试用的张量（tensor），张量应该是向量和矩阵的高维形式，
    x 用于测试模型是否正确（全 1，仅测试模型是否正确）
    64 张图，3 通道，32 * 32 像素

    四维张量：
        64 张图
        每张图：3 通道（R G B 矩阵，每样一个，共 3 个）
        每个通道：32 * 32 的二维矩阵

    张量所说的维度，和全连接层输入和输出向量的维度，不是一个东西
    """

    # 简单验证：喂一个 64 张 32x32 彩色图的假 batch，看输出形状对不对
    model = VisionNet()
    # print(model)
    x = torch.ones((64, 3, 32, 32))  # TODO (64 张图，是怎么处理的，尤其是在全连接层那块)
    # print(x)
    out = model(x)
    print("输入形状:", x.shape)
    print("输出形状:", out.shape)
    print("参数量:", f"{sum(p.numel() for p in model.parameters()):,}")  # TODO (参数量是怎么计算的)
    """
    CNN 参数量计算公式：
    当 bias = True 时（默认），parameters = kernel_size * kernel_size * in_channels * out_channels + out_channels
    当 bias = False 时，parameters = kernel_size * kernel_size * in_channels * out_channels

    BatchNorm2d 参数量计算公式：
    当 affine = True 时（默认），parameters = 2 * num_features
    当 affine = False 时，parameters = 0

    Linear 参数量计算公式：
    当 bias = True 时（默认），parameters = in_features * out_features + out_features
    当 bias = False 时，parameters = in_features * out_features

    # TODO (为什么)
    """

    """
    parameters() 返回的是一个生成器，里面是模型的所有参数（张量），
    这些参数是可以训练的，通常是权重和偏置。
    """

    for param in model.parameters():
        print(param.shape)

    # 分步计算
    params = [param.numel() for param in model.parameters()]
    print(sum(params))

    # 直接计算
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))