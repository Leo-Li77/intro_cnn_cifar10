"""
train.py —— 训练循环

这是整个项目最值得背下来的文件。所有 PyTorch 训练代码都是这五段：
    ① 数据准备  transform -> Dataset -> DataLoader
    ② 模型装配  model -> loss_fn -> optimizer -> scheduler
    ③ 训练内循环 取数据 -> 前向 -> 算 loss -> 反向 -> 更新参数
    ④ 评估       model.eval() + torch.no_grad()
    ⑤ 保存       torch.save(model.state_dict())

对照学习手册阶段 3 阅读。
"""

import os
import time

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

from main import VisionNet

# ---------------- 使用代理下载数据集 ----------------
import os
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"


# ---------------- 可调参数（阶段 5 的实验都在这里改） ----------------
EPOCH = 10              # 第一次跑建议先改成 2，确认能跑通、loss 在降，再加大
BATCH_SIZE = 64         # 显存/内存不够就改小
LEARNING_RATE = 1e-2    # 原项目是 1e-1，配 SGD 太大会震荡甚至变成 nan

# ---------------- 设备 ----------------
# 原项目写死了 cuda，没有 NVIDIA 显卡会直接崩溃，这里改成自动判断
"""
device 对象，包含 type (str) 属性
"""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# ---------------- ① 数据准备 ----------------
# 训练集：做数据增强，让模型见到更多变化，泛化更好

"""
创建 train_transform 和 test_transform 两个 transforms 对象，
用于训练集和测试集的图像预处理。训练集先数据增强，再转换为张量并归一化；
测试集只转换为张量并归一化。
"""

train_transform = torchvision.transforms.Compose([
    torchvision.transforms.RandomHorizontalFlip(),      # 随机左右翻转
    torchvision.transforms.RandomCrop(32, padding=4),   # 先补 4 像素边，再随机裁回 32x32
    torchvision.transforms.ToTensor(),                  # PIL 图片 -> 张量，像素压到 0~1
    torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # 再压到 -1~1
])

# 测试集：只做「转换 + 归一化」，绝对不能做增强
# 原项目让测试集也用了 train_transform，等于给考卷做随机裁剪，是数据泄漏，会虚高准确率
test_transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

"""
获取数据集对象
CIFAR10 数据集类是 VisionDataset 的子类，VisionDataset 是 Dataset 的子类，
Dataset 是 IterableDataset 的子类，IterableDataset 是 torch.nn.Module 的子类。
CIFAR10 对象有 self.data 属性，是一个 numpy 数组，形状为 (50000, 32, 32, 3)，
格式为 (N, H, W, C)。
"""

# download=True：第一次运行会自动下载 CIFAR-10 到 ./dataset（约 170MB）
train_data = torchvision.datasets.CIFAR10("./dataset", train=True,
                                          transform=train_transform, download=True)
test_data = torchvision.datasets.CIFAR10("./dataset", train=False,
                                         transform=test_transform, download=True)

train_data_size = len(train_data)
test_data_size = len(test_data)
print(f"训练数据集长度为：{train_data_size}")
print(f"测试数据集长度为：{test_data_size}")

"""
DataLoader 对象是一个可迭代对象（Iterable），每次迭代返回一个 batch 的数据。
其作用为：
dataset 为一个数据集对象，相当于一整箱图；
DataLoader 会这箱图分成若干批，每次迭代返回一批图（batch），每批图的数量为 batch_size。
"""

train_dataloader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- ② 模型装配 ----------------
"""
to(device) 将模型对象或者张量对象转到指定设备上（CPU/GPU）运行
"""
model = VisionNet().to(device)
"""
指定损失函数，将损失函数对象 loss_fn 转到指定设备上运行
构造优化器对象 optimizer，指定优化算法、学习率，传入要优化的参数
构造学习率调度器对象 scheduler，指定优化器、步长、衰减率
"""
loss_fn = nn.CrossEntropyLoss().to(device)          # 多分类标配：交叉熵
optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)  # 每 10 轮学习率减半

# TensorBoard 是可选的：没装 tensorboard 也能正常训练
try:
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter("./logs_train")
except ImportError:
    writer = None
    print("提示：未安装 tensorboard，跳过曲线记录（pip install tensorboard 可开启）")

# ---------------- ③ 训练 ----------------
os.makedirs("./model_i", exist_ok=True)   # 原项目没建这个目录，第一轮保存时会崩

total_train_step = 0
total_test_step = 0

for i in range(EPOCH):
    epoch_start = time.time()
    print(f"\n————————————第 {i + 1}/{EPOCH} 轮训练开始————————————")

    # 训练阶段：必须切到 train 模式（Dropout 生效、BatchNorm 用当前 batch 统计量）
    model.train()
    total_train_loss = 0.0
    total_train_correct = 0

    for imgs, targets in train_dataloader:
        imgs, targets = imgs.to(device), targets.to(device)

        outputs = model(imgs)                 # 前向传播
        loss = loss_fn(outputs, targets)      # 算损失

        optimizer.zero_grad()                 # 清空上一步的梯度（梯度是累加的，不清会爆炸）
        loss.backward()                       # 反向传播，算出每个参数的梯度
        optimizer.step()                      # 按梯度更新参数

        total_train_step += 1
        total_train_loss += loss.item()
        total_train_correct += (outputs.argmax(1) == targets).sum().item()

        if total_train_step % 100 == 0:
            print(f"  训练次数 {total_train_step}, 当前 batch loss: {loss.item():.4f}")

    avg_train_loss = total_train_loss / len(train_dataloader)
    avg_train_acc = total_train_correct / train_data_size   # 分母是样本数，不是批次数
    print(f"  [训练] 平均 loss: {avg_train_loss:.4f}, 平均准确率: {avg_train_acc:.4f}")
    if writer:
        writer.add_scalar("train_loss_avg", avg_train_loss, total_train_step)
        writer.add_scalar("train_accuracy_avg", avg_train_acc, total_train_step)

    # ---------------- ④ 评估 ----------------
    # eval 模式 + no_grad：关掉 Dropout、固定 BatchNorm、不记梯度，省内存也更准
    model.eval()
    total_test_loss = 0.0
    total_test_correct = 0

    with torch.no_grad():
        for imgs, targets in test_dataloader:
            imgs, targets = imgs.to(device), targets.to(device)
            outputs = model(imgs)
            loss = loss_fn(outputs, targets)

            total_test_loss += loss.item()
            total_test_correct += (outputs.argmax(1) == targets).sum().item()
            total_test_step += 1

    avg_test_loss = total_test_loss / len(test_dataloader)
    avg_test_acc = total_test_correct / test_data_size
    print(f"  [测试] 平均 loss: {avg_test_loss:.4f}, 平均准确率: {avg_test_acc:.4f}")
    if writer:
        writer.add_scalar("test_loss_avg", avg_test_loss, total_test_step)
        writer.add_scalar("test_accuracy_avg", avg_test_acc, total_test_step)

    scheduler.step()   # 更新学习率

    # ---------------- ⑤ 保存 ----------------
    save_path = f"./model_i/model_{i + 1}.pth"
    torch.save(model.state_dict(), save_path)   # 只存权重，比存整个模型更通用
    print(f"  模型已保存: {save_path}（本轮耗时 {time.time() - epoch_start:.1f}s）")

if writer:
    writer.close()

print("\n训练结束。用 python test.py 加载 model_i/ 里最新的权重试试预测。")
