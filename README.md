# intro_cnn_cifar10 —— CNN 零基础入门练习项目

基于 CIFAR-10 数据集的卷积神经网络图像分类，PyTorch 实现。

本目录重建自 [HAKUKA503/CIFAR10-CNN_VisionNet](https://github.com/HAKUKA503/CIFAR10-CNN_VisionNet)，
并修复了原仓库中会导致跑不起来或结果不可信的问题（清单见文末附录 C）。

**适用前提**：会一点 Python 语法，CNN 理论和 PyTorch 均为零基础。
**执行原则**：先让代码跑起来 → 再让它坏掉 → 再修好。**不要在阶段 2 之前去读理论。**

---

## 目录结构

```
intro_cnn_cifar10/
├── main.py            # 网络结构 VisionNet（约 70 行，逐层注释）
├── train.py           # 训练循环（五段式结构，逐段注释）
├── test.py            # 推理脚本（自动找最新权重，可直接测自己的照片）
├── download_data.py   # 数据集下载器（断点续传 + 多线程 + 代理）
├── export_samples.py  # 从测试集导出 PNG 图片到 test_set/（用于验证预测）
├── requirements.txt
├── model_i/           # 训练权重输出目录
├── test_set/          # 放你要预测的图片
└── dataset/           # CIFAR-10 会自动下载到这里（首次运行时创建）
```

三个文件的分工，先记住这张表，不要急着读代码：

| 文件 | 负责什么 | 类比 |
|---|---|---|
| `main.py` | 定义网络结构 VisionNet | 造一个空容器（骨架） |
| `train.py` | 喂数据、算 loss、调参数 | 把骨架训练成会认图的模型 |
| `test.py` | 拿训练好的模型去猜新图片 | 考试 |

---

## 环境准备（约 10 分钟）

```bash
cd intro_cnn_cifar10
python -m venv venv

# Windows
venv\Scripts\activate
# Git Bash
source venv/Scripts/activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

**装 CPU 版 torch 就够**。这个网络约 79 万参数，CPU 上跑一轮 5 万张图大约几十秒到两分钟。
不要一开始折腾 CUDA，环境问题会劝退 90% 的初学者。

配了国内源会快很多：

```bash
pip install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
```

验证：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> 记住一条判断法则：`python -c "import sys; print(sys.prefix)"` 的输出里带 `venv`，说明你在虚拟环境里。
> `deactivate` 只是还原环境变量，**不会删除已装的包**；重新激活同一个 venv，包都还在。

---

## 数据集下载（重要）

**不要依赖 `train.py` 里的 `download=True`。** torchvision 的下载不支持断点续传：
网络一抖就抛 `RuntimeError: File not found or corrupted.`，而且下次从 0 字节重来。
国内直连多伦多大学服务器通常只有 30KB/s 左右，170MB 要下 90 分钟，中途断一次就前功尽弃。

用项目自带的多线程 + 代理下载器：

```bash
python download_data.py                    # 默认走 127.0.0.1:7897 代理，8 线程
python download_data.py --threads 16       # 加线程
python download_data.py --no-proxy         # 不走代理，直连
python download_data.py --proxy http://127.0.0.1:7890   # 换端口
```

特点：

- **断点续传**：随时 Ctrl+C，下次运行从断点继续，已下的字节不会浪费
- **多线程分段**：把剩余部分切成 N 段并发下，绕开单连接限速（实测 32KB/s → 900KB/s）
- **代理自动回落**：代理连不上会自动改用直连，不会卡住
- **自动校验 + 解压**：下完比对 torchvision 期望的 md5，通过后自动解压到 `dataset/`

代理端口写在脚本顶部的 `DEFAULT_PROXY`，换电脑改这一行就行。

下完之后 `train.py` 里的 `download=True` 可以留着不管，torchvision 会校验通过并秒过。

---

## 三分钟跑通

```bash
# 1. 验证网络能搭起来、输出形状正确
python main.py
#   预期输出：
#     输入形状: torch.Size([64, 3, 32, 32])
#     输出形状: torch.Size([64, 10])
#     参数量: 789,706

# 2. 训练（数据已在 dataset/，不会再触发下载）
python train.py

# 3. 预测
#    test_set/ 默认是空的，因为 CIFAR-10 是 pickle 二进制包而不是图片文件。
#    先从测试集导几张图出来：
python export_samples.py                  # 每类 2 张，共 20 张
python test.py                            # 扫描 test_set/ 目录
python test.py path/to/cat.jpg            # 或直接指定自己的照片
```

跑 `train.py` 之前，**先把文件里的 `EPOCH = 50` 改成 `EPOCH = 2`**。阶段 1 只需要确认"它能跑、loss 在降"，不需要等 50 轮。

---

# 学习路线

七个阶段，每个阶段都有验收标准。**上一阶段没达标就不要往下走。**

---

## 阶段 1：先跑通，一行代码都别读

### 1.1 只做一件事：让 `train.py` 完整跑完 2 轮

```bash
python train.py
```

**预期看到的输出**（顺序要能对上）：

```
使用设备: cpu
训练数据集长度为：50000
测试数据集长度为：10000
————————————第 1/2 轮训练开始————————————
  训练次数 100, 当前 batch loss: 2.31
  ...
  [训练] 平均 loss: 1.85, 平均准确率: 0.28
  [测试] 平均 loss: 1.62, 平均准确率: 0.41
  模型已保存: ./model_i/model_1.pth（本轮耗时 62.3s）
```

### 1.2 三个必须理解的数字

**① 第一轮 loss 大约在 2.3 附近。** 因为 `ln(10) ≈ 2.3` —— 模型最初是随机初始化，对 10 个类别一视同仁地瞎猜，交叉熵就等于 ln(类别数)。
**如果一开始 loss 是 0 或者 100，说明代码有问题**，不是"模型很强/很弱"。

**② 随机猜的准确率是 10%。** 第 2 轮测试准确率明显高于 10%（30%+），就说明模型开始学到东西了。

**③ `本次耗时` 是墙钟时间。** 拿它比较快慢才有意义，别用 step 数判断。

### 1.3 读一遍附录 C「修复清单」

这个项目已经替你修好了 11 个坑，但**你必须知道它们原来长什么样**。因为你自己写代码时，会一模一样地再踩一遍。

重点理解这四条背后的道理（不用看代码细节，先建立直觉）：

| 坑 | 一句话道理 |
|---|---|
| 写死 `cuda` | 模型和数据必须在同一块设备上，否则报 `Expected all tensors to be on the same device` |
| 测试集做了数据增强 | **增强只对训练集做**。增强是"制造更多样本让模型见世面"，考试当然要用原图 |
| 学习率 `1e-1` | loss 不降或变 `nan`，第一个怀疑对象永远是学习率 |
| 推理时忘了 `Normalize` | 训练和推理的预处理必须**逐字节一致**，否则模型看到的是另一种分布 |

### 1.4 验收标准

- [ ] `python main.py` 输出 `torch.Size([64, 10])`
- [ ] `train.py` 完整跑完 2 轮，`model_i/` 下出现 `model_1.pth`、`model_2.pth`
- [ ] 能说出"为什么一开始 loss 约等于 2.3"
- [ ] 能说出"为什么测试集不能做数据增强"

---

## 阶段 2：精读 `main.py`（网络结构，约 70 行）

这是全项目的地基，必须逐行看懂。

### 2.1 三段固定模板（背下来）

```python
class VisionNet(nn.Module):          # ① 每个网络都继承 nn.Module
    def __init__(self):
        super(VisionNet, self).__init__()   # ② 第一行必须调 super().__init__()
        self.model = nn.Sequential(...)     # ③ 用 Sequential 串起所有层

    def forward(self, x):            # ④ 定义数据怎么流过去
        return self.model(x)
```

这四行是 PyTorch 的"死模板"，换任何任务都不变。

### 2.2 四个核心层，只要四句话

| 层 | 代码 | 一句话理解 |
|---|---|---|
| 卷积 | `nn.Conv2d(3, 64, 5, 1, 2)` | 用 64 个 5×5 的"放大镜"扫过图片找特征。参数依次是：输入通道 3、输出通道 64、卷积核 5、步长 1、填充 2 |
| 批归一化 | `nn.BatchNorm2d(64)` | 把每层输出拉回均值 0 方差 1，让训练更稳。**新手只需知道"它让训练不容易崩"** |
| 激活 | `nn.ReLU()` | `max(0, x)`，负数归零。**没有它，多层网络等价于一层**，等于白搭 |
| 池化 | `nn.MaxPool2d(2)` | 2×2 窗口取最大值，图缩小一半。作用是降维 + 保留最强特征 |

### 2.3 核心练习：手算张量形状（**这一步不能跳**）

在 `forward` 里临时插一行 `print(x.shape)`，自己先算一遍，再对照输出。

填充规则：`输出边长 = (输入边长 + 2×padding − 卷积核) / 步长 + 1`

**填空表**（batch=64，图 32×32×3）：

| 层 | 输出形状 |
|---|---|
| 输入 | (64, 3, 32, 32) |
| Conv2d(3,64,5,1,2) | ______ |
| MaxPool2d(2) | ______ |
| Conv2d(64,64,5,1,2) | ______ |
| MaxPool2d(2) | ______ |
| Conv2d(64,128,5,1,2) | ______ |
| MaxPool2d(2) | ______ |
| Conv2d(128,128,5,1,2) | ______ |
| MaxPool2d(2) | ______ |
| Flatten() | ______ |
| Linear(?, 128) | ______ |
| Linear(128, 10) | ______ |

<details>
<summary>点开对答案</summary>

| 层 | 输出形状 | 说明 |
|---|---|---|
| 输入 | (64, 3, 32, 32) | batch, 通道, 高, 宽 |
| Conv2d(3,64,5,1,2) | (64, 64, 32, 32) | (32+4−5)/1+1 = 32，padding 保住尺寸 |
| MaxPool2d(2) | (64, 64, 16, 16) | 边长减半 |
| Conv2d(64,64,5,1,2) | (64, 64, 16, 16) | |
| MaxPool2d(2) | (64, 64, 8, 8) | |
| Conv2d(64,128,5,1,2) | (64, 128, 8, 8) | 通道数翻倍 |
| MaxPool2d(2) | (64, 128, 4, 4) | |
| Conv2d(128,128,5,1,2) | (64, 128, 4, 4) | |
| MaxPool2d(2) | (64, 128, 2, 2) | |
| Flatten() | (64, 512) | 128×2×2 = 512 |
| Linear(512, 128) | (64, 128) | |
| Linear(128, 10) | (64, 10) | 10 个类别的打分（logits，不是概率） |

**关键结论**：`nn.Linear(128 * 2 * 2, 128)` 里的 `128*2*2` 不是随手写的，它必须等于 Flatten 之后的特征数。
**改任何一层卷积或池化，这个数字都要跟着改**，否则报 `mat1 and mat2 shapes cannot be multiplied`。
这是新手最常撞的墙，理解它的来源你就过关了。

</details>

### 2.4 验收标准

- [ ] 能不看代码说出 4 个卷积块的通道数变化：3 → 64 → 64 → 128 → 128
- [ ] 能解释为什么要 `Flatten`（卷积输出是三维的，全连接层只吃一维向量）
- [ ] 能自己算出参数量 789,706（可选，练手用）
- [ ] 把 `nn.Linear(128, 10)` 的 10 改成 100，能预判会报什么错

---

## 阶段 3：精读 `train.py`（训练循环，约 140 行）

这是整个深度学习**最值得背下来**的一段代码。所有 PyTorch 项目的训练循环都是这个结构，学会这一个，换任何任务都通用。

### 3.1 五段式结构

```
① 数据准备   transform → Dataset → DataLoader
② 模型装配   model → loss_fn → optimizer → scheduler
③ 训练内循环  取数据 → 前向 → 算 loss → 反向 → 更新参数
④ 评估       model.eval() + torch.no_grad()
⑤ 保存       torch.save(model.state_dict())
```

代码里的注释已经把这几段标出来了，按这个顺序读。

### 3.2 六个必须能回答的问题

**Q1：`transforms.Compose` 里每一步在干什么？**

```python
RandomHorizontalFlip()          # 随机左右翻转
RandomCrop(32, padding=4)       # 先补 4 像素边，再随机裁回 32×32
ToTensor()                      # PIL 图片 → 张量，像素 0~255 压到 0~1
Normalize((0.5,)*3, (0.5,)*3)   # 减均值除标准差，变成 -1~1
```

顺序不能乱：**必须先 `ToTensor` 再 `Normalize`**，因为 Normalize 只吃张量。

**Q2：Dataset 和 DataLoader 什么关系？**

`CIFAR10(...)` 是"一整箱图"，`DataLoader(..., batch_size=64)` 是"按 64 张一叠分好，每次递一叠给你"。
**batch 存在的根本原因是内存装不下 5 万张图一次算完**，只能用一小批近似整体梯度。

**Q3：这三行的顺序为什么不能变？**

```python
optimizer.zero_grad()   # 清空上一步的梯度
loss.backward()         # 反向传播，算出每个参数的梯度
optimizer.step()        # 按梯度更新参数
```

PyTorch 的梯度是**累加**的。忘了 `zero_grad()`，梯度会越滚越大，训练直接发散。
这三行是整个 PyTorch 的心脏，背下来。

**Q4：`model.train()` 和 `model.eval()` 到底改了什么？**

只影响两种层：`Dropout`（训练时随机丢一半，测试时全保留）和 `BatchNorm`（训练时用当前 batch 的统计量，测试时用累计的）。
**忘记切 `eval()`，测试结果会不稳定且偏低**。这是新手第二大坑。

**Q5：`with torch.no_grad():` 是干嘛的？**

评估时不需要梯度，关掉它能省一大半内存、快不少。**评估阶段必须加**，否则容易爆内存。

**Q6：`outputs.argmax(1)` 里的 1 指什么？**

`outputs` 形状是 `(64, 10)`，`argmax(1)` 表示"在维度 1（10 个类别）上找最大值的下标"，也就是**每个样本预测的类别编号**。
维度 0 是 batch，选错就全乱了。

### 3.3 一个容易搞混的点

```python
avg_train_acc = total_train_correct / train_data_size
```

`len(train_dataloader)` ≈ 782（**批次数**），`train_data_size` = 50000（**图片总数**）。
算准确率要用**样本数**做分母。两者搞混，准确率会差 64 倍。

### 3.4 验收标准

- [ ] 能默写三件套：`zero_grad → backward → step`
- [ ] 能说清 `train()` / `eval()` 影响哪两种层
- [ ] 能解释 `argmax(1)` 的 1 指什么
- [ ] 把训练循环盖住，能在纸上写出骨架

---

## 阶段 4：精读 `test.py`（推理，约 90 行）

流程：

```
读图 → 转 RGB → Resize 32×32 → ToTensor → Normalize
     → unsqueeze(0) 加 batch 维 → 前向 → argmax → 查类别名
```

### 4.1 三个关键点

**① `unsqueeze(0)`**
模型永远期待 4 维输入 `(batch, 通道, 高, 宽)`，单张图只有 3 维 `(3, 32, 32)`。
`unsqueeze(0)` 在最前面插一个维度，变成 `(1, 3, 32, 32)` —— "1 张图的批次"。

**② `map_location=device`**
把权重加载到当前设备。少了它，"GPU 训练、CPU 推理"会直接报错。

**③ 预处理必须和训练一致**
`test.py` 的 `transform` 和 `train.py` 的 `test_transform` 必须**一步一步相同**。
少一个 Normalize，模型看到的就是另一种分布，预测会大面积出错 —— 这是最隐蔽的 bug，因为它不报错。

### 4.2 亲手验证一个认知（很重要）

从网上随便存一张猫/狗/车的照片放进 `test_set/`，跑 `python test.py`。

**很可能预测错。** 这不是模型坏了：
- CIFAR-10 全是 **32×32 的小图**，你的手机照片缩到 32×32 后细节全没了
- 数据集图片都是**居中、单目标、背景简单**
- 这叫**分布不匹配（distribution shift）**，是工业界最常见的问题之一

理解这一点，你就不会误以为"模型训废了"。

### 4.3 验收标准

- [ ] 能用自己的图片跑出预测结果
- [ ] 能解释 `unsqueeze(0)` 的作用
- [ ] 能解释为什么正常照片经常预测错（分布不匹配，不是模型坏了）

---

## 阶段 5：参数实验（最涨功力的一段）

一次**只改一个变量**，把结果填进表里。

| # | 改动 | 改前 | 改后 | 测试准确率 | 你的结论 |
|---|---|---|---|---|---|
| 1 | `EPOCH` 2 → 20 | 2 | 20 | | 准确率天花板在哪 |
| 2 | `LEARNING_RATE` 1e-2 → 1e-1 | 1e-2 | 1e-1 | | loss 是否震荡/变 nan |
| 3 | `LEARNING_RATE` 1e-2 → 1e-3 | 1e-2 | 1e-3 | | 收敛是否明显变慢 |
| 4 | **删掉 `nn.Dropout(0.5)`** | 有 | 无 | | 训练 acc vs 测试 acc |
| 5 | 删掉两个 `Random*` 增强 | 有 | 无 | | 过拟合是否更严重 |
| 6 | `BATCH_SIZE` 64 → 16 | 64 | 16 | | 更慢？略准？ |
| 7 | SGD → Adam | SGD | Adam | | 收敛速度差异 |

**实验 4 是重点**。删掉 Dropout 后，你大概率会看到：训练准确率冲到 95%，测试准确率卡在 65%。
**这就是过拟合的真实长相** —— 亲眼见过一次，比读十篇定义都管用。

**记录要求**：每次实验都记下 `train_loss / train_acc / test_acc` 三个数。直接写在代码注释里，别只记在脑子里。

> 注意：改 `BATCH_SIZE` 时学习率要跟着动。粗略规则 `lr ∝ batch`，64→16 时 lr 从 1e-2 降到 2.5e-3 左右。

---

## 阶段 6：加功能（从"能跑"到"会改"）

按顺序做，每个都不超过 20 行代码。

### 任务 1：用 matplotlib 画 loss / acc 曲线

项目里 TensorBoard 是可选的。用 matplotlib 更直接，在 `train.py` 里加：

```python
# 循环外
train_losses, test_accs = [], []

# 训练内循环结束后
train_losses.append(avg_train_loss)

# 评估结束后
test_accs.append(avg_test_acc)

# 所有轮次结束后
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1); plt.plot(train_losses); plt.title("train loss")
plt.subplot(1, 2, 2); plt.plot(test_accs); plt.title("test acc")
plt.savefig("curve.png"); plt.show()
```

> 坑点提醒：如果画出来的图是空的或报错，检查你 append 的是不是 `tensor`。张量要 `.item()` 转成数字才能画。

### 任务 2：可视化"预测 vs 真实"

从测试集取 8 张图，画成 2×4 网格，标题写 `预测 / 真实`，猜错的标红。
这个练习会强迫你理解 **Dataset 的 `__getitem__` 返回什么**。

### 任务 3：打破 `nn.Sequential` 的黑盒

把 `main.py` 的模型改成显式 `forward`，中间打印形状：

```python
def forward(self, x):
    x = self.conv1(x); print("after conv1:", x.shape)
    x = self.pool(x);  print("after pool: ", x.shape)
    ...
```

> 学到的东西：`Sequential` 只是语法糖，真正的连接逻辑在 `forward` 里。
> 看懂这个，你就能搭任意结构（残差、多分支）。

### 任务 4：输出置信度

`test.py` 现在只打印类别。改成同时输出概率：

```python
probs = torch.softmax(output, dim=1)
conf, pred = probs.max(1)
print(f"{image_path} → {class_names[pred]}  置信度 {conf.item():.2%}")
```

> 学到的东西：模型输出的是**打分（logits）不是概率**，`softmax` 才把它变成概率。
> 另外可以试试输出 top-3 —— 置信度低的样本通常就是模型拿不准的。

---

## 阶段 7：验收 & 下一步

### 自测题（答出 6 条就算毕业）

1. 为什么训练 loss 一开始约等于 2.3？
2. `zero_grad / backward / step` 各自做什么，为什么顺序不能变？
3. `model.eval()` 影响哪两种层？
4. `nn.Linear(512, 128)` 里的 512 从哪来？
5. 为什么测试集不能做数据增强？
6. batch 存在的意义是什么？
7. 训练准确率 95%、测试 60%，说明什么？怎么缓解？
8. 推理时为什么需要 `unsqueeze(0)`？

### 下一步

跑通这个项目后，去 **`yangling-happy/cat_dog_cnn`**。你会发现它的每一样东西你都见过简版：

| 那边的写法 | 对应这边的什么 |
|---|---|
| `ImageFolder` 造数据集 | `CIFAR10(...)` |
| 早停 / 保存 best model | `torch.save` |
| `train_light.py` 的双层循环 | 这里的训练 + 评估 |
| `predict.py` | 这里的 `test.py` 加强版 |

那时候你的问题会从"这行在干嘛"变成"为什么它要这么设计"，这才是入门完成的样子。

### 理论补课的时机（重要）

**不要在阶段 2 之前看理论。** 等代码跑通、形状算明白之后，只需要补四个概念：

- 卷积在提取什么（局部性 + 权值共享）
- 池化在干什么（降维 + 平移不变性）
- BatchNorm / Dropout 为什么能抑制过拟合
- 梯度下降在做什么（"沿 loss 下降方向挪一小步"）

推荐材料：3Blue1Brown 的卷积那集 + 李宏毅 CNN 前两讲。
**跳过反向传播的数学推导** —— `loss.backward()` 已经替你做了，现阶段理解"它在调参数让 loss 变小"就足够。

---

# 附录

## 附录 A：名词 → 代码 对照表

| 你听到的名词 | 代码里长什么样 |
|---|---|
| 张量 / Tensor | `torch.Tensor`，本质是带形状的 numpy 数组 |
| 前向传播 | `outputs = model(imgs)` |
| 损失 / Loss | `loss = loss_fn(outputs, targets)` |
| 反向传播 | `loss.backward()` |
| 梯度下降 | `optimizer.step()` |
| 学习率 | `lr=1e-2` |
| 轮次 Epoch | `for i in range(EPOCH)` 最外层循环 |
| 批次 Batch | `DataLoader(batch_size=64)` |
| 数据增强 | `transforms.RandomHorizontalFlip()` 等 |
| 归一化 | `transforms.Normalize(...)` |
| 过拟合 | 训练准确率 ≫ 测试准确率 |
| 推理 / 预测 | `model.eval()` + `torch.no_grad()` |

## 附录 B：常见报错速查

| 报错 | 原因 | 修法 |
|---|---|---|
| `Torch not compiled with CUDA enabled` | 没 GPU 却写死 `cuda` | 加 `if torch.cuda.is_available()` |
| `mat1 and mat2 shapes cannot be multiplied` | `Linear` 输入维度与 Flatten 后对不上 | 重算形状，改 `Linear` 第一个参数 |
| `Expected all tensors to be on the same device` | 模型在 GPU、数据在 CPU（或反之） | 数据和模型都要 `.to(device)` |
| `CUDA out of memory` / 内存不足 | batch 太大 | `BATCH_SIZE` 减半 |
| `FileNotFoundError: model_i/...` | 权重文件不存在 | 先跑 `train.py`；本项目已自动创建目录 |
| loss 变成 `nan` | 学习率太大 | 降一个数量级 |
| 准确率一直 10% | 模型没学到东西 | 查学习率、查标签是否对齐、查有没有忘 `optimizer.step()` |
| `RuntimeError: size mismatch` | 预处理尺寸与模型输入不一致 | CIFAR-10 必须 32×32 |
| `ModuleNotFoundError: No module named 'torch'` | 没激活 venv 或没装依赖 | 激活 venv 后 `pip install -r requirements.txt` |
| `RuntimeError: File not found or corrupted.` | 数据集下载被网络中断，torchvision 不支持续传 | `python download_data.py`（断点续传 + 多线程） |

## 附录 C：相比原仓库修复了哪些问题

原仓库直接 `git clone` 后跑不起来，或者能跑但结果是错的。改动如下：

| # | 问题 | 后果 | 修复 |
|---|---|---|---|
| 1 | `device = torch.device("cuda")` 写死 | 没有 NVIDIA 显卡直接崩溃 | 改成 `cuda if torch.cuda.is_available() else "cpu"` |
| 2 | 测试集也用了 `train_transform` | 给考卷做随机翻转/裁剪，属数据泄漏，准确率虚高 | 单独定义 `test_transform`，只做 ToTensor + Normalize |
| 3 | 学习率 `1e-1` 配 SGD | loss 剧烈震荡甚至变 `nan` | 改为 `1e-2` |
| 4 | `from main import *` | 看不出 `torch`/`nn` 从哪来 | 改为显式 `from main import VisionNet` |
| 5 | 没创建 `model_i` 目录 | 第一轮 `torch.save` 抛 `FileNotFoundError` | 训练前 `os.makedirs(..., exist_ok=True)` |
| 6 | `test.py` 预处理缺 Normalize | 训练/推理分布不一致，预测大面积出错 | 补上与训练一致的 Normalize |
| 7 | `torch.load` 无 `map_location` | GPU 训练、CPU 推理时报错 | 加 `map_location=device` |
| 8 | `test.py` 写死 `model_50.pth` | 只训几轮时文件不存在，直接崩 | 自动扫描 `model_i/` 取轮次最大的权重 |
| 9 | TensorBoard 强依赖 | 没装 tensorboard 时 import 就失败 | 改成可选，缺失时打印提示继续训练 |
| 10 | 一堆没用的变量（`cumulative_test_loss` 等） | 干扰阅读 | 删除 |
| 11 | 训练中打印裸的秒数 | 看不懂那是什么 | 改成每轮输出耗时 |

**网络结构和超参数（4 个卷积块、BN、Dropout 0.5、SGD + StepLR）保持原样未动**，
这样你对照原仓库读代码时不会对不上。
