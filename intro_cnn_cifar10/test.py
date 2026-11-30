"""
test.py —— 用训练好的模型预测图片

用法：
    python test.py                          # 自动扫描 ./test_set 目录下所有图片
    python test.py a.jpg b.png              # 预测指定图片

原项目的三个问题已修复：
    1. 预处理少了 Normalize，跟训练时的输入分布不一致，预测结果会明显跑偏
    2. torch.load 没有 map_location，在有 GPU 上训练、用 CPU 推理时会报错
    3. 写死了 model_50.pth，只训练几轮时文件不存在；现在改成自动找最新权重
"""

import glob
import os
import sys

import torch
import torchvision.transforms as transforms
from PIL import Image

from main import VisionNet

# ---------------- 设备 ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# ---------------- 预处理：必须和训练时保持一致 ----------------
# 训练用了 Normalize(0.5, 0.5)，这里少一步就会导致「训练好好的，预测全错」
transform = transforms.Compose([
    transforms.Resize((32, 32)),        # CIFAR-10 是 32x32，自己的照片也要缩到这个尺寸
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

class_names = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def _epoch_number(path):
    """从 model_10.pth 里取出 10，用于按轮次排序（字符串排序会把 10 排到 2 前面）"""
    digits = "".join(ch for ch in os.path.basename(path) if ch.isdigit())
    return int(digits) if digits else -1


def find_latest_model(model_dir="./model_i"):
    files = glob.glob(os.path.join(model_dir, "*.pth"))
    if not files:
        return None
    return max(files, key=_epoch_number)


def load_model(model_path):
    model = VisionNet()
    # map_location: 把权重映射到当前设备，避免「在 GPU 上训练、在 CPU 上推理」时报错
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()   # 推理必须切 eval 模式，否则 Dropout 还在随机丢神经元，结果不稳定
    return model


def predict(model, image_paths):
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")   # 转 RGB，防止灰度图/带 alpha 通道的图报错
        image = transform(image)
        image = image.unsqueeze(0)   # (3,32,32) -> (1,3,32,32)：模型永远要 4 维输入

        with torch.no_grad():
            output = model(image)
            predicted_class = output.argmax(1).item()   # argmax(1) = 在 10 个类别维度上取最大值

        print(f"{image_path} -> {class_names[predicted_class]}")


if __name__ == "__main__":
    model_path = find_latest_model()
    if model_path is None:
        raise SystemExit("没有找到模型权重，请先运行 python train.py")

    # 命令行给了图片就用给的，否则扫描 test_set 目录
    image_files = sys.argv[1:]
    if not image_files:
        image_files = []
        for fmt in ("*.png", "*.jpg", "*.jpeg"):
            image_files.extend(glob.glob(os.path.join("./test_set", fmt)))
    if not image_files:
        raise SystemExit("没有找到待预测的图片：把图片放进 ./test_set，或在命令行里指定路径")

    print(f"使用模型: {model_path}")
    predict(load_model(model_path), image_files)
