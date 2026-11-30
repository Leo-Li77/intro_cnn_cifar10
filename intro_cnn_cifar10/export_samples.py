"""
export_samples.py —— 从 CIFAR-10 测试集导出图片到 test_set/

CIFAR-10 下载下来是 pickle 二进制包，不是一张张图片文件，所以目录看起来是"空的"。
这个脚本把测试集里的图片还原成 PNG，每个类别导 2 张，供 test.py 使用。

用法：
    python export_samples.py            # 每类 2 张
    python export_samples.py --per-class 5
"""

import argparse
import os
import pickle

from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_BATCH = os.path.join(ROOT, "dataset", "cifar-10-batches-py", "test_batch")
OUT_DIR = os.path.join(ROOT, "test_set")

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def main():
    parser = argparse.ArgumentParser(description="导出 CIFAR-10 测试图片")
    parser.add_argument("--per-class", type=int, default=2, help="每个类别导出几张")
    args = parser.parse_args()

    if not os.path.exists(TEST_BATCH):
        raise SystemExit(f"找不到 {TEST_BATCH}，请先运行 python download_data.py")

    os.makedirs(OUT_DIR, exist_ok=True)

    with open(TEST_BATCH, "rb") as f:
        # CIFAR 的 pickle 是按 Python 2 存的，key 是 bytes，必须加 encoding="bytes"
        batch = pickle.load(f, encoding="bytes")

    flat_images = batch[b"data"]      # (10000, 3072)，每行是 3x32x32 展平后的 RGB
    labels = batch[b"labels"]         # 每张图的类别编号

    counts = [0] * len(CLASSES)
    saved = 0
    target = args.per_class * len(CLASSES)

    for flat, label in zip(flat_images, labels):
        if counts[label] >= args.per_class:
            continue

        # (3072,) -> (3,32,32) -> (32,32,3)，转成 PIL 需要的 HWC 布局
        pixels = flat.reshape(3, 32, 32).transpose(1, 2, 0)

        name = f"{CLASSES[label]}_{counts[label]}.png"
        Image.fromarray(pixels).save(os.path.join(OUT_DIR, name))

        counts[label] += 1
        saved += 1
        if saved >= target:
            break

    print(f"已导出 {saved} 张图片到 {OUT_DIR}")
    for cls, cnt in zip(CLASSES, counts):
        print(f"  {cls:<12}{cnt} 张")
    print("\n现在可以运行：python test.py")


if __name__ == "__main__":
    main()
