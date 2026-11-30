"""
download_data.py —— CIFAR-10 下载器（断点续传 + 多线程 + 代理）

为什么需要它？
    torchvision 自带的下载不支持断点续传：网络一抖，md5 校验失败就抛
    RuntimeError("File not found or corrupted.")，并且下次运行从 0 字节重来。
    结果就是每次都卡在 8%~12% 失败，永远下不完。

这个脚本做了三件事：
    1. 断点续传：已经下好的字节不会被丢弃
    2. 多线程分段：把文件切成 N 段并发下载，绕开单连接限速
    3. 代理支持：走本地代理拉数据，连不上会自动回落到直连

用法：
    python download_data.py                    # 默认走 127.0.0.1:7897 代理，8 线程
    python download_data.py --threads 16       # 16 线程
    python download_data.py --no-proxy         # 不走代理，直连
    python download_data.py --proxy http://127.0.0.1:7890

随时 Ctrl+C 都可以，下次运行会接着下。
"""

import argparse
import hashlib
import math
import os
import sys
import tarfile
import threading
import time
import urllib.request

DEFAULT_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
FILENAME = "cifar-10-python.tar.gz"

# 你的本地代理。没有代理就改成 None，或者命令行加 --no-proxy
DEFAULT_PROXY = "http://127.0.0.1:7897"

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
DEST = os.path.join(ROOT, FILENAME)
MANIFEST = DEST + ".manifest"

# 兜底值；正常情况下会从 torchvision 里读，保证跟它期望的校验值一致
FALLBACK_MD5 = "c58f30108f718f92721af3b95e74349a"
FALLBACK_BYTES = 170498071     # 约 170 MB

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
MAX_ROUNDS = 6                 # 整体重试轮数


# ---------------------------------------------------------------- 基础工具

def md5_of(path, chunk_size=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_md5():
    try:
        from torchvision.datasets.cifar import CIFAR10
        return CIFAR10.tgz_md5
    except Exception:
        return FALLBACK_MD5


def size_of(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


def build_opener(proxy):
    handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
    return urllib.request.build_opener(*handlers)


def progress_line(done, total):
    pct = done / total if total else 0
    filled = int(pct * 30)
    sys.stdout.write(f"\r  [{'#' * filled}{'-' * (30 - filled)}] "
                     f"{done / 1e6:6.1f}/{total / 1e6:.1f} MB ({pct:5.1%})")
    sys.stdout.flush()


def clean_artifacts():
    for name in os.listdir(ROOT):
        if name.startswith(FILENAME):
            os.remove(os.path.join(ROOT, name))


# ---------------------------------------------------------------- 探测

def remote_info(opener, url, label=""):
    """返回 (总字节数, 是否支持 Range)"""
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with opener.open(req, timeout=20) as r:
            total = int(r.headers.get("Content-Length") or 0)
            ranges = r.headers.get("Accept-Ranges", "").lower() == "bytes"
            if total:
                return total, ranges
    except Exception as exc:
        print(f"  HEAD 探测失败{label}: {exc}")

    # 有些服务器不响应 HEAD，用 Range 请求再探一次
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
        with opener.open(req, timeout=20) as r:
            content_range = r.headers.get("Content-Range", "")   # bytes 0-0/170498071
            total = int(content_range.split("/")[-1]) if "/" in content_range else 0
            return total, r.status == 206
    except Exception as exc:
        print(f"  Range 探测失败{label}: {exc}")
    return 0, False


# ---------------------------------------------------------------- 分段下载

def fetch_segment(opener, url, start, end, path, stop, max_retry=12):
    """下载闭区间 [start, end] 到 path，段内也支持断点续传"""
    expected = end - start + 1
    for _ in range(max_retry):
        if stop.is_set():
            return False
        got = size_of(path)
        if got >= expected:
            return True
        headers = {"User-Agent": UA, "Range": f"bytes={start + got}-{end}"}
        try:
            with opener.open(urllib.request.Request(url, headers=headers), timeout=30) as resp:
                if resp.status != 206:
                    print("\n  服务器没有返回 206，可能不支持分段")
                    return False
                with open(path, "ab") as f:
                    for chunk in iter(lambda: resp.read(1 << 16), b""):
                        if stop.is_set():
                            return False
                        f.write(chunk)
        except Exception:
            time.sleep(1)      # 网络抖动，等一下再续
    return size_of(path) >= expected


def merge_parts(jobs):
    """把已有前缀 + 各分片按顺序拼成完整文件"""
    tmp = DEST + ".merging"
    print("\n  正在合并分片...")
    with open(tmp, "wb") as out:
        with open(DEST, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                out.write(chunk)
        for _, _, path in jobs:
            if not os.path.exists(path):
                raise SystemExit(f"分片缺失: {path}")
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    out.write(chunk)
    os.replace(tmp, DEST)
    for _, _, path in jobs:
        if os.path.exists(path):
            os.remove(path)
    if os.path.exists(MANIFEST):
        os.remove(MANIFEST)


def download_threaded(opener, url, total, threads):
    have = min(size_of(DEST), total)
    if have >= total:
        return True

    # 分段的切分点依赖 (total, have, threads)：参数一变就必须重切，否则拼出来是乱序数据
    signature = f"{total}\n{have}\n{threads}\n"
    if os.path.exists(MANIFEST):
        with open(MANIFEST, "r", encoding="utf-8") as f:
            if f.read() != signature:
                print("  分段参数变了，清空旧分片重新切分")
                for name in os.listdir(ROOT):
                    if ".part" in name or name.endswith(".manifest"):
                        os.remove(os.path.join(ROOT, name))
    with open(MANIFEST, "w", encoding="utf-8") as f:
        f.write(signature)

    remaining = total - have
    chunk = math.ceil(remaining / threads)
    jobs = []
    for i in range(threads):
        start = have + i * chunk
        end = min(start + chunk - 1, total - 1)
        if start > end:
            break
        jobs.append((start, end, f"{DEST}.part{i}"))

    print(f"  已有 {have / 1e6:.1f} MB，剩余 {remaining / 1e6:.1f} MB，"
          f"切成 {len(jobs)} 段并发下载")

    stop = threading.Event()
    lock = threading.Lock()
    results = []

    def worker(start, end, path):
        ok = fetch_segment(opener, url, start, end, path, stop)
        with lock:
            results.append(ok)

    workers = [threading.Thread(target=worker, args=(s, e, p), daemon=True)
               for s, e, p in jobs]
    for t in workers:
        t.start()

    try:
        while any(t.is_alive() for t in workers):
            done = have + sum(size_of(p) for _, _, p in jobs)
            progress_line(min(done, total), total)
            time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
        for t in workers:
            t.join(timeout=2)
        print("\n\n已中断，进度已保存，下次运行会接着下")
        raise SystemExit(130)

    progress_line(total, total)
    print()

    if results and all(results):
        merge_parts(jobs)
        return True
    print("  有分片没下完，保留进度，下一轮继续")
    return False


def download_stream(opener, url, total):
    """服务器不支持分段时的兜底：单连接续传"""
    have = size_of(DEST)
    if have >= total:
        return True
    headers = {"User-Agent": UA}
    if have:
        headers["Range"] = f"bytes={have}-"
    print(f"  单连接续传：从 {have / 1e6:.1f} MB 开始")
    try:
        with opener.open(urllib.request.Request(url, headers=headers), timeout=30) as resp:
            mode = "ab" if (have and resp.status == 206) else "wb"
            with open(DEST, mode) as f:
                for chunk in iter(lambda: resp.read(1 << 16), b""):
                    f.write(chunk)
        return True
    except KeyboardInterrupt:
        print("\n\n已中断，进度已保存，下次运行会接着下")
        raise SystemExit(130)
    except Exception as exc:
        print(f"  下载中断: {exc}")
        return False


# ---------------------------------------------------------------- 解压

def extract():
    target = os.path.join(ROOT, "cifar-10-batches-py")
    if os.path.isdir(target):
        print(f"已解压：{target}")
        return
    print(f"\n解压 {DEST} ...")
    with tarfile.open(DEST, "r:gz") as tf:
        try:
            tf.extractall(ROOT, filter="data")   # Python 3.12+ 的安全参数
        except TypeError:
            tf.extractall(ROOT)
    print(f"解压完成：{target}")


# ---------------------------------------------------------------- 主流程

def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 下载器（续传 + 多线程 + 代理）")
    parser.add_argument("--mirror", default=DEFAULT_URL, help="数据集 URL")
    parser.add_argument("--threads", type=int, default=8, help="并发数，默认 8")
    parser.add_argument("--proxy", default=DEFAULT_PROXY, help="形如 http://127.0.0.1:7897")
    parser.add_argument("--no-proxy", action="store_true", help="不用代理，直连")
    args = parser.parse_args()

    os.makedirs(ROOT, exist_ok=True)
    md5 = expected_md5()

    if os.path.exists(DEST) and md5_of(DEST) == md5:
        print("数据包已存在且校验通过，跳过下载")
        extract()
        return

    # ---- 建立连接（代理优先，连不上自动回落直连） ----
    proxy = None if args.no_proxy else args.proxy
    total, ranges = 0, False
    if proxy:
        print(f"尝试通过代理 {proxy} 连接...")
        opener = build_opener(proxy)
        total, ranges = remote_info(opener, args.mirror, "（代理）")
        if total == 0:
            print("代理连不上，自动改用直连")
            proxy = None
    if total == 0:
        print("直连模式...")
        opener = build_opener(None)
        total, ranges = remote_info(opener, args.mirror, "（直连）")

    if total == 0:
        raise SystemExit(
            "连不上服务器。检查网络后重试；如果用代理，确认端口对不对：\n"
            "  python download_data.py --proxy http://127.0.0.1:7897\n"
            "  或者 python download_data.py --no-proxy 直连"
        )

    print(f"目标大小 {total / 1e6:.1f} MB，服务器"
          f"{'支持' if ranges else '不支持'}断点续传")

    # ---- 下载 ----
    for round_no in range(1, MAX_ROUNDS + 1):
        print(f"\n第 {round_no} 轮")

        if min(size_of(DEST), total) < total:
            if ranges and args.threads > 1:
                download_threaded(opener, args.mirror, total, args.threads)
            else:
                download_stream(opener, args.mirror, total)

        if size_of(DEST) == total and md5_of(DEST) == md5:
            print("\n校验通过，下载完成")
            break

        if size_of(DEST) == total:
            print("  md5 不匹配，文件损坏，删除后重下")
            clean_artifacts()
            total, ranges = remote_info(opener, args.mirror, "")
    else:
        raise SystemExit("多次重试仍未成功，建议换网络或换镜像源")

    extract()
    print("\n数据就绪。现在可以运行：python train.py")


if __name__ == "__main__":
    main()
