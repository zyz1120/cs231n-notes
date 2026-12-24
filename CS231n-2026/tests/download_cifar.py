"""CIFAR-10 多线程分块下载器。

为什么要这么写：单线程从国外服务器下只有 20~50 KB/s，163MB 要一个多小时。
服务器支持 Range 请求（Accept-Ranges: bytes），就可以把文件切成 N 块，
同时开 N 个连接各下各的，最后按顺序拼起来。实测能快 5~8 倍。
"""

import os
import sys
import threading
import time
import urllib.request

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
TOTAL = 170498071          # 服务器返回的 Content-Length
N_THREADS = 8              # 开 8 个连接
OUT = "cifar-10-python.tar.gz"

progress = [0] * N_THREADS
lock = threading.Lock()


def download_chunk(idx, start, end, part_path):
    """下载 [start, end] 这一段字节，支持断点续传。"""
    have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    # 已经下完的块直接跳过（重跑脚本时能接着来）
    if have >= end - start + 1:
        with lock:
            progress[idx] = have
        return

    req = urllib.request.Request(URL)
    req.add_header("Range", "bytes=%d-%d" % (start + have, end))
    with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "ab") as f:
        while True:
            data = resp.read(256 * 1024)
            if not data:
                break
            f.write(data)
            with lock:
                progress[idx] += len(data)


def main():
    chunk = TOTAL // N_THREADS
    spans = []
    for i in range(N_THREADS):
        start = i * chunk
        end = TOTAL - 1 if i == N_THREADS - 1 else (i + 1) * chunk - 1
        spans.append((start, end))

    threads = []
    for i, (s, e) in enumerate(spans):
        t = threading.Thread(target=download_chunk, args=(i, s, e, "part_%d" % i))
        t.daemon = True
        t.start()
        threads.append(t)

    t0 = time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(3)
        done = sum(progress)
        speed = done / max(time.time() - t0, 1) / 1024
        pct = done * 100.0 / TOTAL
        eta = (TOTAL - done) / max(done / max(time.time() - t0, 1), 1) / 60
        sys.stdout.write(
            "\r  %5.1f%%  %6.1f MB / 162.6 MB  %6.1f KB/s  剩余约 %d 分钟 "
            % (pct, done / 1024 / 1024, speed, eta)
        )
        sys.stdout.flush()

    for t in threads:
        t.join()

    print("\n  下载完成，正在合并...")
    with open(OUT, "wb") as out:
        for i in range(N_THREADS):
            with open("part_%d" % i, "rb") as f:
                while True:
                    buf = f.read(1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)

    size = os.path.getsize(OUT)
    print("  合并后大小: %d 字节 (应为 %d)" % (size, TOTAL))
    if size != TOTAL:
        print("  !! 大小不符，可能某块失败，请重跑本脚本（会续传）")
        return 1

    for i in range(N_THREADS):
        try:
            os.remove("part_%d" % i)
        except OSError:
            pass
    print("  全部完成 ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
