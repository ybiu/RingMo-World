# -*- coding: utf-8 -*-
"""清单与校验和生成 / 校验工具（manifest + checksum）。

用途：把一个目录树固化成「相对路径 + 字节数 + sha256」的清单，供论文复现与发布校验使用。
同一份清单可以在另一台机器上用 --verify 复核，确认数据没有被改动、也没有缺文件。

用法：
  # 生成清单（默认 sha256，8 线程）
  python tools/make_manifest.py /path/to/dataset --out docs/manifests/dataset.tsv

  # 只统计数量与体积，不算哈希（数据很大、只想先看规模时用）
  python tools/make_manifest.py /path/to/dataset --out /dev/null --no-hash

  # 用已有清单复核磁盘内容；不一致时退出码为 1
  python tools/make_manifest.py /path/to/dataset --verify docs/manifests/dataset.tsv

输出：
  <out>               TSV，三列：relpath  size_bytes  sha256（--no-hash 时第三列为 "-"）
  <out>.summary.json  汇总：根目录、文件数、总字节数、哈希算法、生成时间（UTC）

约定：
  - 相对路径一律用 "/" 分隔，避免 Windows 与 Linux 清单不可比；
  - 清单按相对路径字典序排序，保证重复生成逐字节一致（不含时间戳的 TSV 部分）；
  - 符号链接不跟随，只记录普通文件；空目录不记录。
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

CHUNK = 8 * 1024 * 1024  # 8 MB，兼顾大文件吞吐与内存


def sha256_of(path):
    """计算单个文件的 sha256（分块读取，避免一次性载入大权重）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def walk_files(root):
    """返回排序后的 (相对路径, 绝对路径, 字节数) 列表。"""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            ap = os.path.join(dirpath, name)
            if os.path.islink(ap) or not os.path.isfile(ap):
                continue
            rel = os.path.relpath(ap, root).replace(os.sep, "/")
            try:
                size = os.path.getsize(ap)
            except OSError:
                continue
            out.append((rel, ap, size))
    out.sort(key=lambda t: t[0])
    return out


def read_manifest(path):
    """读取 TSV 清单，返回 {relpath: (size, sha256)}。"""
    table = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise SystemExit("清单格式错误（应为 3 列 tab 分隔）：%r" % line)
            table[parts[0]] = (int(parts[1]), parts[2])
    return table


def cmd_generate(args):
    files = walk_files(args.root)
    total = sum(t[2] for t in files)
    print("[scan] %s: %d 个文件, %.2f GB" % (args.root, len(files), total / 1024 ** 3), flush=True)

    if args.no_hash:
        digests = ["-"] * len(files)
    else:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            digests = list(ex.map(lambda t: sha256_of(t[1]), files))
        print("[hash] %s 完成, 用时 %.1f s" % (args.algo, time.time() - t0), flush=True)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("# relpath\tsize_bytes\tsha256\n")
        for (rel, _ap, size), dg in zip(files, digests):
            f.write("%s\t%d\t%s\n" % (rel, size, dg))

    summary = {
        "root_label": args.label or os.path.basename(os.path.normpath(args.root)),
        "file_count": len(files),
        "total_bytes": total,
        "hash": None if args.no_hash else args.algo,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest": os.path.basename(args.out),
    }
    with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("[write] %s" % args.out, flush=True)
    print("[write] %s.summary.json" % args.out, flush=True)


def cmd_verify(args):
    table = read_manifest(args.verify)
    files = walk_files(args.root)
    on_disk = {rel: (ap, size) for rel, ap, size in files}

    missing = sorted(set(table) - set(on_disk))          # 清单里有、磁盘上没有
    extra = sorted(set(on_disk) - set(table))            # 磁盘上有、清单里没有
    size_bad, hash_bad = [], []
    todo = []
    for rel, (size, sha) in table.items():
        if rel not in on_disk:
            continue
        ap, dsize = on_disk[rel]
        if dsize != size:
            size_bad.append((rel, size, dsize))
            continue
        if sha != "-" and not args.no_hash:
            todo.append((rel, ap, sha))

    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            got = list(ex.map(lambda t: sha256_of(t[1]), todo))
        for (rel, _ap, want), have in zip(todo, got):
            if have != want:
                hash_bad.append((rel, want, have))

    print("[verify] 清单条目 %d, 磁盘文件 %d" % (len(table), len(on_disk)))
    print("[verify] 缺失 %d, 多余 %d, 大小不符 %d, 哈希不符 %d"
          % (len(missing), len(extra), len(size_bad), len(hash_bad)))
    for rel in missing[:20]:
        print("  缺失: %s" % rel)
    for rel in extra[:20]:
        print("  多余: %s" % rel)
    for rel, want, have in size_bad[:20]:
        print("  大小: %s 清单=%d 磁盘=%d" % (rel, want, have))
    for rel, want, have in hash_bad[:20]:
        print("  哈希: %s 清单=%s 磁盘=%s" % (rel, want[:12], have[:12]))
    ok = not (missing or extra or size_bad or hash_bad)
    print("[verify] %s" % ("一致" if ok else "不一致"), flush=True)
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="要清点的根目录")
    ap.add_argument("--out", help="输出 TSV 路径（生成模式）")
    ap.add_argument("--label", help="summary 里记录的数据集标签（默认取根目录名；"
                                    "不要把本机绝对路径写进要发布的清单）")
    ap.add_argument("--verify", help="已有清单路径（校验模式）")
    ap.add_argument("--no-hash", action="store_true", help="只记录大小，不计算哈希")
    ap.add_argument("--algo", default="sha256", choices=["sha256"], help="哈希算法（目前只支持 sha256）")
    ap.add_argument("--workers", type=int, default=8, help="哈希线程数（默认 8）")
    args = ap.parse_args()

    if bool(args.out) == bool(args.verify):
        raise SystemExit("必须且只能指定 --out 或 --verify 之一")
    if args.verify:
        cmd_verify(args)
    else:
        cmd_generate(args)


if __name__ == "__main__":
    main()
