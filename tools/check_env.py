# -*- coding: utf-8 -*-
"""环境自检：把当前机器的实际版本与 requirements-lock.txt 逐项比对。

只用标准库，不依赖 numpy / torch，因此可以在任何机器上先跑一遍，看缺什么。

用法：
  python tools/check_env.py                 # 全量比对
  python tools/check_env.py --only cpu      # 只查 CPU 侧（numpy / Pillow / opencv-python）
  python tools/check_env.py --only infer    # 只查推理侧（torch / diffusers / ...）
  python tools/check_env.py --only data     # 只查数据准备侧（decord / av）
  python tools/check_env.py --freeze        # 输出 pip freeze 风格的回填片段
  python tools/check_env.py --json          # 机器可读输出

退出码：
  0  全部固定版本一致（缺失的包如果只是下界约束，视为通过）
  1  有固定版本不一致 / 已安装版本低于下界 / --only 范围内缺包
  2  找不到 requirements-lock.txt

`--only cpu` / `--only infer` **不会**检查 decord / av。只有要跑
   `scripts/preprocess/build_i2v512.py`（顶层 import decord）或
   `tools/extract_ijepa.py` 的视频分支（函数内 import av）时才需要 `--only data`。
"""
import argparse
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys

LOCK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "requirements-lock.txt")

# 分组标记：解析锁定文件时按注释里的「CPU 侧 / 推理侧」切换

REQ_RE = re.compile(r"^([A-Za-z0-9_.\-]+)\s*(==|>=|<=|>|<|~=)\s*([^\s#]+)\s*$")


def parse_lock(path):
    """解析 requirements-lock.txt，返回 [(group, name, op, version)]。

    分组靠注释里的标记识别：
      'CPU 侧'    → cpu
      '推理侧'    → infer
      '数据准备侧' → data
    其余注释行一律忽略（文件里第 4 组只是约束说明，没有 requirement 行）。

    标记必须写在组标题注释里：新组若不带任何标记，其中的 requirement 行会被
    归到**上一个**组（曾导致 decord / av 被误算进 infer 组）。
    """
    items = []
    group = None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            stripped = line.strip()
            if stripped.startswith("#"):
                if "CPU 侧" in stripped:
                    group = "cpu"
                elif "推理侧" in stripped:
                    group = "infer"
                elif "数据准备侧" in stripped:
                    group = "data"
                continue
            if not stripped:
                continue
            m = REQ_RE.match(stripped)
            if not m or group is None:
                continue
            items.append((group, m.group(1), m.group(2), m.group(3)))
    return items


def installed_version(name):
    """返回 (版本号, 来源)；查不到返回 (None, None)。"""
    try:
        return md.version(name), "metadata"
    except md.PackageNotFoundError:
        pass
    # opencv-python 装出来也可能是 cv2 的 dist-info，名字不统一时再试一次
    alt = {"opencv-python": "opencv-python-headless",
           "Pillow": "pillow"}.get(name)
    if alt:
        try:
            return md.version(alt), "metadata(%s)" % alt
        except md.PackageNotFoundError:
            pass
    return None, None


def cmp_version(a, b):
    """朴素版本比较：按数字段逐段比，够用且不引入 packaging 依赖。"""
    def key(v):
        parts = re.split(r"[.\-+]", v)
        out = []
        for p in parts:
            out.append(int(p) if p.isdigit() else p)
        return out
    ka, kb = key(a), key(b)
    n = max(len(ka), len(kb))
    ka += [0] * (n - len(ka))
    kb += [0] * (n - len(kb))
    for x, y in zip(ka, kb):
        if isinstance(x, int) and isinstance(y, int):
            if x != y:
                return -1 if x < y else 1
        else:
            sx, sy = str(x), str(y)
            if sx != sy:
                return -1 if sx < sy else 1
    return 0


def cuda_info():
    """尽量取到 CUDA / 驱动信息；取不到就返回 None，不报错。"""
    info = {}
    try:
        import torch  # noqa: F401
        info["torch_cuda_build"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu0"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch_cuda_build"] = None
        info["cuda_available"] = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        if out.returncode == 0:
            info["nvidia_smi"] = [x.strip() for x in out.stdout.strip().splitlines()]
    except Exception:
        pass
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock", default=LOCK, help="锁定文件路径（默认仓库根的 requirements-lock.txt）")
    ap.add_argument("--only", choices=["cpu", "infer", "data"], help="只检查某一组")
    ap.add_argument("--freeze", action="store_true", help="输出 pip freeze 风格回填片段")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args()

    if not os.path.exists(args.lock):
        print("找不到锁定文件：%s" % args.lock, file=sys.stderr)
        sys.exit(2)

    items = parse_lock(args.lock)
    if args.only:
        items = [it for it in items if it[0] == args.only]

    rows = []
    bad = 0
    for group, name, op, want in items:
        have, src = installed_version(name)
        if have is None:
            status = "MISSING"
            bad += 1
        elif op == "==":
            status = "OK" if cmp_version(have, want) == 0 else "MISMATCH"
            if status != "OK":
                bad += 1
        elif op == ">=":
            status = "OK" if cmp_version(have, want) >= 0 else "TOO_LOW"
            if status != "OK":
                bad += 1
        else:
            status = "CHECK"
        rows.append(dict(group=group, name=name, op=op, want=want,
                         have=have, source=src, status=status))

    if args.freeze:
        print("# 回填片段（把对应行替换进 requirements-lock.txt）")
        for r in rows:
            if r["have"]:
                print("%s==%s" % (r["name"], r["have"]))
            else:
                print("# %s  未安装" % r["name"])
        return 0

    env = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "cuda": cuda_info(),
    }

    if args.json:
        print(json.dumps({"env": env, "packages": rows, "bad": bad},
                         ensure_ascii=False, indent=2))
        return 1 if bad else 0

    print("Python %s  (%s)" % (env["python"], env["platform"]))
    cu = env["cuda"]
    if cu.get("nvidia_smi"):
        for line in cu["nvidia_smi"]:
            print("nvidia-smi: %s" % line)
    if cu.get("torch_cuda_build"):
        print("torch CUDA build: %s  available=%s  gpus=%s"
              % (cu["torch_cuda_build"], cu["cuda_available"], cu.get("gpu_count")))
    print("")
    print("%-6s %-18s %-6s %-16s %-16s %s" % ("组", "包", "约束", "锁定版本", "实际版本", "状态"))
    for r in rows:
        print("%-6s %-18s %-6s %-16s %-16s %s"
              % (r["group"], r["name"], r["op"], r["want"], r["have"] or "-", r["status"]))
    print("")
    print("不合规项：%d" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
