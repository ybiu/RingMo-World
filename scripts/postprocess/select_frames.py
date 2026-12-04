# -*- coding: utf-8 -*-
"""把推理产出的整段序列挑成月度产品所需的帧（out/ → gen/）。

为什么需要这一步：
  scripts/inference/run_months.py 把每段 45 帧写到 out/<段名>/f00.png … f44.png；
  scripts/postprocess/step4_assemble.py 读取的是 gen/<段名>_<帧号>.png（例如 gen/feb_may_15.png）。
  仓库里原先没有把这两侧接起来的脚本，帧号是人工挑的 —— 这就是「端到端」跑不通的缺口。

帧号不再写死，按公式现算：
    idx = floor( (m - m0) / (m1 - m0) * (n - 1) + 0.5 )
其中 m 是目标月份，m0/m1 是该段两端锚点对应的月份，n 是该段总帧数。
默认成都配置下它算出的正是历史上人工挑的 7 个帧号（见 --self-test）。

只用标准库，不依赖 numpy / Pillow，因此可以在没有 GPU 的机器上先验证。

用法：
  # 按默认计划挑帧
  python scripts/postprocess/select_frames.py

  # 只看会做什么，不落盘
  python scripts/postprocess/select_frames.py --dry-run

  # 核对 step4_assemble.py 里硬编码的 PLAN 与本脚本算出的帧号是否一致
  python scripts/postprocess/select_frames.py --verify-step4

  # 验证公式确实复现历史帧号 15/29 与 07/15/22/29/37
  python scripts/postprocess/select_frames.py --self-test

退出码：0 成功；1 有源帧缺失或核对不一致；2 计划文件/step4 结构无法解析。
"""
import argparse
import json
import math
import os
import shutil
import sys

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_PLAN = os.path.join(BASE, "configs", "months_plan.json")
STEP4 = os.path.join(BASE, "scripts", "postprocess", "step4_assemble.py")

# 历史上人工挑的帧号（成都 2024 月度产品），用于 --self-test 证明公式等价
LEGACY = {"feb_may": {3: 15, 4: 29},
          "may_nov": {6: 7, 7: 15, 8: 22, 9: 29, 10: 37}}


def frame_index(m, m0, m1, n):
    """月份 m 在 [m0, m1] 段内的帧号（四舍五入，half-up）。"""
    x = (m - m0) / float(m1 - m0) * (n - 1)
    return int(math.floor(x + 0.5))


def load_plan(path):
    if not os.path.exists(path):
        raise SystemExit("找不到计划文件：%s" % path)
    with open(path, encoding="utf-8") as f:
        plan = json.load(f)
    for k in ("anchors", "segments"):
        if k not in plan:
            raise SystemExit("计划文件缺少字段 %r：%s" % (k, path))
    return plan


def expand(plan):
    """返回 [(月份, 段名, 帧号, 源路径, 目标文件名)]，按月份升序。"""
    items = []
    for seg in plan["segments"]:
        for m in seg["months"]:
            idx = frame_index(m, seg["m0"], seg["m1"], seg["n"])
            src = os.path.join(seg["name"], "f%02d.png" % idx)
            dst = "%s_%02d.png" % (seg["name"], idx)
            items.append((m, seg["name"], idx, src, dst))
    items.sort(key=lambda t: t[0])
    return items


def cmd_select(args, plan):
    items = expand(plan)
    out_dir = args.out_dir or os.environ.get("OUTDIR") or os.path.join(BASE, "out")
    gen_dir = args.gen_dir or os.environ.get("GEN_DIR") or os.path.join(BASE, "gen")

    print("计划：%s" % (args.plan or DEFAULT_PLAN))
    print("源目录：%s" % out_dir)
    print("目标目录：%s" % gen_dir)
    print("%-6s %-10s %-6s %-28s %s" % ("月份", "段", "帧号", "源", "目标"))
    missing = []
    for m, seg, idx, src, dst in items:
        sp = os.path.join(out_dir, src)
        dp = os.path.join(gen_dir, dst)
        exists = os.path.exists(sp)
        if not exists:
            missing.append(sp)
        flag = "" if exists else "  ← 缺失"
        print("%-6s %-10s %-6d %-28s %s%s"
              % ("2024-%02d" % m, seg, idx, src.replace(os.sep, "/"), dst, flag))
        if args.dry_run or not exists:
            continue
        if os.path.exists(dp) and not args.force:
            print("  已存在，跳过（--force 可覆盖）：%s" % dst)
            continue
        os.makedirs(gen_dir, exist_ok=True)
        shutil.copy2(sp, dp)

    if missing:
        print("")
        print("缺失 %d 个源帧：" % len(missing))
        for p in missing:
            print("  %s" % p)
        if not args.allow_missing:
            print("先跑 scripts/inference/run_months.py 生成 out/，或用 --allow-missing 跳过。")
            return 1
    if args.dry_run:
        print("")
        print("--dry-run：未写入任何文件。")
    else:
        print("")
        print("完成：%d 个月份来自生成序列。" % len(items))
    return 0


def cmd_self_test():
    """证明公式复现历史帧号。"""
    ok = True
    for seg_name, months in LEGACY.items():
        for m, want in months.items():
            if seg_name == "feb_may":
                got = frame_index(m, 2, 5, 45)
            else:
                got = frame_index(m, 5, 11, 45)
            same = got == want
            ok &= same
            print("%-8s 2024-%02d  公式=%2d  历史=%2d  %s"
                  % (seg_name, m, got, want, "OK" if same else "不一致"))
    print("公式与历史帧号%s" % ("完全一致" if ok else "不一致"))
    return 0 if ok else 1




def cmd_verify_step4(args, plan):
    """核对 ``step4_assemble.build_plan()`` 渲染出的 PLAN 与本脚本算出的帧号是否一致。

    两边读同一份 ``months_plan.json``，这里验证的是「step4 实际会读哪些文件」，
    而不是配置本身 —— 配置改了而 step4 没跟上时这里会报不一致。
    """
    if not os.path.exists(STEP4):
        print("找不到 %s" % STEP4, file=sys.stderr)
        return 2
    sys.path.insert(0, os.path.dirname(STEP4))
    try:
        import step4_assemble  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        print("无法导入 step4_assemble：%s: %s" % (type(e).__name__, e), file=sys.stderr)
        return 2

    plan_rows, _ends = step4_assemble.build_plan(plan)
    mine = {m: (seg, idx, dst) for m, seg, idx, _src, dst in expand(plan)}

    bad = 0
    checked = 0
    for mon, path, real, seg, t in plan_rows:
        base = os.path.basename(path)
        checked += 1
        if real:
            anchor = plan["anchors"].get(str(mon))
            expect = ("%s_%dh.png" % (anchor, step4_assemble.HARMONIZED_SIZE)
                      if anchor else None)
            same = expect is not None and base == expect
            if not same:
                bad += 1
            print("%d-%02d 真实  step4=%-26s 计划锚点=%-26s %s"
                  % (plan.get("year", 2024), mon, base, expect or "（计划里没有）",
                     "OK" if same else "不一致"))
            continue

        if mon not in mine:
            bad += 1
            print("%d-%02d 生成  step4=%s  但计划里没有这个月份" % (mon, base))
            continue
        _seg, _idx, dst = mine[mon]
        seg_cfg = next(s for s in plan["segments"] if s["name"] == seg)
        t_plan = (mon - seg_cfg["m0"]) / float(seg_cfg["m1"] - seg_cfg["m0"])
        same_name = base == dst
        same_t = t is not None and abs(t - t_plan) < 1e-9
        if not (same_name and same_t):
            bad += 1
        print("%d-%02d 生成  step4=%-26s 计划=%-26s t_step4=%s t_plan=%.6f %s"
              % (plan.get("year", 2024), mon, base, dst,
                 ("%.6f" % t) if t is not None else "缺失",
                 t_plan, "OK" if (same_name and same_t) else "不一致"))

    print("")
    print("核对 %d 项，不一致 %d 项" % (checked, bad))
    return 0 if bad == 0 else 1



def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=DEFAULT_PLAN, help="月度计划 JSON（默认 configs/months_plan.json）")
    ap.add_argument("--out-dir", help="推理输出目录（默认 $OUTDIR 或 <repo>/out）")
    ap.add_argument("--gen-dir", help="挑帧目标目录（默认 $GEN_DIR 或 <repo>/gen）")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不复制文件")
    ap.add_argument("--force", action="store_true", help="目标已存在时覆盖")
    ap.add_argument("--allow-missing", action="store_true", help="源帧缺失时不报错")
    ap.add_argument("--verify-step4", action="store_true",
                    help="核对 step4_assemble.py 的硬编码 PLAN 与本脚本是否一致")
    ap.add_argument("--self-test", action="store_true", help="验证公式复现历史帧号")
    args = ap.parse_args()

    if args.self_test:
        return cmd_self_test()
    plan = load_plan(args.plan)
    if args.verify_step4:
        return cmd_verify_step4(args, plan)
    return cmd_select(args, plan)


if __name__ == "__main__":
    sys.exit(main())
