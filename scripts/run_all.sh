#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# RingMo-World 端到端入口：干净 checkout → 预处理 → 推理 → 挑帧 → 月度产品。
#
#
# 用法：
#   bash scripts/run_all.sh                      # 全流程
#   bash scripts/run_all.sh --dry-run            # 只打印将要执行的命令与检查
#   bash scripts/run_all.sh --skip-preprocess    # 已有 work/ 时跳过 step1–step3
#   bash scripts/run_all.sh --skip-inference     # 已有 out/ 时跳过 run_months.py
#   bash scripts/run_all.sh --with-prediction    # 额外跑论文的视频预测分支
#
# 必填环境变量（可写进 configs/ringmoworld.env，脚本会自动加载）：
#   OPTICAL_TIF_DIR      原始多时相栅格目录（GeoTIFF 或 PNG）
#   COGVIDEOX_FUN_ROOT   CogVideoX-Fun 仓库根（必须 checkout 到 6c39567168）
#   MODEL_DIR            CogVideoX-Fun-V1.1-2b-InP 模型目录
#   LORA_PATH            LoRA 权重（.safetensors）
#   IJEPA_FEAT_DIR       JEPA 条件特征目录（tools/extract_ijepa.py 产出）。
#                        推理侧默认**强制要求**：训练喂的是 3072 文本 + 1024 JEPA 的 4096 维，
#                        而 encode_prompt 默认给纯文本 4096 维 —— 维度相同、不报错，但条件是错的。
# 可选：
#   DATA_DIR             锚点目录（默认 <repo>/src）
#   OUTDIR               推理输出（默认 <repo>/out）
#   GEN_DIR              挑帧输出（默认 <repo>/gen）
#   MONTHLY_OUT_ROOT     产品根目录（默认 <repo>/outputs）
#   PRED_DATA_ROOT       --with-prediction 时含 SOSB_512/DOSB_512/DODB_512 的根目录
#   NUM_EXPERTS          --with-prediction 的 LoRA 专家数（默认 3；单专家 ckpt 必须设 1，否则报错）
#   PRED_PROTOCOL        --with-prediction 的协议：paper（默认，4入4出/256²/motion index）
#                        或 i2v512（复现集群口径，4入5出/512²/按目录名）
#   PRED_ROUTING         专家路由：motion-index（默认，论文）或 dirname（集群口径）
#   ROI_DIR              ROI 掩码目录（<seq_id>.{png,jpg,npy}）；论文要求路由在给定区域上算
#   ALLOW_NO_IJEPA=1     允许不传 JEPA 特征（纯文本条件，仅供对照实验；与训练不一致）
#   ALLOW_UNHARMONIZED_ANCHORS=1
#                        允许用未辐射归一的 work/*_<WORK_SIZE>.png 作锚点
#                        （仅用于跑通流程）
#
# 产出（默认路径）：
#   out/<段名>/f00…f44.png            推理原始序列
#   gen/<段名>_<帧号>.png             月度产品实际用到的 7 帧
#   outputs/monthly_optical/2024-XX.png   12 个月度影像
#   outputs/monthly_sheet_2024_4x3.png  4×3 拼图
#   outputs/monthly_sequence_2024.mp4      带标注短片
#   outputs/monthly_sequence_2024_raw.mp4  无标注原片
#
# 环境要求：
#   - 推理阶段需要 CUDA GPU；预处理与后处理只要 CPU。
#   - 锚点取 step3 产出的已辐射归一影像 work/<日期>_<2×WORK_SIZE>h.png。
#     设 ALLOW_UNHARMONIZED_ANCHORS=1 可改用 step1 的未归一影像。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python}"
DRY=0
SKIP_PRE=0
SKIP_INFER=0
SKIP_POST=0
WITH_PRED=0
STEPS="${STEPS:-50}"
SEED="${SEED:-43}"
SIZE="${S:-${WORK_SIZE:-1024}}"
WORK_SIZE="${WORK_SIZE:-1024}"
FORCE_ANCHORS=0

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)          DRY=1 ;;
    --skip-preprocess)  SKIP_PRE=1 ;;
    --skip-inference)   SKIP_INFER=1 ;;
    --skip-postprocess) SKIP_POST=1 ;;
    --with-prediction)  WITH_PRED=1 ;;
    --force-anchors)    FORCE_ANCHORS=1 ;;
    --steps)            STEPS="$2"; shift ;;
    --seed)             SEED="$2"; shift ;;
    --size)             SIZE="$2"; shift ;;
    --work-size)        WORK_SIZE="$2"; shift ;;
    -h|--help)          sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "未知参数：$1（--help 看用法）" >&2; exit 2 ;;
  esac
  shift
done

# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------
ENV_FILE="${ENV_FILE:-$ROOT/configs/ringmoworld.env}"
if [ -f "$ENV_FILE" ]; then
  echo "[cfg] 加载 $ENV_FILE"
  set -a
  # shellcheck disable=SC1090
  . "$ENV_FILE"
  set +a
else
  echo "[cfg] 未找到 $ENV_FILE —— 依赖当前 shell 里已导出的环境变量"
fi

DATA_DIR="${DATA_DIR:-$ROOT/src}"
OUTDIR="${OUTDIR:-$ROOT/out}"
GEN_DIR="${GEN_DIR:-$ROOT/gen}"
MONTHLY_OUT_ROOT="${MONTHLY_OUT_ROOT:-$ROOT/outputs}"
MONTHLY_OUT_DIR="${MONTHLY_OUT_DIR:-$MONTHLY_OUT_ROOT/monthly_optical}"
export DATA_DIR OUTDIR GEN_DIR MONTHLY_OUT_ROOT MONTHLY_OUT_DIR WORK_SIZE

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
run() {
  if [ "$DRY" = "1" ]; then
    printf '[dry-run] %s\n' "$*"
  else
    printf '\n+ %s\n' "$*"
    "$@"
  fi
}

require_path() {  # require_path <路径> <用途说明>
  if [ ! -e "$1" ]; then
    if [ "$DRY" = "1" ]; then
      echo "[预检-仅提示] 缺少 $2：${1:-（未设置）}"
      return 0
    fi
    echo "[预检失败] 缺少 $2：${1:-（未设置）}" >&2
    exit 1
  fi
  echo "[预检] $2 OK：$1"
}

count_files() {  # count_files <glob 目录> <模式>
  find "$1" -maxdepth 1 -name "$2" 2>/dev/null | wc -l | tr -d ' '
}

# ---------------------------------------------------------------------------
# 预检
# ---------------------------------------------------------------------------
echo "=== 预检 ==="
if [ "$WORK_SIZE" -le 0 ] || [ $(( WORK_SIZE % 16 )) -ne 0 ]; then
  echo "[预检失败] WORK_SIZE=$WORK_SIZE 必须是 16 的正整数倍（扩散模型的潜空间步长）" >&2
  exit 1
fi

if [ "$SKIP_PRE" = "0" ]; then
  require_path "${OPTICAL_TIF_DIR:-}" "原始栅格目录 OPTICAL_TIF_DIR"
fi

if [ "$SKIP_INFER" = "0" ]; then
  require_path "${COGVIDEOX_FUN_ROOT:-}" "CogVideoX-Fun 根目录 COGVIDEOX_FUN_ROOT"
  require_path "${MODEL_DIR:-}" "模型目录 MODEL_DIR"
  require_path "${LORA_PATH:-}" "LoRA 权重 LORA_PATH"
  # 推理侧 JEPA 条件：训练时喂的是 3072 文本 + 1024 JEPA 拼成的 4096 维，
  # 而 encode_prompt 默认产出纯文本 4096 维 —— 维度相同 ⇒ 不报错但条件是错的。
  # 所以默认强制要求特征目录；确实要跑纯文本对照实验时显式设 ALLOW_NO_IJEPA=1。
  if [ "${ALLOW_NO_IJEPA:-0}" != "1" ]; then
    require_path "${IJEPA_FEAT_DIR:-}" "JEPA 特征目录 IJEPA_FEAT_DIR（run_months.py 按 <起始锚点>.npy 查找）"
  else
    echo "[预检] ALLOW_NO_IJEPA=1 ⇒ 推理将使用**纯文本 4096 维条件**，与训练不一致（仅供对照实验）"
  fi
fi

if [ "$WITH_PRED" = "1" ]; then
  require_path "${PRED_DATA_ROOT:-}" "预测数据根 PRED_DATA_ROOT"
  if [ "${ALLOW_NO_IJEPA:-0}" != "1" ]; then
    require_path "${IJEPA_FEAT_DIR:-}" "JEPA 特征目录 IJEPA_FEAT_DIR（run_prediction.py 按 <seq_id>.npy 查找）"
  fi
fi

# 环境自检：缺包只提示，真正的报错留给各步骤（--dry-run 时不阻断）
if [ "$DRY" = "0" ]; then
  "$PY" tools/check_env.py --only cpu || echo "[提示] CPU 侧依赖不全，见上方列表"
  if [ "$SKIP_INFER" = "0" ]; then
    "$PY" tools/check_env.py --only infer || echo "[提示] 推理侧依赖不全，见上方列表"
  fi
fi

# ---------------------------------------------------------------------------
# 1. 预处理：降采样 → 诊断 → 辐射统一
# ---------------------------------------------------------------------------
if [ "$SKIP_PRE" = "0" ]; then
  echo "=== 1/5 预处理 ==="
  run "$PY" scripts/preprocess/step1_downsample.py
  run "$PY" scripts/preprocess/step2_diagnose.py
  run "$PY" scripts/preprocess/step3_harmonize.py
else
  echo "=== 1/5 预处理（跳过）==="
fi

# ---------------------------------------------------------------------------
# 2. 锚点就位：work/<日期>_<2×WORK_SIZE>h.png → $DATA_DIR/<日期>.png
#    run_months.py 按「日期.png」找锚点（内部会 resize 到 --size），
#    这一步把两侧接上（src/*.png 已在 .gitignore 里，不会被提交）。
#    锚点用 step3 的已辐射归一影像，与 step4 月度产品同源。
#    设 ALLOW_UNHARMONIZED_ANCHORS=1 可改用 step1 的未归一影像。
# ---------------------------------------------------------------------------
echo "=== 2/5 锚点就位 ==="
ANCHOR_SIZE=$(( WORK_SIZE * 2 ))
if [ "${ALLOW_UNHARMONIZED_ANCHORS:-0}" = "1" ]; then
  ANCHOR_PATTERN="*_${WORK_SIZE}.png"
  echo "[锚点] ALLOW_UNHARMONIZED_ANCHORS=1 ⇒ 使用未辐射归一的 *_${WORK_SIZE}.png"
else
  ANCHOR_PATTERN="*_${ANCHOR_SIZE}h.png"
fi
n_work=$(count_files "$ROOT/work" "$ANCHOR_PATTERN")
if [ "$n_work" -eq 0 ]; then
  echo "[预检失败] work/ 下没有 $ANCHOR_PATTERN，无法准备锚点。" >&2
  if [ "${ALLOW_UNHARMONIZED_ANCHORS:-0}" != "1" ]; then
    echo "          step3_harmonize.py 会产出 *_${ANCHOR_SIZE}h.png（已辐射归一）；" >&2
    echo "          若只想跑通流程，设 ALLOW_UNHARMONIZED_ANCHORS=1 改用未归一锚点。" >&2
  else
    echo "          去掉 --skip-preprocess 让 step1 先产出，或检查 WORK_SIZE。" >&2
  fi
  exit 1
fi
if [ "$DRY" = "0" ]; then
  mkdir -p "$DATA_DIR"
fi
for f in "$ROOT"/work/$ANCHOR_PATTERN; do
  [ -e "$f" ] || continue
  base=$(basename "$f")
  date="${base%_${ANCHOR_SIZE}h.png}"
  [ "$date" = "$base" ] && date="${base%_${WORK_SIZE}.png}"
  dst="$DATA_DIR/$date.png"
  if [ -e "$dst" ] && [ "$FORCE_ANCHORS" = "0" ]; then
    echo "[锚点] 已存在，跳过：$dst"
  else
    run cp "$f" "$dst"
  fi
done

# ---------------------------------------------------------------------------
# 3. 推理：CogVideoX-Fun 插帧
# ---------------------------------------------------------------------------
if [ "$SKIP_INFER" = "0" ]; then
  echo "=== 3/5 推理（run_months.py）==="
  if [ "${ALLOW_NO_IJEPA:-0}" = "1" ]; then
    run "$PY" scripts/inference/run_months.py --steps "$STEPS" --seed "$SEED" --size "$SIZE"
  else
    # 用 ${IJEPA_FEAT_DIR:-} 兼容 set -u
    #    裸 $IJEPA_FEAT_DIR 会在这里抛 "unbound variable" 把 dry-run 打断（修）。
    if [ -z "${IJEPA_FEAT_DIR:-}" ] && [ "$DRY" = "1" ]; then
      echo "[dry-run] IJEPA_FEAT_DIR 未设置：非 dry-run 时预检会在此处 exit 1"
    fi
    run "$PY" scripts/inference/run_months.py --steps "$STEPS" --seed "$SEED" --size "$SIZE" \
        --ijepa-feat-dir "${IJEPA_FEAT_DIR:-}"
  fi
else
  echo "=== 3/5 推理（跳过）==="
fi

# ---------------------------------------------------------------------------
# 4. 挑帧：out/<段>/fNN.png → gen/<段>_NN.png（帧号按公式现算）
# ---------------------------------------------------------------------------
echo "=== 4/5 挑帧 ==="
run "$PY" scripts/postprocess/select_frames.py --out-dir "$OUTDIR" --gen-dir "$GEN_DIR" --force
run "$PY" scripts/postprocess/select_frames.py --verify-step4

# ---------------------------------------------------------------------------
# 5. 后处理：月度组装 → 视频
# ---------------------------------------------------------------------------
if [ "$SKIP_POST" = "0" ]; then
  echo "=== 5/5 后处理 ==="
  run "$PY" scripts/postprocess/step4_assemble.py
  run "$PY" scripts/postprocess/step5_video.py
  run "$PY" scripts/postprocess/step6_raw.py
else
  echo "=== 5/5 后处理（跳过）==="
fi

# ---------------------------------------------------------------------------
# 可选：论文视频预测分支
# ---------------------------------------------------------------------------
if [ "$WITH_PRED" = "1" ]; then
  echo "=== 附加：视频预测（run_prediction.py）==="
  # 不传 --rank / --alpha：run_prediction.py 会从 ckpt 反推（lora_down.weight.shape[0] / *.alpha），
  # 并校验「实际加载键数 > 0」与「lora_up 非零」——单专家 ckpt 配 --num-experts 3 会直接报错，
  # 而不是静默退化成基座模型。
  # 用 ${VAR:-} 兼容 set -u
  #    裸引用会抛 "unbound variable" 把 dry-run 打断（修）。
  #
  # 协议（起默认按论文）：
  #   PRED_PROTOCOL=paper（默认）  4 帧入 → 4 帧出、256²、motion index 路由
  #                               （论文 Experiment.tex L304/L307、L21）
  #   PRED_PROTOCOL=i2v512         4 条件 + 5 预测、512²、按目录名路由
  #                               （4 入 5 出、512²、按目录名路由）
  # 路由：PRED_ROUTING=motion-index（默认，论文）/ dirname（集群口径）
  # ROI：ROI_DIR 给了就按论文在给定区域上算 index（Experiment.tex L21）
  _pred_args="--data-root ${PRED_DATA_ROOT:-} --ckpt ${LORA_PATH:-}"
  _pred_args="$_pred_args --num-experts ${NUM_EXPERTS:-3} --steps $STEPS --seed $SEED"
  _pred_args="$_pred_args --protocol ${PRED_PROTOCOL:-paper} --routing ${PRED_ROUTING:-motion-index}"
  if [ -n "${ROI_DIR:-}" ]; then
    _pred_args="$_pred_args --roi-dir $ROI_DIR"
  fi
  if [ "${ALLOW_NO_IJEPA:-0}" != "1" ]; then
    if [ -z "${IJEPA_FEAT_DIR:-}" ] && [ "$DRY" = "1" ]; then
      echo "[dry-run] IJEPA_FEAT_DIR 未设置：非 dry-run 时预检会在此处 exit 1"
    fi
    _pred_args="$_pred_args --ijepa-feat-dir ${IJEPA_FEAT_DIR:-}"
  fi
  # shellcheck disable=SC2086
  run "$PY" scripts/inference/run_prediction.py $_pred_args
fi

# ---------------------------------------------------------------------------
# 收尾：列出产物
# ---------------------------------------------------------------------------
echo ""
echo "=== 产物 ==="
echo "推理序列      : $OUTDIR/<段名>/f00…f44.png"
echo "月度用帧      : $GEN_DIR/<段名>_<帧号>.png"
echo "月度影像      : $MONTHLY_OUT_DIR/2024-01.png … 2024-12.png"
echo "4×3 拼图      : $MONTHLY_OUT_ROOT/monthly_sheet_2024_4x3.png"
echo "带标注短片    : $MONTHLY_OUT_ROOT/monthly_sequence_2024.mp4"
echo "无标注原片    : $MONTHLY_OUT_ROOT/monthly_sequence_2024_raw.mp4"
if [ "$DRY" = "1" ]; then
  echo ""
  echo "--dry-run：没有执行任何步骤。"
fi
