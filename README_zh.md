# RingMo-World

[**English README**](README.md)

**RingMo-World: A World Modeling Framework for Dynamic Remote Sensing Perception, Understanding, Prediction, and Generation**

*IEEE Transactions on Geoscience and Remote Sensing* — 稿件 TGRS-2026-03871

Yingyan Hou, Yi Jiang, Wanxuan Lu, Liangyu Xu, Yilong Zhang, Chao Ren, Hongfeng Yu, Yixiao Wang, Xian Sun†

†通讯作者。中国科学院空天信息创新研究院。

---

## 摘要

RingMo-World 是面向动态遥感理解的世界建模框架。它在双模块架构下统一感知、理解、预测与生成任务：
世界表征模型（**WR-Model**）采用基于 JEPA 的预测式目标训练；世界生成模型（**WG-Model**）基于
CogVideoX-Fun，配按 regime 分派的 LoRA 专家。

---

## 方法

```
遥感影像
   │
   ├─ WR-Model  (external/ijepa/)
   │    基于 JEPA 的预测式目标，ViT-L 编码器
   │    时空解耦自注意力（spatial MHA → temporal MHA → MLP）
   │    超图相关模块，接在编码器输出之上
   │    任务：ERA 视频分类、时序分割、视频理解、场景图生成
   │
   └─ WG-Model  (scripts/inference/, ringmoworld_wg/)
        CogVideoX-Fun-V1.1-2b-InP + 3 个 LoRA 专家（SOSB / DOSB / DODB）
        专家路由：光流 motion index，τ = 0.7
        （scripts/inference/motion_router.py）
        对象-背景解耦生成：帧分解、背景光流扭曲、目标生成、运动状态转移
        （ringmoworld_wg/）
        任务：遥感视频预测、城市扩张预测、插帧、城市扩张插帧
```

### motion index 与 regime 路由

相邻帧之间计算稠密 Farneback 光流（4 层金字塔、21×21 窗口、5 次迭代、多项式邻域 5、σ = 1.2）。
motion index 是感兴趣区域内外的光流幅值均值，各除以 10 像素参考位移并 clip 到 [0, 1]：

```
mi_target = clip(mean|F| 区域内 / 10, 0, 1)
mi_bg     = clip(mean|F| 区域外 / 10, 0, 1)
```

阈值 τ = 0.7，regime 判定如下：

| 条件 | regime | 含义 |
|---|---|---|
| `mi_target < τ` | SOSB | 目标静止、背景静止 |
| `mi_target ≥ τ`，`mi_bg < τ` | DOSB | 目标运动、背景静止 |
| `mi_target ≥ τ`，`mi_bg ≥ τ` | DODB | 目标运动、背景运动 |

`static` 指相机与场景之间无相对位移（光流所度量者），不是「视觉不变」。季节变化、土地覆盖转换、
城市扩张只改内容不产生位移，其 motion index 仍然接近 0。

感兴趣区域由光流幅值阈值分割派生（`thr = max(0.8 px, median + 3·MAD)`，形态学闭运算 + 膨胀，
去除小连通域）；也可通过 `--roi-dir` 传入外部掩码。

---

## 目录结构

```
configs/                     运行时配置模板
  months_plan.json           哪些月份用真实锚点、哪些来自生成
  ringmoworld.env.example    环境变量模板
  segments_example.json      run_months.py 的自定义锚点对示例
docs/                        数据集说明、流程说明、文件清单
external/ijepa/              WR-Model：基于 JEPA 的表征训练
                             （时空解耦自注意力 + 超图相关模块）
external/cogvideox_fun_training/
                             WG-Model LoRA 训练叠加层（I-JEPA 条件注入 +
                             三专家 LoRA + 启动脚本），需覆盖到钉死版本的 CogVideoX-Fun
ringmoworld_wg/              WG-Model 对象-背景解耦生成：帧分解、光流扭曲、
                             运动状态、motion index、regime 路由、LoRA 专家
scripts/
  preprocess/
    step1_downsample.py      原始光学影像降采样与切片
    step2_diagnose.py        云量评分、辐射统计、配准检查
    step3_harmonize.py       跨日期辐射协调
    build_i2v512.py          构建预测 clip 与重采样后的 I-JEPA 特征索引
  inference/
    run_months.py            时序插值（锚点条件生成）
    run_prediction.py        视频预测（三专家 LoRA 路由）
    motion_router.py         motion index 计算与 regime 路由
    ijepa_cond.py            与训练一致的条件拼接（3072 文本 + 1024 I-JEPA）
  postprocess/
    select_frames.py         从 out/ 挑出月度产品所需帧到 gen/
    step4_assemble.py        月度产品组装
    step5_video.py           带标注视频导出
    step6_raw.py             无标注原片导出
  run_all.sh                 端到端入口（预处理 → 推理 → 产品）
src/                         用户提供的锚点影像（不纳入版本管理）
tools/
  patch_videox_fun.py        把 MultiExpertLoRA 装进 CogVideoX-Fun
  make_manifest.py           生成 / 校验带 sha256 的文件清单
  check_env.py               比对已安装版本与 requirements-lock.txt
  extract_ijepa.py           从视频 / 图像提取 WR-Model 特征
  check_jepa_meta.py         训练前预检清单与特征形状
  eval_interpolation.py      插帧评测指标（PSNR / SSIM / MAE / FID / FVD）
requirements.txt             依赖
requirements-lock.txt        锁定环境
```

---

## 安装

### 前置条件

- Python ≥ 3.10
- 预处理与后处理只需 CPU。
- 推理需要 CUDA GPU，PyTorch 2.5.1+cu121、diffusers 0.31.0。

### 核心依赖

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements-lock.txt` 锁定推理环境，用下面命令核对：

```bash
python tools/check_env.py            # 比对已安装版本与锁定文件
python tools/check_env.py --freeze   # 输出可直接回填的 pip freeze 片段
```

### CogVideoX-Fun（推理与训练都需要）

脚本 import `cogvideox.models.*`、`cogvideox.pipeline.pipeline_cogvideox_inpaint`、
`CogVideoX_Fun_Pipeline_Inpaint`，并调用 `CogVideoXTransformer3DModel.from_pretrained_2d(...)`。
上游在 `e1e7145c87`（2025-03-26）把 `cogvideox/` 改名为 `videox_fun/`，改名后
`from_pretrained_2d` 已不存在，因此必须钉死提交：

```bash
git clone https://github.com/aigc-apps/VideoX-Fun.git /path/to/CogVideoX-Fun
cd /path/to/CogVideoX-Fun
git checkout 6c39567168          # 2024-12-16，"Update V1.5"
export COGVIDEOX_FUN_ROOT=/path/to/CogVideoX-Fun
pip install -r $COGVIDEOX_FUN_ROOT/requirements.txt
python tools/patch_videox_fun.py $COGVIDEOX_FUN_ROOT     # 安装 MultiExpertLoRA
```

LoRA 训练还需覆盖训练叠加层并安装 `deepspeed`：

```bash
cp -r external/cogvideox_fun_training/overlay/* $COGVIDEOX_FUN_ROOT/
```

### 模型权重

下载 **CogVideoX-Fun-V1.1-2b-InP**（20 个文件 / 13,799,036,695 B；校验和见
`docs/manifests/model_weights.tsv`）：

| 来源 | 链接 |
|------|------|
| Hugging Face | [alibaba-pai/CogVideoX-Fun-V1.1-2b-InP](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-2b-InP) |
| ModelScope | [PAI-Diffusion/CogVideoX-Fun-V1.1-2b-InP](https://modelscope.cn/models/PAI-Diffusion/CogVideoX-Fun-V1.1-2b-InP) |

推理脚本读取 `MODEL_DIR`（默认
`$COGVIDEOX_FUN_ROOT/models/Diffusion_Transformer/CogVideoX-Fun-V1.1-2b-InP`），两种放法：

```bash
# (a) 放到脚本默认位置
mkdir -p $COGVIDEOX_FUN_ROOT/models/Diffusion_Transformer
mv CogVideoX-Fun-V1.1-2b-InP $COGVIDEOX_FUN_ROOT/models/Diffusion_Transformer/

# (b) 放在任意位置，在 configs/ringmoworld.env 里把 MODEL_DIR / LORA_PATH 指过去
```

`run_prediction.py --num-experts 3` 需要三专家 ckpt（`expert0.` / `expert1.` / `expert2.` 键前缀，
2205 个键 = 735 × 3）。脚本在运行前会校验实际加载的键数与非零 `lora_up` 模块数，
并从 ckpt 反推 `rank` / `alpha`。

WR-Model 预训练权重（`jepa-latest.pth.tar`）由 `tools/extract_ijepa.py --ckpt` 读取。

---

## 数据准备

预处理脚本按文件名中的 `\d{8}` 自动发现采集日期。

```bash
cp configs/ringmoworld.env.example configs/ringmoworld.env
source configs/ringmoworld.env

python scripts/preprocess/step1_downsample.py     # 原始 TIF → work/<date>_<WORK_SIZE>.png
python scripts/preprocess/step2_diagnose.py       # 云量评分、辐射统计、配准
python scripts/preprocess/step3_harmonize.py      # 协调化 work/<date>_<2×WORK_SIZE>h.png
```

| 变量 | 默认 | 说明 |
|------|------|------|
| `OPTICAL_TIF_DIR` | — | 原始光学 TIF 目录 |
| `WORK_SIZE` | `1024` | 工作分辨率（像素），须为 16 的倍数 |
| `REF_DATE` | 最后日期 | 配准参考日期 |
| `TARGET_SPAN` | `190` | 协调化目标动态范围 |

WR-Model 训练数据与 WG-Model LoRA 训练集见 [docs/datasets.md](docs/datasets.md)。

---

## 用法

### 视频预测（WG-Model）

```bash
COGVIDEOX_FUN_ROOT=/path/to/CogVideoX-Fun \
CUDA_VISIBLE_DEVICES=0 \
python scripts/inference/run_prediction.py \
    --ckpt /path/to/lora.safetensors \
    --num-experts 3 \
    --ijepa-feat-dir /path/to/vjepa_feat \
    --data-root /path/to/dataset
```

`--protocol` 提供两套协议：

| 协议 | 帧数 | 分辨率 | 专家路由 |
|---|---|---|---|
| `paper`（默认） | 4 入 → 4 出 | 256² | motion index（`--routing motion-index`） |
| `i2v512` | 4 入 → 5 出 | 512² | 目录名（`--routing dirname`） |

`--data-root` 下应有 `SOSB_<res>/`、`DOSB_<res>/`、`DODB_<res>/`，每个含序列目录
`<seq>/{1..N}.jpg`（后缀跟随 `build_i2v512.py --res`）。用 `--routing motion-index` 时，
目录名只决定去哪儿找序列，不决定用哪个专家。

条件与训练一致（`3072 文本 + 1024 I-JEPA`）；`--ijepa-feat-dir` 为必需项，
除非显式传 `--allow-no-ijepa` 做纯文本对照。

### 时序插值（WG-Model — 城市扩张示例）

两帧观测 → 45 帧中间结果。

```bash
# 内置成都示例
COGVIDEOX_FUN_ROOT=/path/to/CogVideoX-Fun \
CUDA_VISIBLE_DEVICES=0 S=1024 VTILE=1 SEQOFF=1 \
python scripts/inference/run_months.py --steps 50 --seed 43

# 自定义锚点对
python scripts/inference/run_months.py --segments configs/segments_example.json
```

把以采集日期命名的锚点 PNG（如 `20200229.png`）放进 `src/`，或设 `DATA_DIR`。
见 [src/README.md](src/README.md)。

### 端到端（干净检出 → 月度产品）

`scripts/run_all.sh` 串起全部阶段：预处理、锚点就位、推理、挑帧、月度产品组装。

```bash
cp configs/ringmoworld.env.example configs/ringmoworld.env   # 然后改路径
bash scripts/run_all.sh --dry-run                            # 先看计划
bash scripts/run_all.sh                                      # 完整跑
bash scripts/run_all.sh --skip-preprocess                    # 复用已有 work/
bash scripts/run_all.sh --with-prediction                    # 同时跑预测分支
```

产物落在 `out/`（45 帧原始序列）、`gen/`（月度产品实际用到的帧）、`outputs/`
（`monthly_optical/<year>-01…12.png`、4×3 拼图、两个 MP4）。帧号由
`configs/months_plan.json` 现算；`python scripts/postprocess/select_frames.py --verify-step4`
核对它与 `step4_assemble.py` 实际读取的文件是否一致。

### WR-Model 预训练

见 [external/ijepa/README.md](external/ijepa/README.md)。

### LoRA 训练

I-JEPA 条件注入路径、三专家 LoRA 与五个启动脚本见
[external/cogvideox_fun_training/README.md](external/cogvideox_fun_training/README.md)。

---

## 引用

```bibtex
@article{hou2026ringmoworld,
  title   = {RingMo-World: A World Modeling Framework for Dynamic Remote Sensing
             Perception, Understanding, Prediction, and Generation},
  author  = {Yingyan Hou and Yi Jiang and Wanxuan Lu and Liangyu Xu and
             Yilong Zhang and Chao Ren and Hongfeng Yu and Yixiao Wang and Xian Sun},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {Manuscript TGRS-2026-03871}
}
```

---

## 许可

本仓库以 [CC BY-NC 4.0](LICENSE) 发布。第三方组件见 [NOTICE](NOTICE)：

- `external/ijepa/` — 派生自 Meta 的 I-JEPA 代码库（Meta Platforms，CC BY-NC 4.0）
- CogVideoX-Fun / VideoX-Fun — 外部依赖（Alibaba PAI，Apache 2.0）；模型权重适用
  [CogVideoX Model License](https://huggingface.co/THUDM/CogVideoX-2b/blob/main/LICENSE)

---

## 致谢

本工作基于 Meta 的 [I-JEPA](https://github.com/facebookresearch/ijepa) 代码库与
[CogVideoX-Fun / VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun)（Alibaba PAI）。
感谢原作者开源代码。
