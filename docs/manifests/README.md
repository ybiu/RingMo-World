# 文件清单与校验和（manifests）

本目录存放「相对路径 + 字节数 + sha256」清单，用于复现与发布校验。
清单由 `tools/make_manifest.py` 生成，同一份清单可在任意机器上复核。

## 现有清单

| 文件 | 覆盖对象 | 条目数 | 总字节数 | 生成时间（UTC） |
|---|---|---:|---:|---|
| `model_weights.tsv` | `CogVideoX-Fun-V1.1-2b-InP`（含 `_LORA_/`） | 20 | 13,799,036,695 | 2026-12-04T13:02:29Z |
| `model_weights.tsv.summary.json` | 同上（汇总） | — | — | 同上 |

### 交叉核对结果（2026-12-04）

- 5 个大文件的 sha256 与服务器侧 `models/remote.sha256` **逐一相同**
  （transformer `b9ea4dab…`、vae `e25e94a8…`、text_encoder 两片 `4f2751ce…` / `f6315453…`、
  LoRA `db20c27e…`）。
- 20 个文件的字节数与下载时记录的 `models/manifest.tsv` **全部一致**。
- `python tools/make_manifest.py <权重目录> --verify docs/manifests/model_weights.tsv`
  复核通过（缺失 0 / 多余 0 / 大小不符 0 / 哈希不符 0）；故意改错一个哈希后能正确报出不一致并返回 1。

## 用法

```bash
# 生成清单（8 线程；本机 12.85 GB 用时约 6 s）
python tools/make_manifest.py /path/to/root --out docs/manifests/xxx.tsv --label 数据集名

# 只统计数量与体积，不算哈希
python tools/make_manifest.py /path/to/root --out /dev/null --no-hash

# 在另一台机器上复核
python tools/make_manifest.py /path/to/root --verify docs/manifests/xxx.tsv
```

`--label` 用来避免把本机绝对路径写进要公开的 summary。

## 数据集清单

`tools/make_manifest.py` 对任意目录生成清单，数据集与锚点影像按同样方式登记：

```bash
python tools/make_manifest.py /path/to/SOSB_512 --out docs/manifests/sosb_512.tsv --label SOSB_512
python tools/make_manifest.py /path/to/DOSB_512 --out docs/manifests/dosb_512.tsv --label DOSB_512
python tools/make_manifest.py /path/to/DODB_512 --out docs/manifests/dodb_512.tsv --label DODB_512
python tools/make_manifest.py /path/to/chinacity_512_train --out docs/manifests/chinacity_512_train.tsv --label chinacity_512_train
```

各清单登记的对象：

| 对象 | 登记内容 |
|---|---|
| I-JEPA 遥感预训练集 | 图像清单、train/val/test 划分、数量、sha256 |
| `chinacity_512_train` + `meta_train_info.json` | 样本清单与元数据校验和 |
| `SOSB_512` / `DOSB_512` / `DODB_512` | 每个 split 的序列数、帧数、sha256 |
| 成都 5 张锚点影像（及原始 TIFF） | 文件名、尺寸、sha256、来源与许可 |

数据集的来源与许可见 [../datasets.md](../datasets.md)。

