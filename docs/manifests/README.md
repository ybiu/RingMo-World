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

## 尚未覆盖的部分（发布前必须补）

清单覆盖「fixed train, validation, and test manifests with counts
and checksums」。目前**只有模型权重这一份落地**，数据集清单还缺，原因是：

1. 2026-12-04 复核时 175 / 182 节点 SSH 不可达（Connection refused / timeout），无法在服务器上清点；
2. 这些数据本身尚未公开发布（见 `docs/datasets.md`）。

待补的清单：

| 对象 | 期望内容 |
|---|---|
| I-JEPA 遥感预训练集 | 图像清单、train/val/test 划分、数量、sha256 |
| `chinacity_512_train` + `meta_train_info.json` | 样本清单与元数据校验和 |
| `SOSB_512` / `DOSB_512` / `DODB_512` | 每个 split 的序列数、帧数、sha256 |
| 成都 5 张锚点影像（及原始 TIFF） | 文件名、尺寸、sha256、来源与许可 |

在服务器上补做的命令（按实际路径替换）：

```bash
python tools/make_manifest.py /path/to/SOSB_512 --out docs/manifests/sosb_512.tsv --label SOSB_512
python tools/make_manifest.py /path/to/DOSB_512 --out docs/manifests/dosb_512.tsv --label DOSB_512
python tools/make_manifest.py /path/to/DODB_512 --out docs/manifests/dodb_512.tsv --label DODB_512
python tools/make_manifest.py /path/to/chinacity_512_train --out docs/manifests/chinacity_512_train.tsv --label chinacity_512_train
```

## 公开前注意

清单里的哈希本身不泄露文件内容，但会暴露**文件数量与总体积**。对尚未公开的私有数据，
请与作者确认是否随仓库一起发布清单，或只发布数量与划分规则、把哈希留在内部。
