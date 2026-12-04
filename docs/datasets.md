# 数据集与下载说明

本项目有两条数据链。I-JEPA 用于学习遥感影像表征，CogVideoX-Fun LoRA 用于时空插值。下面只列训练、验证、测试和生成所需的数据，不包含 ERA 或其他下游任务数据。

## 1. I-JEPA 表征训练数据

服务器训练配置默认读取 `image_folder` 目录下的图像文件，并通过 `root_path` 指定数据根目录。当前实验使用的 RingMoWorld 遥感图像目录位于服务器：

```text
/path/to/ijepa_data/
```

这份数据是项目内部整理的遥感图像集，目前没有可确认的公开下载地址。发布仓库时需要作者补充数据授权和下载方式，或者提供一个脱敏后的公开替代集。

用于验证 I-JEPA 代码的公开替代数据可以使用 ImageNet-1K。官方 I-JEPA 仓库提供了 ImageNet-1K 配置和数据组织方式，数据本身需要从 ImageNet 官方页面申请下载。[I-JEPA 官方代码](https://github.com/facebookresearch/ijepa) · [ImageNet 官方数据页](https://www.image-net.org/download.php)

推荐的目录形式如下：

```text
ijepa_data/
└── imagefolder/
    ├── class_a/
    ├── class_b/
    └── ...
```

## 2. I-JEPA 训练、验证和测试划分

当前 I-JEPA 代码使用自监督预训练方式，没有单独的监督标签测试集。预训练阶段使用训练图像目录，模型验证通常通过独立的线性评估或下游任务完成。

公开发布时建议提供以下划分信息：

```text
train.txt      预训练图像清单
val.txt        线性评估或模型选择图像清单
test.txt       最终报告指标使用的图像清单
```

服务器当前目录没有随代码保存这三份公开清单，因此论文中的具体数量、区域分布和去重规则需要从原始实验记录补齐。

## 3. CogVideoX-Fun LoRA 微调数据

成都场景的 LoRA 训练数据位于服务器：

```text
/path/to/chinacity_512_train
/path/to/meta_train_info.json
```

该数据包含中国城市遥感影像训练样本，当前没有可确认的公开下载链接。`meta_train_info.json` 是训练脚本读取的元数据文件，发布时需要和图像目录一起提供，并说明图像来源、授权范围、去重策略和训练/验证划分。

对应的训练启动脚本是：

```text
/path/to/CogVideoX-Fun/scripts/train_lora_yi_deepspeed_chinacity_0326.sh
```

LoRA 权重位于：

```text
/path/to/checkpoint-500/
```

权重文件本身不属于数据集，发布时需要单独说明下载地址和许可证。

## 4. 成都时空补全输入和测试数据

当前生成任务使用 5 张真实锚点影像：

```text
20200229.png
20220116.png
20231127.png
20250113.png
20250525.png
```

服务器位置：

```text
/path/to/ringmoworld/src/
```

这些影像是本项目场景数据，目前没有公开下载链接。它们需要在发布前补充原始数据来源、许可和可再分发状态。

生成任务当前把锚点按名义月份映射到 2024 年，并在两个时间区间生成中间帧。当前仓库没有独立的公开 test split，也没有用于量化评价的真值中间月份。现有 `out/` 和 `out1024/` 内容属于生成结果，不能替代测试集。

## 5. 发布前必须补齐的链接

开源仓库可以直接链接到：

- I-JEPA 官方代码和配置，见 [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa)。
- ImageNet-1K 官方申请和下载页面，见 [ImageNet download](https://www.image-net.org/download.php)。
- CogVideoX-Fun 官方代码仓库和模型说明，见 [aigc-apps/VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun)。

作者需要自行补充以下内部资源的公开地址：

- RingMoWorld I-JEPA 遥感预训练集。
- `chinacity_512_train` 和 `meta_train_info.json`。
- 五张成都锚点影像及其原始 TIFF。
- CogVideoX-Fun 基础模型和本项目 LoRA 权重。
- 用于论文指标的独立验证集和测试集。

ERA 数据和为下游实验准备的其他数据不属于本项目时空补全发布包，因此不列入本清单。

