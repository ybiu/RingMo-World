# V-JEPA

基于 [V-JEPA](https://github.com/facebookresearch/jepa) 的训练代码。

## 训练使用说明

### 环境准备

在训练环境中安装 Python 3.9 或以上版本，以及与 CUDA 环境匹配的 PyTorch 2 和 torchvision。进入项目根目录，安装依赖：

```bash
python -m pip install -r requirements.txt
```

训练启动脚本默认使用当前环境的 `python`。需要指定解释器时使用 `PYTHON=/path/to/python bash pretrain.sh`。

### 数据与输出路径

编辑 `configs/pretrain/vitb16_st_hypergraph.yaml`：

```yaml
data:
  datasets:
    - /data/videos_list.csv
logging:
  folder: exp/vitb16-st-hypergraph-progressive
```

以上字段应在原配置中修改，保留其余配置项。示例中的数据路径需要替换为训练机器上的实际路径。

CSV 文件不带表头，每行使用空格分隔视频绝对路径和整数标签：

```text
/data/videos/video_001.mp4 0
/data/videos/video_002.mp4 0
```

预训练不使用标签；也支持保存视频路径的一维 `.npy` 数组。视频由 Decord 读取。

### 启动训练

在项目根目录执行：

```bash
# 单卡
bash pretrain.sh --devices cuda:0

# 多卡
bash pretrain.sh --devices cuda:0 cuda:1

# 指定配置文件
bash pretrain.sh --fname configs/pretrain/vitb16_st_hypergraph.yaml --devices cuda:0
```

也可以使用模块入口：

```bash
python -m app.main --fname configs/pretrain/vitb16_st_hypergraph.yaml --devices cuda:0
```

`--devices` 使用当前环境中可见 GPU 的编号。同一机器同时运行多个任务时，通过 `--port` 指定不同端口，例如 `--port 37124`。

日志和检查点保存到 `logging.folder`。默认最新检查点为 `jepa-latest.pth.tar`，各进程训练日志为 `jepa_r0.csv`、`jepa_r1.csv` 等。

### 断点恢复

使用原训练配置，修改 `meta` 中的以下字段后，重新执行启动命令：

```yaml
meta:
  load_checkpoint: true
  read_checkpoint: null
```

`read_checkpoint: null` 从当前输出目录读取最新检查点；也可以填写检查点的绝对路径。新训练使用 `load_checkpoint: false`，并指定独立的输出目录。

### 两阶段 WR-Model 训练

stage 1 在 `configs/pretrain/vitb16_st_hypergraph.yaml` 中启用，训练空间注意力和 MLP，并旁路 temporal attention。stage 2 使用 `configs/pretrain/vitb16_st_hypergraph_stage2.yaml`，将 `meta.init_checkpoint` 改为 stage-1 的 `jepa-latest.pth.tar`，冻结空间注意力和 MLP，训练 temporal attention 与超图模块。stage 2 的 `init_checkpoint` 只加载模型权重，不恢复优化器和 epoch。首次启动 stage 2 后，若要从 stage-2 检查点断点恢复，将 `init_checkpoint` 设为 `null`，并设置 `load_checkpoint: true`。

完整数据集训练和论文指标尚未在本发布版本中复现。发布结果时请同时提供数据清单、训练配置、硬件和评估日志。

## License
See the [LICENSE](./LICENSE) file for details about the license under which this code is made available.

