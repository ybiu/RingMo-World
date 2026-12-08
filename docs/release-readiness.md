# 发布状态

本仓库当前只能作为实验性研究代码发布，不能宣称复现了原两阶段训练方案或论文结果。代码层面的 smoke 验证已在一张 NVIDIA RTX 4090 上完成，覆盖以下路径：

- stage 1 编码器前向和反向
- stage 2 编码器前向和反向
- stage 1 的 temporal attention 旁路
- stage 2 的 spatial attention 和 MLP 冻结
- stage 2 的 temporal attention 和超图参数梯度
- stage-1 checkpoint 到 stage-2 的严格权重初始化

本地可运行回归测试：

```bash
PYTHONPATH=external/ijepa python -m unittest discover \
  -s external/ijepa/tests -p 'test_two_stage_training.py' -v
```

验证使用小型随机视频张量，结果用于确认代码路径和梯度开关，不能代表完整数据集上的收敛或论文指标复现。

## 训练发布前需要填写

1. 将 `configs/pretrain/*.yaml` 中的 `/path/to/videos_list.csv` 替换为本地数据清单。
2. 将 `vitb16_st_hypergraph_stage2.yaml` 中的 `meta.init_checkpoint` 替换为 stage-1 checkpoint。
3. 在目标环境执行一次短训练，确认数据解码、checkpoint 保存和恢复流程。
4. 若发布论文结果，补充数据划分、训练时长、硬件、checkpoint 和评估日志。

当前工作树仍包含一组较大的 I-JEPA 训练代码迁移。提交发布版本前，应逐项审查 `git diff --name-status`，确认删除的旧入口、配置和测试已经由新入口替代，并将所有 `??` 文件纳入同一次提交。

## 与仓库原两阶段配置的差异

旧 stage-1 配置使用单帧图像、448 crop，旧 stage-2 配置使用 8 帧视频、448 crop。当前新配置的两个阶段都使用 16 帧视频、224 crop。新 stage-1 与 stage-2 之间的权重加载已按相同新架构测试通过，但旧 stage-1 checkpoint 不保证能严格加载到新 stage-2 模型。若需复现旧训练设定，应先适配单帧到视频模型的权重迁移并恢复相应数据和分辨率配置，再做训练验证。

## 许可证

仓库使用 CC BY-NC 4.0。该许可证允许带署名的非商业分享和修改，并不授予商业使用权。`external/ijepa/` 沿用 I-JEPA 的 CC BY-NC 4.0 条款。CogVideoX-Fun / VideoX-Fun 是外部依赖，模型权重遵循其单独的模型许可证。

如果需要商业使用或 OSI 意义上的开源许可证，需要先获得相关上游权利人的许可，再重新评估整个仓库的许可证，不能只替换根目录的许可证文件。

## 发布边界

仓库不应包含训练数据、模型权重、运行日志、用户提供的影像或本机绝对路径。`.gitignore` 已覆盖常见权重、媒体和输出目录，提交前仍应检查 `git status` 和 `git ls-files`。
