"""按 regime 分派的多专家 LoRA 容器。

三个 LoRAModule 叠加在原 Linear 上（见 lora_utils.LoRAModule.apply_to），
每次前向只让一个专家的 multiplier 为 1，其余为 0。
"""

import collections
import re

import torch


def inspect_lora_checkpoint(file):
    """只读 safetensors 文件头，反推 rank / alpha / 专家前缀分布。

    只读 header 与少量张量，不把整个权重载入内存（176 上的 ckpt 有 454 MB）。
    供推理侧在 ``create_network`` **之前**调用 —— rank/alpha 必须与 ckpt 一致，
    否则 ``load_state_dict(..., strict=False)`` 会静默丢弃全部权重。

    返回
    ----
    dict，键：
      total_keys    总键数
      prefixes      Counter(顶层前缀 -> 键数)，顶层前缀 = 第一个 "." 之前的部分
      expert_ids    出现过的 ``expertN.`` 编号（升序）；无则为空 list
      has_expert    是否带 ``expertN.`` 前缀
      rank          由 ``*.lora_down.weight`` 的 shape[0] 反推；找不到则为 None
      alpha         由 ``*.alpha`` 张量的值反推；找不到则为 None
    """
    from safetensors import safe_open

    with safe_open(file, framework="pt") as f:
        keys = [k for k in f.keys() if k != "__metadata__"]
        prefixes = collections.Counter(k.split(".", 1)[0] for k in keys)
        expert_ids = sorted({
            int(m.group(1)) for k in keys
            for m in [re.match(r"expert(\d+)\.", k)] if m
        })

        rank = None
        for k in keys:
            if k.endswith("lora_down.weight"):
                try:
                    rank = int(f.get_slice(k).get_shape()[0])
                except Exception:
                    rank = int(f.get_tensor(k).shape[0])
                break

        alpha = None
        for k in keys:
            if k.endswith(".alpha"):
                t = f.get_tensor(k)
                alpha = float(t.reshape(-1)[0].item()) if t.numel() else None
                break

    return {
        "total_keys": len(keys),
        "prefixes": prefixes,
        "expert_ids": expert_ids,
        "has_expert": bool(expert_ids),
        "rank": rank,
        "alpha": alpha,
    }


class MultiExpertLoRA(torch.nn.Module):
    is_multi_expert = True

    def __init__(self, networks):
        super().__init__()
        self.networks = torch.nn.ModuleList(networks)
        self.active = 0
        self.set_active(0)

    @property
    def num_experts(self):
        return len(self.networks)

    def apply_to(self, *args, **kwargs):
        # 网络在构造时已逐个 apply（必须逐个，否则 forward 链断裂）
        return self

    def set_active(self, index):
        index = int(index)
        if not 0 <= index < len(self.networks):
            index = 0
        self.active = index
        for i, net in enumerate(self.networks):
            net.set_multiplier(1.0 if i == index else 0.0)
        return index

    def enable_gradient_checkpointing(self, *args, **kwargs):
        for net in self.networks:
            net.enable_gradient_checkpointing(*args, **kwargs)

    def prepare_optimizer_params(self, text_encoder_lr, unet_lr, default_lr):
        all_params = []
        for net in self.networks:
            all_params += net.prepare_optimizer_params(text_encoder_lr, unet_lr, default_lr)
        return all_params

    def load_weights(self, file):
        """按 ``expertN.`` 前缀把权重分发给各专家。

        返回
        ----
        int：真正加载进各专家的键总数。
        **0 表示什么都没加载**（ckpt 不带 ``expertN.`` 前缀，或前缀编号与专家数不匹配）。
        由于 ``lora_up`` 是零初始化（lora_utils L68），加载 0 个键时输出**严格等于基座模型**
        且不会报错 —— 调用方必须自己校验返回值。
        """
        from safetensors.torch import load_file
        sd = load_file(file)
        loaded = 0
        for i, net in enumerate(self.networks):
            pre = "expert%d." % i
            sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
            if sub:
                net.load_state_dict(sub, False)
                loaded += len(sub)
        return loaded

    def save_weights(self, file, dtype, metadata):
        from safetensors.torch import save_file
        out = {}
        for i, net in enumerate(self.networks):
            for k, v in net.state_dict().items():
                out["expert%d.%s" % (i, k)] = v.to(dtype) if dtype is not None else v
        save_file(out, file, metadata)
