"""Install RingMoWorld extensions into a local CogVideoX-Fun checkout.

This script adds one file to the CogVideoX-Fun repository:

  cogvideox/utils/lora_experts.py   — MultiExpertLoRA: three-expert LoRA
                                       container that routes each forward pass
                                       to one of SOSB / DOSB / DODB experts.

Run once after cloning CogVideoX-Fun:

  COGVIDEOX_FUN_ROOT=/path/to/CogVideoX-Fun python tools/patch_videox_fun.py

The script is idempotent: running it again on an already-patched tree is safe.
"""

import os
import sys

# ---------------------------------------------------------------------------
# MultiExpertLoRA source — written verbatim to cogvideox/utils/lora_experts.py
# ---------------------------------------------------------------------------

LORA_EXPERTS_SRC = '''"""Three-expert LoRA container for RingMo-World regime routing.

Three LoRAModule instances are stacked on top of each frozen Linear layer.
Only one expert is active per forward pass; the others have their multiplier
set to 0.0 and contribute nothing.

The key constraint on construction order: LoRAModule.apply_to rewrites the
*current* forward of the target module.  Experts must therefore be built and
applied one at a time so that each new expert captures the previous expert's
modified forward rather than the original one.  build/apply order: base
network → expert0 → expert1 → expert2.

Checkpoint format: each expert's state dict is stored with a prefix
"expertN." (N = 0, 1, 2), so a single .safetensors file holds all experts.
"""

import torch


class MultiExpertLoRA(torch.nn.Module):
    """Container for N regime-specific LoRA experts sharing a frozen backbone.

    Parameters
    ----------
    networks : list
        LoRA network objects (from cogvideox.utils.lora_utils.create_network),
        already applied to the transformer in order.
    """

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
        # Networks are applied during construction (one at a time).
        return self

    def set_active(self, index: int) -> int:
        """Activate expert `index`; set all others to multiplier 0.

        Returns the resolved index (clamped to valid range).
        """
        index = int(index)
        if not 0 <= index < len(self.networks):
            index = 0
        self.active = index
        for i, net in enumerate(self.networks):
            net.set_multiplier(1.0 if i == index else 0.0)
        return index

    # ------------------------------------------------------------------
    # Pass-through helpers expected by the CogVideoX-Fun training loop
    # ------------------------------------------------------------------

    def enable_gradient_checkpointing(self, *args, **kwargs):
        for net in self.networks:
            net.enable_gradient_checkpointing(*args, **kwargs)

    def prepare_optimizer_params(self, text_encoder_lr, unet_lr, default_lr):
        params = []
        for net in self.networks:
            params += net.prepare_optimizer_params(text_encoder_lr, unet_lr, default_lr)
        return params

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------

    def load_weights(self, file: str) -> None:
        """Load a multi-expert checkpoint produced by save_weights."""
        from safetensors.torch import load_file
        sd = load_file(file)
        for i, net in enumerate(self.networks):
            prefix = "expert%d." % i
            sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
            if sub:
                net.load_state_dict(sub, strict=False)

    def save_weights(self, file: str, dtype, metadata: dict) -> None:
        """Save all experts to a single .safetensors file."""
        from safetensors.torch import save_file
        out = {}
        for i, net in enumerate(self.networks):
            for k, v in net.state_dict().items():
                out["expert%d.%s" % (i, k)] = v.to(dtype) if dtype is not None else v
        save_file(out, file, metadata)
'''


def main():
    root = os.environ.get("COGVIDEOX_FUN_ROOT", "").strip()
    if not root:
        # Try to infer from sys.argv
        if len(sys.argv) > 1:
            root = sys.argv[1]
    if not root:
        print("Usage: COGVIDEOX_FUN_ROOT=/path/to/CogVideoX-Fun python tools/patch_videox_fun.py")
        print("  or:  python tools/patch_videox_fun.py /path/to/CogVideoX-Fun")
        sys.exit(1)

    root = os.path.abspath(root)
    if not os.path.isdir(root):
        sys.exit("Error: directory not found: %s" % root)

    utils_dir = os.path.join(root, "cogvideox", "utils")
    if not os.path.isdir(utils_dir):
        sys.exit(
            "Error: %s does not look like a CogVideoX-Fun checkout "
            "(cogvideox/utils/ not found)." % root
        )

    target = os.path.join(utils_dir, "lora_experts.py")

    # 权威来源：external/cogvideox_fun_training/overlay/cogvideox/utils/lora_experts.py
    # （取自 176 节点的实际运行版本）。本脚本以前内嵌了一份**逻辑等价但不同步**的副本，
    # 现在优先写权威文件，避免两份代码漂移 —— run_prediction.py 的 attach_lora 依赖
    # 其中的 inspect_lora_checkpoint() 与 load_weights() 的返回值，用旧副本会 ImportError。
    authoritative = os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        "external", "cogvideox_fun_training", "overlay", "cogvideox", "utils",
        "lora_experts.py")
    if os.path.isfile(authoritative):
        src_bytes = open(authoritative, "rb").read()
        src = src_bytes.decode("utf-8")
        src_name = authoritative
    else:
        print("WARNING: 找不到权威 overlay 文件 %s" % authoritative)
        print("         退回本脚本内嵌的旧副本 —— 它没有 inspect_lora_checkpoint()，")
        print("         run_prediction.py 的 LoRA 零加载校验会 ImportError。")
        print("         请先补齐 external/cogvideox_fun_training/overlay/ 再重跑。")
        src = LORA_EXPERTS_SRC
        src_bytes = src.encode("utf-8")
        src_name = "（内嵌旧副本）"

    if os.path.exists(target):
        # 按字节比较：文本模式会把 CRLF/LF 归一化，从而把「只差行尾」误判为一致。
        existing_bytes = open(target, "rb").read()
        if existing_bytes == src_bytes:
            print("Already up to date: %s" % target)
            return
        existing = existing_bytes.decode("utf-8", errors="replace")
        if "class MultiExpertLoRA" in existing:
            import shutil
            backup = target + ".bak"
            shutil.copy(target, backup)
            print("Backed up existing file to: %s" % backup)

    # 读权威文件时按**字节**读（newline="" 不做行尾转换），写目标也按字节写。
    # 文本模式写会让 Windows 把 LF 转成 CRLF，导致 patch 后 md5 与 overlay 对不上
    #    （实测：内容一致但 md5 39f04260… vs 691701ca…），下游校验会误报漂移。
    with open(target, "wb") as f:
        f.write(src_bytes)
    print("Written: %s  (来源: %s)" % (target, src_name))
    print("Patch complete. You can now run scripts/inference/run_prediction.py.")


if __name__ == "__main__":
    main()
