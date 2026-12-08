import torch
import logging
import sys
from src.utils.tensors import trunc_normal_
import src.models.vision_transformer as video_vit
from src.models.utils.multimask import MultiMaskWrapper
from collections import OrderedDict

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

def init_video_model(
    device,
    patch_size=16,
    num_frames=16,
    tubelet_size=2,
    model_name='vit_base',
    crop_size=224,
    uniform_power=False,
    use_sdpa=False,
):
    encoder = video_vit.__dict__[model_name](
        img_size=crop_size,
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        uniform_power=uniform_power,
        use_sdpa=use_sdpa,
    )
    encoder = MultiMaskWrapper(encoder)

    def init_weights(m):
        if isinstance(m, torch.nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)

    for m in encoder.modules():
        init_weights(m)

    encoder.to(device)
    logger.info(encoder)

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f'Encoder number of parameters: {count_parameters(encoder)}')

    return encoder


def load_checkpoint(
    r_path,
    encoder
):
    try:
        checkpoint = torch.load(r_path, map_location=torch.device('cpu'))
    except Exception as e:
        logger.info(f'Encountered exception when loading checkpoint {e}')

    epoch = 0
    try:
        epoch = checkpoint['epoch']

        # -- loading encoder
        pretrained_dict = checkpoint['encoder']
        new_state_dict = OrderedDict()
        for k, v in pretrained_dict.items():
            name = k[7:] if k.startswith('module.') else k
            name = "backbone." + name
            new_state_dict[name] = v
        msg = encoder.load_state_dict(new_state_dict)
        logger.info(f'loaded pretrained encoder from epoch {epoch} with msg: {msg}')

        #logger.info(f'loaded optimizers from epoch {epoch}')
        logger.info(f'read-path: {r_path}')
        del checkpoint

    except Exception as e:
        logger.info(f'Encountered exception when loading checkpoint {e}')
        epoch = 0

    return encoder

if __name__ == '__main__':
    # 检查 GPU 可用性
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Replace with a checkpoint path from your environment.

    checkpoint_path = "/path/to/checkpoint.pth.tar"  # 模型权重路径

    # 初始化模型
    backbone =  init_video_model(
        device=device,
        patch_size=14,
        num_frames=1,
        tubelet_size=1,
        model_name='vit_large',
        crop_size=448
    )

    # 加载模型权重
    backbone = load_checkpoint(checkpoint_path, backbone)

    input = torch.randn(2, 3, 8, 448, 448).to(device)      # B, C, T, H, W
    # 如需更改分辨率 可自行更改pos embed

    input = input.permute(0, 2, 1, 3, 4)
    B, T, C, H, W = input.size()
    input = input.reshape(-1, C, H, W)
    output = backbone(input).reshape(B, T, C, H, W)

    print(output.shape)
