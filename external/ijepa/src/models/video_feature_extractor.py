# import os
# import torch
# import numpy as np
# import cv2
# from torchvision.transforms import Compose, Resize, ToTensor
# # from vision_transformer import vit_large
# from PIL import Image
# import sys
# sys.path.insert(0, '../../')
# from app.vjepa.utils import load_checkpoint, init_video_model
#
# # 定义预处理函数
# def preprocess_frame(frame, img_size=224):
#     """将单帧图像预处理为模型输入格式"""
#     transform = Compose([
#         Resize((img_size, img_size)),
#         ToTensor()
#     ])
#     return transform(frame).unsqueeze(0)  # 增加 batch 维度
#
#
# # 加载视频并提取帧
# def load_video(video_path, img_size=224):
#     """从视频文件中逐帧提取图像"""
#     from torchvision.io import read_video
#     video_frames, _, _ = read_video(video_path)  # 返回视频帧，格式为 (T, H, W, C)
#     frames = []
#     for frame in video_frames:
#         pil_frame = Image.fromarray(frame.numpy())  # 将帧转换为 PIL 图像
#         processed_frame = preprocess_frame(pil_frame, img_size)
#         frames.append(processed_frame)
#     return torch.cat(frames, dim=0)  # 返回 (N, C, H, W)
#
#
# # 创建 ViT 模型
# def create_vit_large(img_size=224, num_frames=1):
#     """创建 ViT Gigantic 模型"""
#     model = init_video_model(device='cpu', img_size=img_size, num_frames=num_frames, patch_size=16, )
#     return model
#
#
# # 加载模型权重
# def load_model_weights(model, checkpoint_path):
#     """加载指定路径的模型权重"""
#     checkpoint = torch.load(checkpoint_path, map_location='cpu')
#     model.load_state_dict(checkpoint['model'], strict=False)
#     return model
#
#
# # 提取视频特征并保存
# def extract_features(video_path, model, output_dir, device='cuda'):
#     """从视频中提取每帧特征并保存为 .npy 文件"""
#     video_name = os.path.splitext(os.path.basename(video_path))[0]
#     output_path = os.path.join(output_dir, f"{video_name}.npy")
#
#     # 加载视频帧
#     frames = load_video(video_path, img_size=model.input_size).to(device)
#
#     # 调整模型为 eval 模式
#     model.eval()
#     model.to(device)
#
#     # 提取特征
#     with torch.no_grad():
#         batch_size = 16  # 可以根据显存调整 batch_size
#         num_frames = frames.size(0)
#         features = []
#
#         # 分批处理帧数据，避免显存不足
#         for i in range(0, num_frames, batch_size):
#             batch_frames = frames[i:i + batch_size]  # 获取当前 batch 的帧
#             batch_features = model(batch_frames)  # 提取特征
#             features.append(batch_features.cpu())  # 移动到 CPU 并保存
#
#         # 拼接所有帧的特征
#         features = torch.cat(features, dim=0).numpy()
#
#     # 保存特征为 .npy 文件
#     np.save(output_path, features)
#     print(f"Features saved to {output_path}")
#
#
# # 主函数
# def main():
#     """主函数入口"""
#     # 配置路径
#     video_path = "/path/to/video.mp4"  # 替换为实际视频路径
#     checkpoint_path = "/path/to/checkpoint.pth.tar"  # 替换为实际模型权重路径
#     output_dir = "/path/to/features"  # 替换为实际输出目录
#
#     os.makedirs(output_dir, exist_ok=True)
#
#     # 检查 GPU 可用性
#     device = 'cuda' if torch.cuda.is_available() else 'cpu'
#     print(f"Using device: {device}")
#
#     # 创建模型并加载权重
#     model = create_vit_large()
#     model = load_model_weights(model, checkpoint_path)
#
#     # 提取并保存特征
#     extract_features(video_path, model, output_dir, device)
#
#
# if __name__ == "__main__":
#     main()

# import os
# import torch
# import numpy as np
# from PIL import Image
# from torchvision.transforms import Compose, Resize, ToTensor
# import sys
# sys.path.insert(0, '../../')
# from app.vjepa.utils import load_checkpoint, init_video_model
# #from your_file_name import init_video_model, load_checkpoint  # 替换为实际文件名
#
#
# # 定义预处理函数
# def preprocess_frame(frame, img_size=224):
#     """
#     将单帧图像预处理为模型输入格式（支持 PIL 图像）
#     Args:
#         frame (PIL.Image): 输入的单帧图像
#         img_size (int): 输入图像大小
#     Returns:
#         Tensor: 处理后的张量 (1, C, H, W)
#     """
#     transform = Compose([
#         Resize((img_size, img_size)),  # 缩放图像
#         ToTensor()  # 转为张量并归一化到 [0, 1]
#     ])
#     return transform(frame).unsqueeze(0)  # 增加 batch 维度
#
#
# # 加载视频帧
# def load_video_frames(video_path, img_size=224):
#     """
#     从视频文件中逐帧加载图像并预处理为模型输入
#     Args:
#         video_path (str): 视频文件路径
#         img_size (int): 输入图像的大小
#     Returns:
#         Tensor: 所有帧组成的张量 (N, C, H, W)
#     """
#     from torchvision.io import read_video
#     video_frames, _, _ = read_video(video_path)  # 返回视频帧，格式为 (T, H, W, C)
#     frames = []
#     for frame in video_frames:
#         pil_frame = Image.fromarray(frame.numpy())  # 将帧转换为 PIL 图像
#         processed_frame = preprocess_frame(pil_frame, img_size)
#         frames.append(processed_frame)
#     return torch.cat(frames, dim=0)  # 返回 (N, C, H, W)
#
#
# # 提取视频特征并保存
# def extract_features(video_path, encoder, predictor, output_dir, device='cuda'):
#     """
#     从视频中提取每帧特征并保存为 .npy 文件
#     Args:
#         video_path (str): 视频文件路径
#         encoder (torch.nn.Module): 已加载权重的 ViT 编码器模型
#         predictor (torch.nn.Module): 已加载权重的预测器模型
#         output_dir (str): 输出目录
#         device (str): 计算设备 ('cuda' 或 'cpu')
#     """
#     video_name = os.path.splitext(os.path.basename(video_path))[0]
#     output_path = os.path.join(output_dir, f"{video_name}.npy")
#
#     # 加载视频帧
#     frames = load_video_frames(video_path, img_size=224).to(device)
#
#     # 调整模型为 eval 模式
#     encoder.eval()
#     predictor.eval()
#     encoder.to(device)
#     predictor.to(device)
#
#     # 提取特征
#     with torch.no_grad():
#         batch_size = 16  # 根据显存调整 batch_size
#         num_frames = frames.size(0)
#         features = []
#
#         for i in range(0, num_frames, batch_size):
#             batch_frames = frames[i:i + batch_size]  # 获取当前 batch 的帧
#             encoded_features = encoder(batch_frames)  # 编码器特征
#             predicted_features = predictor(encoded_features)  # 预测器特征
#             features.append(predicted_features.cpu())  # 移动到 CPU 并保存
#
#         # 拼接所有帧的特征
#         features = torch.cat(features, dim=0).numpy()
#
#     # 保存特征为 .npy 文件
#     np.save(output_path, features)
#     print(f"Features saved to {output_path}")
#
#
# # 主函数
# def main():
#     """主函数入口"""
#     # 配置路径
#     video_path = "/path/to/video.mp4"  # 替换为实际视频路径
#     checkpoint_path = "/path/to/checkpoint.pth.tar"  # 替换为实际模型权重路径
#     output_dir = "/path/to/features"  # 替换为实际输出目录
#
#     os.makedirs(output_dir, exist_ok=True)
#
#     # 检查 GPU 可用性
#     device = 'cuda' if torch.cuda.is_available() else 'cpu'
#     print(f"Using device: {device}")
#
#     # 初始化模型
#     encoder, predictor = init_video_model(
#         device=device,
#         patch_size=16,
#         num_frames=16,
#         tubelet_size=2,
#         model_name='vit_large',
#         crop_size=224
#     )
#
#     # 加载模型权重
#     encoder, predictor, _, _, _, _ = load_checkpoint(checkpoint_path, encoder, predictor, None, None, None)
#
#     # 提取并保存特征
#     extract_features(video_path, encoder, predictor, output_dir, device)
#
#
# if __name__ == "__main__":
#     main()

import os
import argparse
import torch
import numpy as np
from torchvision.transforms import Compose, Resize, ToTensor
from torchvision.io import read_video, write_video
from PIL import Image
import sys
import cv2
sys.path.insert(0, '../../')
from app.vjepa.utils import load_weights, init_video_model
from tqdm import tqdm


# 定义预处理函数
def preprocess_frame(frame, img_size=224):
    """
    将单帧图像预处理为模型输入格式（支持 PIL 图像）
    Args:
        frame (PIL.Image): 输入的单帧图像
        img_size (int): 输入图像大小
    Returns:
        Tensor: 处理后的张量 (1, C, H, W)
    """
    transform = Compose([
        Resize((img_size, img_size)),  # 缩放图像
        ToTensor()  # 转为张量并归一化到 [0, 1]
    ])
    return transform(frame).unsqueeze(0)  # 增加 batch 维度


# 按16帧分组加载视频帧
def load_video_frames_in_batches(video_path, img_size=224, batch_size=16):
    """
    将视频逐帧加载并分批次处理，每批次包含16帧。
    Args:
        video_path (str): 视频路径
        img_size (int): 图像缩放大小
        batch_size (int): 每批次帧数
    Returns:
        list: 每批次帧组成的列表，每个元素为 (16, C, H, W)
        Tensor: 裁剪后的有效视频帧（整除16部分）
    """
    video_frames, _, info = read_video(video_path)  # 返回帧、音频、元数据
    total_frames = video_frames.shape[0]
    valid_frames = (total_frames // batch_size) * batch_size  # 保留能整除16的帧

    # 提取有效帧部分
    video_frames = video_frames[:valid_frames]
    batches = []
    for i in range(0, valid_frames, batch_size):
        batch = video_frames[i:i + batch_size]  # 获取一批次的帧
        processed_batch = [preprocess_frame(Image.fromarray(frame.numpy()), img_size) for frame in batch]
        batches.append(torch.cat(processed_batch, dim=0))  # 拼接为 (16, C, H, W)
    return batches, video_frames


# 保存裁剪后的视频
# 使用 OpenCV 保存裁剪后的视频
def save_trimmed_video(video_frames, output_path, fps=30):
    """
    使用 OpenCV 保存裁剪后的视频
    Args:
        video_frames (Tensor): 视频帧 (T, H, W, C)，数据类型为 torch.Tensor
        output_path (str): 输出视频路径
        fps (int): 帧率
    """
    # 确保 video_frames 是 torch.Tensor 并转换为 NumPy
    if isinstance(video_frames, torch.Tensor):
        video_frames = video_frames.cpu().numpy()  # 转换为 (T, H, W, C)

    # 检查数据类型并转换为 uint8
    if video_frames.dtype != 'uint8':
        video_frames = (video_frames * 255).astype('uint8')  # 将 [0, 1] 转为 [0, 255]

    # 获取帧尺寸 (H, W, C)
    h, w, c = video_frames[0].shape
    # assert c == 3, "视频帧的通道数必须为 3 (RGB/BGR)"

    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 指定编码格式
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    # 写入每一帧
    for frame in video_frames:
        bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # 转为 BGR 格式
        writer.write(bgr_frame)

    # 释放写入器
    writer.release()
    # print(f"Video saved to {output_path}")
    # print(f"Trimmed video saved to {output_path}")


# 提取特征并保存
def extract_features(video_path, encoder, predictor, output_dir, trimmed_video_path, device='cuda'):
    """
    从视频中每16帧提取特征并保存，同时保存裁剪后的视频
    Args:
        video_path (str): 输入视频路径
        encoder (torch.nn.Module): 编码器模型
        predictor (torch.nn.Module): 预测器模型
        output_dir (str): 输出特征目录
        trimmed_video_path (str): 裁剪后视频保存路径
        device (str): 设备 ('cuda' 或 'cpu')
    """
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    feature_output_path = os.path.join(output_dir, f"{video_name}.npy")

    # 按批次加载帧
    batches, valid_video_frames = load_video_frames_in_batches(video_path, img_size=224, batch_size=16)

    # 保存裁剪后的视频
    # save_trimmed_video(valid_video_frames, os.path.join(trimmed_video_path, f"{video_name}.mp4"))

    # 模型设置
    encoder.eval().to(device)
    predictor.eval().to(device)

    # 提取特征
    features = []
    with torch.no_grad():
        for batch in batches:
            # 假设 batch 原本是 (T, C, H, W)
            batch = batch.unsqueeze(0)  # 增加 batch 维度，变为 (1, T, C, H, W)
            batch = batch.permute(0, 2, 1, 3, 4)  # 调整维度为 (B, C, T, H, W)
            batch = batch.to(device)   #reshape(1, 3, 16, 224, 224)  # 转到 GPU
            encoded_features = encoder(batch)  # 编码特征
            # predicted_features = predictor(encoded_features)  # 预测特征
            features.append(encoded_features.cpu().reshape(8, 196, 768))  # 转回 CPU

    # 拼接所有特征并保存
    features = torch.cat(features, dim=0).numpy()
    # t, n, d = features.shape
    # # 生成零填充
    # target_channels = 1920
    # padding = torch.zeros(t, n, target_channels - 1024)  # 创建零填充
    # features_padded = torch.cat([features, padding], dim=-1).numpy()  # 拼接特征
    np.save(feature_output_path, features)
    # print(f"Features saved to {feature_output_path}")


# 主函数
def main():
    """Extract encoder features from every video in a directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--trimmed-video-dir', default=None)
    args = parser.parse_args()
    checkpoint_path = args.checkpoint
    output_dir = args.output_dir
    trimmed_video_path = args.trimmed_video_dir or output_dir

    os.makedirs(output_dir, exist_ok=True)

    # 检查 GPU 可用性
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 初始化模型
    encoder, predictor = init_video_model(
        device=device,
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        model_name='vit_base',
        crop_size=224,
        pred_depth=12
    )


    # 加载模型权重
    load_weights(checkpoint_path, encoder, predictor, None)

    # 提取特征并保存
    base_path = args.input_dir
    names = os.listdir(base_path)
    for name in tqdm(names):
        video_path = os.path.join(base_path, name)
        try:
            extract_features(video_path, encoder, predictor, output_dir, trimmed_video_path, device)
        except Exception as e:
            # 捕获错误并打印详细信息
            print(f"Error processing video: {video_path}")
            print(f"Error details: {e}")
            continue  # 跳过错误视频，继续处理下一个


if __name__ == "__main__":
    main()
