# import argparse
# import logging
# import os
# import sys
# import yaml
# import torch
# import torch.distributed as dist
# import torch.multiprocessing as mp
#
# from src.train import main as app_main  # 引入主训练函数
#
#
#
# logging.basicConfig(stream=sys.stdout, level=logging.INFO)
# logger = logging.getLogger()
# # os.environ['CUDA_VISIBLE_DEVICES'] = '2,3'
# # 定义参数解析器
# parser = argparse.ArgumentParser()
# parser.add_argument('--nodes', type=int, default=1, help='Number of nodes')  # 训练的节点数
# parser.add_argument('--gpus', type=int, default=2, help='GPUs per node')  # 每个节点的GPU数量
# parser.add_argument('--node_rank', type=int, default=0, help='Rank of the current node')  # 当前节点的rank
# parser.add_argument('--master_addr', type=str, default='127.0.0.1', help='Master node address')  # 主节点IP
# parser.add_argument('--master_port', type=str, default='12345', help='Master node port')  # 主节点端口
# parser.add_argument('--fname', type=str, default='/path/to/ringmoworld/external/ijepa/configs/rs_vitl16'
#                                                  '-448_ep300.yaml', help='Config file')  # 配置文件路径
#
#
# def distributed_training(rank, args):
#     """分布式训练函数"""
#     # 设置分布式训练的环境变量
#     os.environ['MASTER_ADDR'] = args.master_addr
#     os.environ['MASTER_PORT'] = args.master_port
#     os.environ['WORLD_SIZE'] = str(args.nodes * args.gpus)
#     # os.environ['RANK'] = str(rank)
#     # os.environ['LOCAL_RANK'] = str(rank % args.gpus)  # 设置 LOCAL_RANK
#     global_rank = args.node_rank * args.gpus + rank
#     os.environ['RANK'] = str(global_rank)
#     os.environ['LOCAL_RANK'] = str(rank)
#
#     torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
#
#     # 初始化分布式进程组
#     # from datetime import timedelta
#     # timeout = timedelta(minutes=60)
#     dist.init_process_group(backend='nccl', rank=rank, world_size=int(os.environ['WORLD_SIZE']))
#
#     logger.info(f"Process {rank} initialized. LOCAL_RANK={os.environ['LOCAL_RANK']}")
#
#     # 加载配置文件
#     with open(args.fname, 'r') as f:
#         config = yaml.load(f, Loader=yaml.FullLoader)
#
#     # 调用主训练函数
#     app_main(args=config)
#
#     # 销毁分布式进程组
#     dist.destroy_process_group()
#
#
# if __name__ == '__main__':
#     # 解析命令行参数
#     args = parser.parse_args()
#
#     # 计算总的世界大小（进程总数）
#     world_size = args.nodes * args.gpus
#
#     # 使用 mp.spawn 启动多个进程，每个 GPU 对应一个进程
#     mp.spawn(distributed_training, nprocs=args.gpus, args=(args,))

import argparse
import logging
import os
import yaml
import torch
import torch.distributed as dist
from src.train import main as app_main  # 引入主训练函数

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 定义参数解析器
parser = argparse.ArgumentParser()
parser.add_argument('--gpus', type=int, default=2, help='GPUs per node')  # 每个节点的GPU数量
parser.add_argument('--fname', type=str, required=True, help='Config file path')  # 配置文件路径

def setup_distributed():
    """初始化分布式训练"""
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl', init_method='env://')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    logger.info(f"Distributed initialized: rank={dist.get_rank()}, local_rank={local_rank}, world_size={dist.get_world_size()}")


def distributed_training(args):
    """分布式训练主函数"""
    # 初始化分布式环境
    setup_distributed()

    # 加载配置文件
    with open(args.fname, 'r') as f:
        config = yaml.safe_load(f)

    # 打印配置信息（仅主进程）
    if dist.get_rank() == 0:
        logger.info(f"Config file loaded:\n{config}")

    # 调用主训练函数
    app_main(args=config)

    # 销毁分布式进程组
    dist.destroy_process_group()


if __name__ == '__main__':
    # 解析命令行参数
    args = parser.parse_args()

    # 启动分布式训练
    distributed_training(args)

