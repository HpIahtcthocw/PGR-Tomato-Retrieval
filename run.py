import os
import sys
import time
import random
import argparse

from utils.hdfs_io import HADOOP_BIN, hexists, hmkdir, hcopy

def get_dist_launch(args):  # some examples

    if args.dist == 'f4':
        return "CUDA_VISIBLE_DEVICES=0,1,2,3 WORLD_SIZE=4 /home/pjc/.conda/envs/xlvm/bin/python -W ignore -m torch.distributed.launch --master_port 9999 --nproc_per_node=4 " \
               "--nnodes=1 "

    elif args.dist == 'f2':
        return "CUDA_VISIBLE_DEVICES=0,1 WORLD_SIZE=2 /home/pjc/.conda/envs/xlvm/bin/python -W ignore -m torch.distributed.launch --master_port 9999 --nproc_per_node=2 " \
               "--nnodes=1 "

    elif args.dist == 'f3':
        return "CUDA_VISIBLE_DEVICES=0,1,2 WORLD_SIZE=3 /home/pjc/.conda/envs/xlvm/bin/python -W ignore -m torch.distributed.launch --master_port 9999 --nproc_per_node=3 " \
               "--nnodes=1 "

    elif args.dist == 'f12':
        return "CUDA_VISIBLE_DEVICES=1,2 WORLD_SIZE=2 /home/pjc/.conda/envs/xlvm/bin/python -W ignore -m torch.distributed.launch --master_port 9999 --nproc_per_node=2 " \
               "--nnodes=1 "

    elif args.dist == 'f02':
        return "CUDA_VISIBLE_DEVICES=0,2 WORLD_SIZE=2 /home/pjc/.conda/envs/xlvm/bin/python -W ignore -m torch.distributed.launch --master_port 9999 --nproc_per_node=2 " \
               "--nnodes=1 "

    elif args.dist == 'f03':
        return "CUDA_VISIBLE_DEVICES=0,3 WORLD_SIZE=2 /home/pjc/.conda/envs/xlvm/bin/python -W ignore -m torch.distributed.launch --master_port 9999 --nproc_per_node=2 " \
               "--nnodes=1 "

    elif args.dist == 'l2':
        return "CUDA_VISIBLE_DEVICES=2,3 WORLD_SIZE=2 /home/pjc/.conda/envs/xlvm/bin/python -W ignore -m torch.distributed.launch --master_port 9998 --nproc_per_node=2 " \
               "--nnodes=1 "

    elif args.dist.startswith('gpu'):  # use one gpu, --dist "gpu0"
        num = int(args.dist[3:])
        assert 0 <= num <= 8
        # 适配华硕天选4的RTX 4060显卡，Windows环境
        return f"set CUDA_VISIBLE_DEVICES={num} && set WORLD_SIZE=1 && python -W ignore -m torch.distributed.launch --master_port 9999 --nproc_per_node=1 " \
               "--nnodes=1 "

    elif args.dist == 'single_gpu':
        # 单GPU训练，不使用分布式训练，适用于Windows环境
        return "python"

    else:
        raise ValueError


def get_from_hdfs(file_hdfs):
    """
    compatible to HDFS path or local path
    """
    if file_hdfs.startswith('hdfs'):
        file_local = os.path.split(file_hdfs)[-1]

        if os.path.exists(file_local):
            print(f"rm existing {file_local}")
            os.system(f"rm {file_local}")

        hcopy(file_hdfs, file_local)

    else:
        file_local = file_hdfs
        assert os.path.exists(file_local)

    return file_local


def run_retrieval(args):
    dist_launch = get_dist_launch(args)

    # 如果未提供 output_dir，则根据配置名自动生成默认目录
    if not args.output_dir or str(args.output_dir).strip() == '':
        base = os.path.splitext(os.path.basename(args.config))[0] if args.config else 'retrieval'
        args.output_dir = f"./checkpoints/PIR/{base}_eval" if args.evaluate else f"./checkpoints/PIR/{base}"

    if args.dist == 'single_gpu':
        # 单GPU训练模式（为防止路径解析问题，对路径加引号）
        os.system(f"{dist_launch} Retrieval.py --config \"{args.config}\" "
                  f"--output_dir \"{args.output_dir}\" --bs {args.bs} --checkpoint \"{args.checkpoint}\" {'--evaluate' if args.evaluate else ''} --single_gpu")
    else:
        # 分布式训练模式
        os.system(f"{dist_launch} "
                  f"--use_env Retrieval.py --config \"{args.config}\" "
                  f"--output_dir \"{args.output_dir}\" --bs {args.bs} --checkpoint \"{args.checkpoint}\" {'--evaluate' if args.evaluate else ''}")


def run(args):
    if args.task == 'itr_rsicd':
        assert os.path.exists("../X-VLM-pytorch/images/rsicd")
        args.config = 'configs/Retrieval_rsicd.yaml'
        run_retrieval(args)

    elif args.task == 'itr_rsitmd':
        assert os.path.exists("../X-VLM-pytorch/images/rsitmd")
        args.config = 'configs/Retrieval_rsitmd.yaml'
        run_retrieval(args)

    elif args.task == 'itr_coco':
        assert os.path.exists("../X-VLM-pytorch/images/coco")
        args.config = 'configs/Retrieval_coco.yaml'
        run_retrieval(args)

    elif args.task == 'itr_nwpu':
        assert os.path.exists("../X-VLM-pytorch/images/NWPU")
        args.config = 'configs/Retrieval_nwpu.yaml'
        run_retrieval(args)
        
    elif args.task == 'itr_plant':
        # 直接使用配置中的 image_root，不再强制检查 ./images/plant
        args.config = 'configs/Retrieval_all.yaml'
        run_retrieval(args)

    else:
        raise NotImplementedError(f"task == {args.task}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='itr_rsicd', type=str)
    parser.add_argument('--dist', default='f2', type=str)  # f2, f4, f8
    parser.add_argument('--config', default='', type=str)
    parser.add_argument('--output_dir', default='', type=str)
    parser.add_argument('--checkpoint', default='', type=str)
    parser.add_argument('--bs', default=32, type=int)
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    run(args)