
import multiprocessing as mp
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass


import os
import sys
import yaml
import random
import logging
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.data_process_denoise import SIDRawTrainDataset, SIDRawEvalDataset
from models.fsenet import FSENet
from utils.train_and_evaluate import *





def dict_to_ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_ns(v) for k, v in d.items()})
    if isinstance(d, list):
        return [dict_to_ns(v) for v in d]
    return d


def setup_logger(log_file: str, rank: int):
    logger = logging.getLogger(f'sid_frenet_raw_rank{rank}')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    fmt = logging.Formatter(
        '[Rank %(rank)s] %(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(funcName)s - %(message)s'
    )

    class RankFilter(logging.Filter):
        def __init__(self, rank):
            super().__init__()
            self.rank = rank
        def filter(self, record):
            record.rank = self.rank
            return True

    rank_filter = RankFilter(rank)

    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    fh.addFilter(rank_filter)

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    sh.addFilter(rank_filter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EpochSamplerWrapper:
    def __init__(self, loader):
        self.loader = loader
    def set_epoch(self, epoch):
        if hasattr(self.loader.sampler, 'set_epoch'):
            self.loader.sampler.set_epoch(epoch)


def build_model(train_cfg, model_cfg, device):
    if train_cfg.model != 'FSENet':
        raise ValueError(f"This script currently supports model='FSENet', got {train_cfg.model}")
    model = FSENet(**model_cfg).to(device)
    return model


def main(cfg_path: str):
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
    rank = dist.get_rank() if dist.is_initialized() else 0
    device = torch.device('cuda', local_rank) if torch.cuda.is_available() else torch.device('cpu')

    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    train_cfg = dict_to_ns(cfg['training_args'])
    model_cfg = cfg['model_params']

    os.makedirs(train_cfg.experiment_dir, exist_ok=True)

    logger = setup_logger(os.path.join(train_cfg.experiment_dir, 'train.log'), rank) if rank == 0 else None
    writer = SummaryWriter(log_dir=os.path.join(train_cfg.experiment_dir, 'tb')) if rank == 0 else None

    set_seed(train_cfg.seed + rank)

    if logger:
        logger.info(f'Using device: {device}')
        logger.info(f'World size: {world_size}')
        logger.info(f'Loaded config from: {cfg_path}')

    crop_size = train_cfg.crop_size[0]
    """
    train_dataset = SIDRawTrainDataset(
        root_dir=train_cfg.train_dir,
        crop_size=crop_size,
        if_augmentation=train_cfg.if_augmentation,
        cache_in_memory=getattr(train_cfg, 'cache_in_memory', False),
        split_prefix='0',
    )
    """
    train_dataset = SIDRawTrainDataset(
        root_dir=train_cfg.train_dir,
        crop_size=crop_size,
        if_augmentation=train_cfg.if_augmentation,
        cache_in_memory=getattr(train_cfg, 'cache_in_memory', False),
        split_prefix='0',
        paired_txt=getattr(train_cfg, 'train_txt', None),
        num_patches=getattr(train_cfg, 'num_patches', 1),
        patch_mode=getattr(train_cfg, 'patch_mode', 'random'),
    )

    val_dataset = SIDRawEvalDataset(
        root_dir=train_cfg.val_dir,
        split_prefix='2',
        paired_txt=getattr(train_cfg, 'val_txt', None),
        return_ratio=True,
    )

    test_dataset = SIDRawEvalDataset(
        root_dir=train_cfg.test_dir,
        split_prefix='1',
        paired_txt=getattr(train_cfg, 'test_txt', None),
        return_ratio=True,
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
   
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False
    )
    test_sampler = DistributedSampler(
        test_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.batch_per_gpu,
        sampler=train_sampler,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(train_cfg.num_workers > 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=getattr(train_cfg, 'val_batch_size', 2),
        sampler=val_sampler,
        num_workers=train_cfg.num_workers // 2,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=getattr(train_cfg, 'test_batch_size', 1),
        sampler=test_sampler,
        num_workers=train_cfg.num_workers // 2,
        pin_memory=True,
    )

    """
    if logger:
        logger.info(f'Train split (0*) samples: {len(train_dataset)}')
        logger.info(f'Val split (2*) pairs: {len(val_dataset)}')
        logger.info(f'Test split (1*) pairs: {len(test_dataset)}')
        logger.info(f'Per-GPU batch size: {train_cfg.batch_per_gpu}')
        logger.info(f'Effective world-size batch: {train_cfg.batch_per_gpu * world_size}')
    """
    if logger:
        logger.info(f"train_txt = {getattr(train_cfg, 'train_txt', None)}")
        logger.info(f"val_txt = {getattr(train_cfg, 'val_txt', None)}")
        logger.info(f"test_txt = {getattr(train_cfg, 'test_txt', None)}")
        logger.info(f"len(train_loader) = {len(train_loader)}")
        logger.info(f'Train split (0*) samples: {len(train_dataset)}')
        logger.info(f'Val split (2*) pairs: {len(val_dataset)}')
        logger.info(f'Test split (1*) pairs: {len(test_dataset)}')
        logger.info(f'Per-GPU batch size: {train_cfg.batch_per_gpu}')
        logger.info(f'Effective world-size batch: {train_cfg.batch_per_gpu * world_size}')

    model = build_model(train_cfg, model_cfg, device)
    if dist.is_initialized():
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank,
            find_unused_parameters=False,
        )

    train_cfg._train_sampler_wrapper = EpochSamplerWrapper(train_loader)
    checkpoint_filename = os.path.join(train_cfg.experiment_dir, 'frenet_space_sid_raw.pth')

    train_and_evaluate_denoise(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        val_loader=val_loader,
        device=device,
        num_epoches=train_cfg.epoches,
        eta_min=train_cfg.eta_min,
        checkpoint_filename=checkpoint_filename,
        model_name=train_cfg.model,
        if_augmentation=train_cfg.if_augmentation,
        seed=train_cfg.seed,
        args=train_cfg,
        logger=logger,
        local_rank=rank,
        writer=writer,
    )

    if writer is not None:
        writer.close()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print('Usage: torchrun --nproc_per_node=<NUM_GPUS> train_denoise.py /path/to/config.yaml')
        raise SystemExit(1)
    main(sys.argv[1])