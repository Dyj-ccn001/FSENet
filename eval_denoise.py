import os
import sys
import yaml
import pprint
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from types import SimpleNamespace

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.data_process_denoise import SIDRawEvalDataset
from utils.log_util import setup_logger
from utils.util import set_seed
import multiprocessing as mp
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

def dict_to_ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_ns(v) for k, v in d.items()})
    if isinstance(d, list):
        return [dict_to_ns(v) for v in d]
    return d


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    train_args = dict_to_ns(cfg['training_args'])
    model_params = cfg['model_params']
    if 'checkpoint_path' in cfg:
        train_args.checkpoint_path = cfg['checkpoint_path']
    return train_args, model_params


def main():
    if len(sys.argv) < 2:
        print('Usage: python test.py /path/to/config.yaml [--checkpoint /path/to/model.pth]')
        print('   or: torchrun --nproc_per_node=N test.py /path/to/config.yaml [--checkpoint ...]')
        sys.exit(1)

    config_path = sys.argv[1]
    checkpoint_override = None
    if len(sys.argv) >= 4 and sys.argv[2] == '--checkpoint':
        checkpoint_override = sys.argv[3]

    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
        is_distributed = True
        device = torch.device('cuda', local_rank)
        rank = dist.get_rank()
    else:
        local_rank = 0
        is_distributed = False
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        rank = 0

    train_args, model_params = load_config(config_path)

    if checkpoint_override is not None:
        train_args.checkpoint_path = checkpoint_override

    if not hasattr(train_args, 'checkpoint_path') or train_args.checkpoint_path is None:
        if rank == 0:
            print("Error: No checkpoint path provided. Please specify in YAML with 'checkpoint_path' field or via --checkpoint argument.")
        sys.exit(1)

    set_seed(train_args.seed)

    if rank == 0:
        #os.makedirs(train_args.experiment_dir, exist_ok=True)
        os.makedirs(train_args.experiment_dir, exist_ok=True)
        test_log_dir = os.path.join(train_args.experiment_dir, 'test_eval_logs')
        os.makedirs(test_log_dir, exist_ok=True)
        logger = setup_logger(test_log_dir)
        logger.info(f"Loaded config from: {config_path}")
        logger.info(f"Test dir: {train_args.test_dir}")
        logger.info(f"Checkpoint: {train_args.checkpoint_path}")
        logger.info(f"Device: {device}")
        logger.info("--- Training Arguments ---")
        logger.info(pprint.pformat(vars(train_args), indent=2))
        logger.info("--- Model Parameters ---")
        logger.info(pprint.pformat(model_params, indent=2))
    else:
        logger = None

    test_dataset = SIDRawEvalDataset(
        root_dir=train_args.test_dir,
        split_prefix='1',                    
        paired_txt=getattr(train_args, 'test_txt', None),
        return_ratio=True,
    )

    if is_distributed:
        test_sampler = DistributedSampler(
            test_dataset,
            num_replicas=dist.get_world_size(),
            rank=rank,
            shuffle=False,
            drop_last=False
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,                 
            sampler=test_sampler,
            num_workers=train_args.num_workers,
            pin_memory=True,
        )
    else:
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=train_args.num_workers,
            pin_memory=True,
        )

    if rank == 0:
        logger.info(f"Test dataset size: {len(test_dataset)}")

    model_module_name = f'models.{train_args.model.lower()}'
    try:
        model_module = __import__(model_module_name, fromlist=[train_args.model])
        model_class = getattr(model_module, train_args.model)
    except Exception as e:
        if rank == 0:
            logger.error(f"Failed to import model '{train_args.model}': {e}")
        raise

    model = model_class(**model_params).to(device)

    checkpoint_path = train_args.checkpoint_path


    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'params' in checkpoint:
            state_dict = checkpoint['params']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict)

    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    

    from utils.trainer_denoise import Trainer_denoise

    trainer = Trainer_denoise(
        model=model,
        epoches=train_args.epoches,
        eta_min=train_args.eta_min,
        train_loader=[],
        val_loader=[],
        device=device,
        checkpoint_filename=checkpoint_path,
        if_augmentation=train_args.if_augmentation,
        logger=logger,
        writer=None,
    )

    #psnr_rgb, ssim_rgb = trainer.evaluate_model_final_rgb(model, test_loader)
    psnr_raw, ssim_raw = trainer.evaluate_model_final(model, test_loader)

    if rank == 0:
        #logger.info(f"Final RGB PSNR: {psnr_rgb:.8f}, Final RGB SSIM: {ssim_rgb:.8f}")
        logger.info(f"Final RAW PSNR: {psnr_raw:.8f}, Final RAW SSIM: {ssim_raw:.8f}")

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()