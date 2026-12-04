import torch
import torch.nn as nn
from .calculate_util import calculate_psnr, calculate_ssim
from tqdm import tqdm 
from .data_process_deblur import augment_images
from .trainer_deblur import *
from .trainer_denoise import *
from utils.model_util import *
import numpy as np
import cv2
import rawpy


def train_and_evaluate_deblur(model,
                       train_loader,
                       test_loader,
                       val_loader,
                       device,
                       num_epoches=1000,
                       eta_min=1e-6,
                       checkpoint_filename='checkpoint.pth',
                       model_name='Model',
                       if_augmentation=True,
                       seed=42,
                       args=None,
                       logger=None,
                       local_rank=0,
                       writer=None,):
    if logger:
        logger.info(f"Training and evaluating {model_name} with seed {seed}...")

    trainer = Trainer_deblur(model=model,
                      epoches=num_epoches,
                      eta_min=eta_min,
                      train_loader=train_loader,
                      val_loader=val_loader,
                      device=device,
                      checkpoint_filename=checkpoint_filename,
                      if_augmentation=if_augmentation,
                      logger=logger,
                      writer=writer
                      )
    # train model
    trainer.train_model(args)

    psnr, ssim = trainer.evaluate_model_final(model, test_loader)

    if local_rank == 0:
        # save
        results_filepath = os.path.join(args.experiment_dir, f'{model_name}_results.txt')
        with open(results_filepath, 'a') as f:
            f.write(f"{model_name} (seed {seed}) - Average PSNR: {psnr:.8f}, Average SSIM: {ssim:.8f}\n")
            f.write(f"-----------------------------\n")

        if logger:
            logger.info(f"Results saved to {results_filepath}.")



def evaluate_raw_deblur(model,
                       train_loader,
                       test_loader,
                       val_loader,
                       device,
                       num_epoches=1000,
                       eta_min=1e-6,
                       checkpoint_filename='checkpoint.pth',
                       model_name='Model',
                       if_augmentation=True,
                       seed=42,
                       args=None,
                       logger=None,
                       local_rank=0,
                       writer=None,):
    if logger:
        logger.info(f"Training and evaluating {model_name} with seed {seed}...")



    trainer = Trainer_deblur(model=model,
                      epoches=num_epoches,
                      eta_min=eta_min,
                      train_loader=train_loader,
                      val_loader=val_loader,
                      device=device,
                      checkpoint_filename=checkpoint_filename,
                      if_augmentation=if_augmentation,
                      logger=logger,
                      writer=writer
                      )

    psnr, ssim = trainer.evaluate_model_final(model, test_loader)

    print(f'psnr: {psnr:.8f}, ssim: {ssim:.8f}')




def train_and_evaluate_denoise(model,
                       train_loader,
                       test_loader,
                       val_loader,
                       device,
                       num_epoches=1000,
                       eta_min=1e-6,
                       checkpoint_filename='checkpoint.pth',
                       model_name='Model',
                       if_augmentation=True,
                       seed=42,
                       args=None,
                       logger=None,
                       local_rank=0,
                       writer=None,):
    if logger:
        logger.info(f"Training and evaluating {model_name} with seed {seed}...")

    trainer = Trainer_denoise(model=model,
                      epoches=num_epoches,
                      eta_min=eta_min,
                      train_loader=train_loader,
                      val_loader=val_loader,
                      device=device,
                      checkpoint_filename=checkpoint_filename,
                      if_augmentation=if_augmentation,
                      logger=logger,
                      writer=writer)

    trainer.train_model(args)
    psnr, ssim = trainer.evaluate_model_final(model, test_loader)

    if local_rank == 0:
        results_filepath = os.path.join(args.experiment_dir, f'{model_name}_results.txt')
        with open(results_filepath, 'a') as f:
            f.write(f"{model_name} (seed {seed}) - Overall Average PSNR: {psnr:.8f}, Overall Average SSIM: {ssim:.8f}\n")
            if hasattr(trainer, 'last_ratio_metrics'):
                for ratio_key in [100, 250, 300]:
                    if ratio_key in trainer.last_ratio_metrics:
                        item = trainer.last_ratio_metrics[ratio_key]
                        f.write(
                            f"x{ratio_key}: PSNR {item['psnr']:.8f}, SSIM {item['ssim']:.8f}, Count {item['count']}\n"
                        )
            f.write("-----------------------------\n")

        if logger:
            logger.info(f"Results saved to {results_filepath}.")



def evaluate_raw_denoise(model,
                       train_loader,
                       test_loader,
                       val_loader,
                       device,
                       num_epoches=1000,
                       eta_min=1e-6,
                       checkpoint_filename='checkpoint.pth',
                       model_name='Model',
                       if_augmentation=True,
                       seed=42,
                       args=None,
                       logger=None,
                       local_rank=0,
                       writer=None,):
    if logger:
        logger.info(f"Training and evaluating {model_name} with seed {seed}...")



    trainer = Trainer_denoise(model=model,
                      epoches=num_epoches,
                      eta_min=eta_min,
                      train_loader=train_loader,
                      val_loader=val_loader,
                      device=device,
                      checkpoint_filename=checkpoint_filename,
                      if_augmentation=if_augmentation,
                      logger=logger,
                      writer=writer
                      )

    psnr, ssim = trainer.evaluate_model_final(model, test_loader)

    print(f'psnr: {psnr:.8f}, ssim: {ssim:.8f}')

