import os
import time
import torch
import torch.nn as nn
import numpy as np
import torch.distributed as dist
import glob
import kornia
import cv2
import lpips

from torch.utils.data import DataLoader, DistributedSampler
from PIL import Image
from tqdm.auto import tqdm
from .data_process_deblur import augment_images
from .calculate_util import calculate_psnr, calculate_ssim, compute_psnr, compute_ssim
from utils.util import *
from utils.model_util import *
from utils.loss_function import *
from utils.picture_util import *

class EarlyStopping:
    def __init__(self, patience, delta=0, min_delta=0, mode='min', verbose=True):
        self.patience = patience  
        self.delta = delta  
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.best_score = None
        self.early_stop = False
        self.counter = 0 
        self.best_epoch = 0
        self.best_loss = None

    def __call__(self, epoch, current_score):
        if self.best_score is None:
            self.best_score = current_score
            self.best_epoch = epoch
            self.best_loss = current_score
        elif self.mode == 'min':
            if current_score < self.best_score - self.delta:
                self.best_score = current_score
                self.best_epoch = epoch
                self.best_loss = current_score
                self.counter = 0
            elif current_score >= self.best_score:
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
                    if self.verbose:
                        print(f"Early stopping triggered at epoch {epoch}.")
        elif self.mode == 'max':
            if current_score > self.best_score + self.delta:
                self.best_score = current_score
                self.best_epoch = epoch
                self.best_loss = current_score
                self.counter = 0
            elif current_score <= self.best_score:
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
                    if self.verbose:
                        print(f"Early stopping triggered at epoch {epoch}.")


class TrainerBase(nn.Module):
    def __init__(self,
                 epoches,
                 train_loader,
                 val_loader,
                 device,
                 logger=None,
                 writer=None,
                 **kwargs,

                 ) -> None:
        super(TrainerBase, self).__init__()

        self.epoches = epoches
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.logger = logger
        self.writer = writer
        self.start_epoch = 0

    def load_latest_checkpoint(self, model, optimizer, scheduler, checkpoint_filename):
        dir_path = os.path.dirname(checkpoint_filename)
        base_name = os.path.basename(checkpoint_filename).split('.')[0]

        checkpoint_files = sorted(
            glob.glob(os.path.join(dir_path, f"{base_name}_epoch*.pth")),
            key=lambda x: int(x.split('_epoch')[-1].split('.')[0]),
            reverse=True
        )

        if checkpoint_files:
            latest_checkpoint = checkpoint_files[0]
            #self.logger.info(f"Loading latest checkpoint from '{latest_checkpoint}'")
            if self.logger is not None:
                self.logger.info(f"Loading latest checkpoint from '{latest_checkpoint}'")
            else:
                print(f"Loading latest checkpoint from '{latest_checkpoint}'")
            model, optimizer, scheduler, self.start_epoch, _ = load_checkpoint(
                model, optimizer, scheduler, latest_checkpoint, self.device, self.logger
            )
        else:
            self.start_epoch = 0

        return model, optimizer, scheduler


class Trainer_denoise(TrainerBase):
    def __init__(self,
                 model,
                 epoches,
                 eta_min,
                 train_loader,
                 val_loader,
                 device,
                 checkpoint_filename='checkpoint.pth',
                 if_augmentation=True,
                 logger=None,
                 writer=None,
                 ) -> None:
        super(Trainer_denoise, self).__init__(epoches, train_loader, val_loader, device, logger, writer)

        self.model = model
        self.eta_min = eta_min
        self.checkpoint_filename = checkpoint_filename
        self.if_augmentation = if_augmentation
        self.start_epoch = 0
        self.early_stopping = EarlyStopping(patience=10, delta=0.01, mode='max')

    
    

    def _unwrap_model(self):
        if hasattr(self.model, 'module'):
            return self.model.module
        return self.model
    

    
    def _parse_eval_batch(self, batch, device):
        if isinstance(batch, (list, tuple)):
            if len(batch) == 2:
                blur_images, sharp_images = batch
                ratios = None
            elif len(batch) == 3:
                blur_images, sharp_images, ratios = batch
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")
        else:
            raise ValueError("Batch must be tuple/list.")

        blur_images = blur_images.to(device, non_blocking=True)
        sharp_images = sharp_images.to(device, non_blocking=True)
        if ratios is not None:
            if torch.is_tensor(ratios):
                ratios = ratios.to(device)
            else:
                ratios = torch.tensor(ratios, device=device)
        return blur_images, sharp_images, ratios

    def evaluate_model(self, model, test_loader):
        
        model.eval()
        self._unwrap_model().grid = True
        if self.logger:
            self.logger.info(f"[eval] grid = {self._unwrap_model().grid}")

        rank = dist.get_rank() if dist.is_initialized() else 0
        is_main_process = (rank == 0)

        local_psnr_sum = 0.0
        local_ssim_sum = 0.0
        local_psnr_count = 0
        local_ssim_count = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                blur_images, sharp_images, _ = self._parse_eval_batch(batch, self.device)
                outputs = model(blur_images)
                sharp_images = sharp_images.to(outputs.device)

                for i in range(outputs.size(0)):
                    output_tensor = outputs[i]
                    sharp_gt_tensor = sharp_images[i]

                    try:
                        psnr_value = calculate_psnr(
                            output_tensor, sharp_gt_tensor,
                            crop_border=0, input_order='CHW', test_y_channel=False
                        )
                        if np.isfinite(psnr_value):
                            local_psnr_sum += psnr_value
                            local_psnr_count += 1
                    except Exception as e:
                        print(f"Error calculating PSNR for batch {batch_idx}, img {i}: {e}. Skipping.")

                    try:
                        ssim_value = calculate_ssim(
                            output_tensor, sharp_gt_tensor,
                            crop_border=0, input_order='CHW', test_y_channel=False
                        )
                        if np.isfinite(ssim_value):
                            local_ssim_sum += ssim_value
                            local_ssim_count += 1
                    except Exception as e:
                        print(f"Error calculating SSIM for batch {batch_idx}, img {i}: {e}. Skipping.")

        local_stats = torch.tensor(
            [
                local_psnr_sum,
                local_ssim_sum,
                float(local_psnr_count),
                float(local_ssim_count),
            ],
            device=self.device,
            dtype=torch.float64,
        )

        if dist.is_initialized():
            dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)

        global_psnr_sum = local_stats[0].item()
        global_ssim_sum = local_stats[1].item()
        global_psnr_count = int(local_stats[2].item())
        global_ssim_count = int(local_stats[3].item())

        avg_psnr = global_psnr_sum / global_psnr_count if global_psnr_count > 0 else 0.0
        avg_ssim = global_ssim_sum / global_ssim_count if global_ssim_count > 0 else 0.0

        if is_main_process:
            if self.logger:
                self.logger.info(
                    f"--- Evaluation Results (Total Images: {global_psnr_count} PSNR, {global_ssim_count} SSIM) ---"
                )
                self.logger.info(f"Average PSNR: {avg_psnr:.8f}, Average SSIM: {avg_ssim:.8f}")
            else:
                print(f"--- Evaluation Results (Total Images: {global_psnr_count} PSNR, {global_ssim_count} SSIM) ---")
                print(f"Average PSNR: {avg_psnr:.8f}, Average SSIM: {avg_ssim:.8f}")

        return avg_psnr, avg_ssim


    def evaluate_model_final(self, model, test_loader, calculate_lpips=False):

        model.eval()
        #self._unwrap_model().grid = True
        self._unwrap_model().grid = True

        rank = dist.get_rank() if dist.is_initialized() else 0
        is_main_process = (rank == 0)

        # overall
        local_psnr_sum = 0.0
        local_ssim_sum = 0.0
        local_psnr_valid_count = 0
        local_ssim_valid_count = 0

        # ratio:[psnr_sum, ssim_sum, psnr_count, ssim_count]
        bucket_keys = [100, 250, 300]
        local_ratio_stats = {
            k: {'psnr_sum': 0.0, 'ssim_sum': 0.0, 'psnr_count': 0, 'ssim_count': 0}
            for k in bucket_keys
        }

        lpips_model = None
        if calculate_lpips:
            try:
                lpips_model = lpips.LPIPS(net='alex').to(self.device).eval()
            except Exception as e:
                if is_main_process:
                    print(f"Warning: Could not initialize LPIPS model. Error: {e}")
                calculate_lpips = False

        with torch.no_grad():
            iterator = tqdm(test_loader, desc='Evaluating', leave=False) if is_main_process else test_loader

            for batch_idx, batch in enumerate(iterator):
                blur_images, sharp_images, ratios = self._parse_eval_batch(batch, self.device)
                outputs = model(blur_images)
                sharp_images = sharp_images.to(outputs.device)

                for i in range(outputs.size(0)):
                    output_tensor = outputs[i]
                    sharp_gt_tensor = sharp_images[i]
                    ratio_value = None
                    if ratios is not None:
                        ratio_value = int(ratios[i].item())

                    try:
                        psnr_value = calculate_psnr(
                            output_tensor, sharp_gt_tensor,
                            crop_border=0, input_order='CHW', test_y_channel=False
                        )
                    except Exception as e:
                        print(f"Error calculating PSNR for batch {batch_idx}, img {i}: {e}. Skipping.")
                        psnr_value = float('nan')

                    try:
                        ssim_value = calculate_ssim(
                            output_tensor, sharp_gt_tensor,
                            crop_border=0, input_order='CHW', test_y_channel=False
                        )
                    except Exception as e:
                        print(f"Error calculating SSIM for batch {batch_idx}, img {i}: {e}. Skipping.")
                        ssim_value = float('nan')

                    if np.isfinite(psnr_value):
                        local_psnr_sum += psnr_value
                        local_psnr_valid_count += 1
                    if np.isfinite(ssim_value):
                        local_ssim_sum += ssim_value
                        local_ssim_valid_count += 1

                    if ratio_value in local_ratio_stats:
                        if np.isfinite(psnr_value):
                            local_ratio_stats[ratio_value]['psnr_sum'] += psnr_value
                            local_ratio_stats[ratio_value]['psnr_count'] += 1
                        if np.isfinite(ssim_value):
                            local_ratio_stats[ratio_value]['ssim_sum'] += ssim_value
                            local_ratio_stats[ratio_value]['ssim_count'] += 1

        # overall 
        local_overall = torch.tensor(
            [
                local_psnr_sum,
                local_ssim_sum,
                float(local_psnr_valid_count),
                float(local_ssim_valid_count),
            ],
            device=self.device,
            dtype=torch.float64,
        )
        if dist.is_initialized():
            dist.all_reduce(local_overall, op=dist.ReduceOp.SUM)

        global_psnr_sum = local_overall[0].item()
        global_ssim_sum = local_overall[1].item()
        global_psnr_count = int(local_overall[2].item())
        global_ssim_count = int(local_overall[3].item())

        avg_psnr = global_psnr_sum / global_psnr_count if global_psnr_count > 0 else 0.0
        avg_ssim = global_ssim_sum / global_ssim_count if global_ssim_count > 0 else 0.0

        # Compute PSNR and SSIM separately for each exposure ratio
        self.last_ratio_metrics = {}
        for ratio_key in bucket_keys:
            local_bucket = torch.tensor(
                [
                    local_ratio_stats[ratio_key]['psnr_sum'],
                    local_ratio_stats[ratio_key]['ssim_sum'],
                    float(local_ratio_stats[ratio_key]['psnr_count']),
                    float(local_ratio_stats[ratio_key]['ssim_count']),
                ],
                device=self.device,
                dtype=torch.float64,
            )
            if dist.is_initialized():
                dist.all_reduce(local_bucket, op=dist.ReduceOp.SUM)

            psnr_sum = local_bucket[0].item()
            ssim_sum = local_bucket[1].item()
            psnr_count = int(local_bucket[2].item())
            ssim_count = int(local_bucket[3].item())

            ratio_psnr = psnr_sum / psnr_count if psnr_count > 0 else 0.0
            ratio_ssim = ssim_sum / ssim_count if ssim_count > 0 else 0.0

            self.last_ratio_metrics[ratio_key] = {
                'psnr': ratio_psnr,
                'ssim': ratio_ssim,
                'count': max(psnr_count, ssim_count),
            }

        if is_main_process:
            if self.logger:
                self.logger.info("--- Evaluation Results (Overall) ---")
                self.logger.info(f"Overall Average PSNR: {avg_psnr:.8f}, Overall Average SSIM: {avg_ssim:.8f}")
                self.logger.info("--- Evaluation Results (By Ratio) ---")
                for ratio_key in bucket_keys:
                    item = self.last_ratio_metrics[ratio_key]
                    self.logger.info(
                        f"x{ratio_key}: PSNR {item['psnr']:.8f}, SSIM {item['ssim']:.8f}, Count {item['count']}"
                    )
            else:
                print("--- Evaluation Results (Overall) ---")
                print(f"Overall Average PSNR: {avg_psnr:.8f}, Overall Average SSIM: {avg_ssim:.8f}")
                print("--- Evaluation Results (By Ratio) ---")
                for ratio_key in bucket_keys:
                    item = self.last_ratio_metrics[ratio_key]
                    print(f"x{ratio_key}: PSNR {item['psnr']:.8f}, SSIM {item['ssim']:.8f}, Count {item['count']}")

        return avg_psnr, avg_ssim



    def lr_lambda(self, scheduler_type):
        if scheduler_type == 'linear':
            return lambda epoch: 1.0 - max(0, epoch - 500) / 500.0
        else:  
            return lambda epoch: 1.0

    @timeit
    def train_model(self, args):
        if args.loss_function == 'mse':
            self.criterion = MSELoss()
        elif args.loss_function == 'mae':
            self.criterion = L1Loss()
        elif args.loss_function == 'gmse':
            self.criterion = GradientMSELoss()
        elif args.loss_function == 'sml':
            self.criterion = SSIMMSELoss()
        elif args.loss_function == 'fr':
            self.criterion = FRLoss()
        elif args.loss_function == 'freq':
            self.criterion = FreqLoss()
        elif args.loss_function == 'psnr':
            self.criterion = PSNRLoss()
        elif args.loss_function == 'l1_fft':
            self.criterion = L1FFTLoss()

        if args.optimizer == 'adam':
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        elif args.optimizer == 'adamw':
                weight_decay = getattr(args, 'weight_decay', 1e-3)
                betas = getattr(args, 'betas', (0.9, 0.9))
                self.optimizer = torch.optim.AdamW(
                    self.model.parameters(),
                    lr=args.lr,
                    weight_decay=weight_decay,
                    betas=betas
                )
        elif args.optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=args.lr, momentum=0.9)

        if args.scheduler_type == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epoches, eta_min=self.eta_min
            )
        else:
            lr_lambda = self.lr_lambda(args.scheduler_type)
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

        self.model, self.optimizer, self.scheduler = self.load_latest_checkpoint(self.model,
                                                                                 self.optimizer,
                                                                                 self.scheduler,
                                                                                 self.checkpoint_filename)
        self.model.to(self.device)
        self.start_epoch += 1

        if not len(self.train_loader):
            raise ValueError("No training batches. Check dataset size and batch_per_gpu.")

        # set up progress bar
        progress_bar = tqdm(total=len(self.train_loader) * self.epoches, desc='Training',
                            initial=(self.start_epoch-1) * len(self.train_loader))

        for epoch in range(self.start_epoch, self.epoches + 1):
            if hasattr(args, '_train_sampler_wrapper') and args._train_sampler_wrapper is not None:
                args._train_sampler_wrapper.set_epoch(epoch)
            self.model.train()
            #self._unwrap_model().grid = False
            """
            if hasattr(self._unwrap_model(), 'grid'):
                self._unwrap_model().grid = False
            """
            self._unwrap_model().grid = False 

            

            if self.logger:
                self.logger.info(f"Epoch {epoch}/{self.epoches} started.")

            epoch_loss = 0.0
            
            for batch_idx, (blur_images, sharp_images) in enumerate(self.train_loader):
                blur_images = blur_images.to(self.device, non_blocking=True)
                sharp_images = sharp_images.to(self.device, non_blocking=True)
                if batch_idx == 0 and self.logger:
                    self.logger.info(f"[train] blur_images.shape = {blur_images.shape}")
                    self.logger.info(f"[train] grid = {self._unwrap_model().grid}")

                # [B, N, C, H, W] -> [B*N, C, H, W]
                if blur_images.dim() == 5:
                    b, n, c, h, w = blur_images.shape
                    blur_images = blur_images.view(b * n, c, h, w)
                    sharp_images = sharp_images.view(b * n, c, h, w)

                if self.if_augmentation:
                    blur_images, sharp_images, _, _ = augment_images(blur_images, sharp_images)

                self.optimizer.zero_grad()
                outputs = self.model(blur_images)
                sharp_images = sharp_images.to(outputs.device)

                loss = self.criterion(outputs, sharp_images)

                loss.backward()
                self.optimizer.step()

                progress_bar.update(1)
                if batch_idx % 50 == 0:
                    progress_bar.set_postfix({'Epoch': epoch, 'Loss': loss.item()})

                if self.logger and batch_idx % 50 == 0:
                    self.logger.info(f"Epoch {epoch}, Batch {batch_idx + 1}, Loss: {loss.item():.8f}")

                # tensorboard
                if self.writer and batch_idx % 50 == 0:
                    self.writer.add_scalar('Train/Loss', loss.item(), epoch * len(self.train_loader) + batch_idx)

                epoch_loss += loss.item()

            if self.logger:
                avg_epoch_loss = epoch_loss / len(self.train_loader)
                self.logger.info(f"Epoch {epoch} completed. Average Loss: {avg_epoch_loss:.8f}")

            # tensorboard
            if self.writer:
                avg_epoch_loss = epoch_loss / len(self.train_loader)
                self.writer.add_scalar('train/avg_epoch_loss', avg_epoch_loss, epoch)

            self.scheduler.step()

            if not dist.is_initialized() or dist.get_rank() == 0:
                save_checkpoint(self.model, self.optimizer, self.scheduler, epoch, loss.item(), self.checkpoint_filename)

            if self.logger and epoch % 10 == 0:
                for param_group in self.optimizer.param_groups:
                    self.logger.info(f"Learning rate at epoch {epoch + 1}: {param_group['lr']:.8f}")

            # tensorboard
            if self.writer and epoch % 10 == 0:
                for param_group in self.optimizer.param_groups:
                    self.writer.add_scalar('train/lr', param_group['lr'], epoch)

            if epoch < self.epoches and epoch >= (self.epoches-500) and epoch % getattr(args, "val_interval", 100) == 0:
                self.optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                avg_psnr, avg_ssim = self.evaluate_model(self.model, self.val_loader)
                if self.logger:
                    self.logger.info(f"Epoch {epoch} psnr: {avg_psnr:.8f}, ssim {avg_ssim:.8f} on val data.")

                self.early_stopping(epoch, avg_psnr)

                if self.early_stopping.early_stop:
                    if self.logger:
                        self.logger.info(f"Early stopping triggered at epoch {epoch}.")
                    if not dist.is_initialized() or dist.get_rank() == 0:
                        save_checkpoint(self.model, self.optimizer, self.scheduler, epoch, loss.item(), self.checkpoint_filename)
                    break

        progress_bar.close()



def image_align(deblurred, gt):
  # this function is based on kohler evaluation code
  z = deblurred
  c = np.ones_like(z)
  x = gt

  zs = (np.sum(x * z) / np.sum(z * z)) * z # simple intensity matching

  warp_mode = cv2.MOTION_HOMOGRAPHY
  warp_matrix = np.eye(3, 3, dtype=np.float32)

  # Specify the number of iterations.
  number_of_iterations = 100

  termination_eps = 0

  criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
              number_of_iterations, termination_eps)

  # Run the ECC algorithm. The results are stored in warp_matrix.
  (cc, warp_matrix) = cv2.findTransformECC(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.cvtColor(zs, cv2.COLOR_RGB2GRAY), warp_matrix, warp_mode, criteria, inputMask=None, gaussFiltSize=5)

  target_shape = x.shape
  shift = warp_matrix

  zr = cv2.warpPerspective(
    zs,
    warp_matrix,
    (target_shape[1], target_shape[0]),
    flags=cv2.INTER_CUBIC+ cv2.WARP_INVERSE_MAP,
    borderMode=cv2.BORDER_REFLECT)

  cr = cv2.warpPerspective(
    np.ones_like(zs, dtype='float32'),
    warp_matrix,
    (target_shape[1], target_shape[0]),
    flags=cv2.INTER_NEAREST+ cv2.WARP_INVERSE_MAP,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=0)

  zr = zr * cr
  xr = x * cr

  return zr, xr, cr, shift