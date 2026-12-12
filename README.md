# FSENet: Dual-Branch Frequency–Spatial Interaction for RAW Image Restoration

## Overview

FSENet restores packed RAW images using a frequency-domain backbone and a lightweight spatial branch. The spatial branch recovers Bayer neighborhood information from the packed input. Bidirectional attention and bounded feature modulation connect the two branches. We evaluates FSENet on Deblur-RAW and SID Sony.

## Network Architecture

### Overall Architecture

FSENet adopts an asymmetric dual-branch U-Net consisting of a frequency backbone and a lightweight spatial auxiliary branch.

![Overall Architecture of FSENet](figs/FSENet.png)

### Frequency and Spatial Enhancement Blocks

The FrE-Block and SpE-Block perform frequency-domain and spatial-domain feature enhancement, respectively.

![FrE-Block and SpE-Block](figs/FrE-SpE_Block.png)

### Controlled Cross-Branch Interaction

BCA enables bidirectional interaction at the input level, while BCAFiLM performs bounded feature modulation at the encoder stages.

![BCA and BCAFiLM](figs/BCA_BCAFILM.png)

## 1. Environment

Run the following commands from the repository root on Linux with Bash, Conda, and CUDA-capable NVIDIA GPUs.

```bash
conda create -n fsenet python=3.11 pip -y
conda activate fsenet

python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu126

python -m pip install \
  -r <(grep -Ev '^(mamba_ssm|opencv-python)==' requirements.txt) \
  opencv-python-headless==4.10.0.84 tensorboard==2.20.0

python -m pip check
```

## 2. Datasets and Configuration

### Deblur-RAW

[Deblur-RAW dataset](https://github.com/bob831009/raw_image_deblurring)

Within each scene, the RAW data loader pairs images in `blur_raw/` and `sharp_raw/` by their `.dng` filenames.

In `options/FSENet.yml` or `options/FSENet_plus.yml`, set `training_args.train_dir` and `training_args.test_dir` to your local `train/` and `test/` directories, respectively. Set `training_args.val_dir` to an existing paired-image directory. The supplied training configurations point this field to the test directory.

### SID Sony

Download the Sony subset of *Learning to See in the Dark* and refer to the original Sony split lists. 
[SID Sony](https://github.com/cchen156/learning-to-see-in-the-dark) 
[Sony split lists](https://drive.google.com/drive/folders/1DIuBcbq0wjbzmmSp0XSp7vrnW-jiKLFD)

Keep the original `.ARW` filenames. The `Sony/` root directory contains `short/` for short-exposure inputs and `long/` for long-exposure references.

FSENet uses the processed lists provided in this repository for its training, validation, and test splits. In `options/FSENet_denoise.yml`, set `training_args.train_dir`, `val_dir`, and `test_dir` to your local `Sony/` root directory. Set the list fields under `training_args` as shown below.

| Split | YAML field | Processed list |
| --- | --- | --- |
| Training | `train_txt` | [Sony_train_list_processed.txt](data/Sony_train_list_processed.txt) |
| Validation | `val_txt` | [Sony_val_list_processed.txt](data/Sony_val_list_processed.txt) |
| Test | `test_txt` | [Sony_new_test_list_processed.txt](data/Sony_new_test_list_processed.txt) |

Each row lists the short-exposure filename, the long-exposure filename, and the exposure ratio. One example is `00001_00_0.04s.ARW 00001_00_10s.ARW 250`.

## 3. Training and Standalone Evaluation

### Training and Inference Settings in the Paper

| Task | Training GPUs | Batch size per GPU | Epochs | Packed RAW training crop | Optimizer and learning-rate schedule | Inference window / overlap in pixels |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Deblurring | 2 | 16 | 1000 | 64 × 64 | Adam, with the initial learning rate of 0.001 held for the first 60 epochs, followed by cosine decay | 64 × 64 / 32 |
| Denoising | 4 | 2 | 1000 | 512 × 512 | AdamW, with cosine decay from 0.0002 to 0.00002 | 512 × 512 / 64 |

Both tasks use four-channel packed RAW inputs and outputs. The training objective combines a pixel-domain L1 loss with a frequency-domain loss weighted by 0.01. Select this objective with `loss_function: freq`.

### Deblurring

Train with two GPUs. Both `train_deblur.py` and `eval_deblur.py` use `-config` to specify the configuration file.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run \
  --nproc_per_node=2 --master_port=29504 \
  train_deblur.py -config options/FSENet.yml
```

To train FSENet+, use `options/FSENet_plus.yml` and set a separate experiment directory.

For standalone evaluation, set `training_args.test_dir` and `training_args.checkpoint_path` in `options/deblur_eval.yml` to your test directory and the saved `.pth` file. Under the default model name and seed, training saves files named `FSENet_checkpoint_seed42_epoch<N>.pth` in the configured experiment directory. Use the `model_params` from the corresponding training configuration, then run the evaluator on one GPU.

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run \
  --nproc_per_node=1 --master_port=29504 \
  eval_deblur.py -config options/deblur_eval.yml
```

### Denoising

Train with four GPUs. Use an evaluation batch size of 1 for tiled inference.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run \
  --nproc_per_node=4 --master_port=29504 \
  train_denoise.py options/FSENet_denoise.yml
```

Before evaluation, set `training_args.test_dir`, `test_txt`, and `checkpoint_path` in `options/denoise_eval.yml` to your Sony root directory, processed test list, and saved `.pth` file. Training saves files named `frenet_space_sid_raw_epoch<N>.pth` in the configured experiment directory.

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run \
  --nproc_per_node=1 --master_port=29504 \
  eval_denoise.py options/denoise_eval.yml
```

## 4. Results Reported in the Paper

The following tables show the quantitative comparisons from the final manuscript.

### Deblur-RAW

PSNR and SSIM are computed in the RAW domain. MACs are reported per 128 × 128 Bayer RAW patch, which has dimensions of 4 × 64 × 64 after packing.

| Method | PSNR (dB) | SSIM | Parameters (M) | MACs (G) |
| --- | ---: | ---: | ---: | ---: |
| NAFNet64 | 40.35 | 0.982 | 67.79 | 3.96 |
| DeepRFT | 42.40 | 0.988 | 9.55 | 5.05 |
| Restormer | 42.86 | 0.989 | 26.10 | 8.82 |
| FFTFormer | 43.96 | 0.991 | 14.88 | 8.22 |
| LoFormer-S | 42.97 | 0.990 | 16.36 | 3.27 |
| LoFormer-L | 44.04 | 0.992 | 48.98 | 8.98 |
| FrENet | 44.73 | 0.993 | 19.76 | 2.22 |
| FrENet+ | 45.63 | 0.994 | 48.38 | 7.30 |
| **FSENet** | **45.19** | **0.994** | **20.90** | **2.45** |
| **FSENet+** | **46.05** | **0.995** | **52.90** | **8.18** |

### SID Sony

PSNR (dB) and SSIM are computed in the RAW domain on the SID Sony test set and reported separately for the ×100, ×250, and ×300 exposure-ratio groups. Each cell lists PSNR followed by SSIM. The Average column reports the arithmetic mean across the three groups for each metric.

| Method | x100 | x250 | x300 | Average |
| --- | ---: | ---: | ---: | ---: |
| SID-Unet | 40.535 / 0.951 | 39.160 / 0.941 | 36.516 / 0.924 | 38.737 / 0.939 |
| DNF | 42.127 / 0.957 | 39.496 / 0.943 | 36.971 / 0.929 | 39.531 / 0.943 |
| CANS | 42.137 / 0.959 | 40.231 / 0.945 | 37.442 / 0.931 | 39.937 / 0.945 |
| CANS++ | 42.373 / 0.960 | 40.503 / 0.947 | 37.548 / 0.933 | 40.141 / 0.947 |
| NAFNet32 | 46.301 / 0.990 | 39.387 / 0.960 | 38.601 / 0.961 | 41.429 / 0.970 |
| FrENet | 46.535 / 0.991 | 39.765 / 0.966 | 38.758 / 0.967 | 41.686 / 0.975 |
| **FSENet** | **46.495 / 0.992** | **39.964 / 0.967** | **38.925 / 0.968** | **41.795 / 0.976** |
