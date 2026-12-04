import os
import glob
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import rawpy
import torch
from torch.utils.data import Dataset


def parse_exposure_from_name(filename: str) -> float:
    # 10003_00_0.1s.ARW -> 0.1
    return float(filename[9:-5])


def pack_raw_sony(raw: rawpy.RawPy) -> np.ndarray:
    im = raw.raw_image_visible.astype(np.float32)
    im = np.maximum(im - 512, 0) / (16383 - 512)
    im = np.expand_dims(im, axis=2)
    h, w, _ = im.shape
    out = np.concatenate(
        (
            im[0:h:2, 0:w:2, :],
            im[0:h:2, 1:w:2, :],
            im[1:h:2, 1:w:2, :],
            im[1:h:2, 0:w:2, :],
        ),
        axis=2,
    )
    return out


def hwc_to_chw(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()


def random_aug_pair(inp: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if np.random.randint(2) == 1:
        inp = np.flip(inp, axis=0)
        gt = np.flip(gt, axis=0)
    if np.random.randint(2) == 1:
        inp = np.flip(inp, axis=1)
        gt = np.flip(gt, axis=1)
    return inp.copy(), gt.copy()


@dataclass
class PairItem:
    short_path: str
    long_path: str
    ratio: int


class SIDRawTrainDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        crop_size: int = 1024,
        if_augmentation: bool = True,
        cache_in_memory: bool = False,
        split_prefix: str = '0',
        paired_txt: str = None,
        num_patches: int = 1,
        patch_mode: str = 'random',   # 'non_overlapped' or 'random'
    ):
        self.root_dir = root_dir
        self.short_dir = os.path.join(root_dir, 'short')
        self.long_dir = os.path.join(root_dir, 'long')
        self.crop_size = crop_size
        self.if_augmentation = if_augmentation
        self.cache_in_memory = cache_in_memory
        self.num_patches = num_patches
        self.patch_mode = patch_mode
        self.paired_txt = paired_txt
        self.samples = []
        """
        self.long_paths = sorted(glob.glob(os.path.join(self.long_dir, f'{split_prefix}*.ARW')))
        self.short_index = {}
        for p in sorted(glob.glob(os.path.join(self.short_dir, f'{split_prefix}*.ARW'))):
            key = os.path.basename(p)[:5]
            self.short_index.setdefault(key, []).append(p)
        """
        self.short_index = {}

        if paired_txt is not None:
            with open(paired_txt, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    short_name, long_name, ratio = line.split()
                    self.samples.append({
                        'short_path': os.path.join(self.short_dir, short_name),
                        'long_path': os.path.join(self.long_dir, long_name),
                        'ratio': int(ratio),
                    })
            self.long_paths = None
        else:
            self.long_paths = sorted(glob.glob(os.path.join(self.long_dir, f'{split_prefix}*.ARW')))
            for p in sorted(glob.glob(os.path.join(self.short_dir, f'{split_prefix}*.ARW'))):
                key = os.path.basename(p)[:5]
                self.short_index.setdefault(key, []).append(p)

        self.input_cache = {}
        self.gt_cache = {}
    """
    def __len__(self):
        return len(self.long_paths)
    """
    def __len__(self):
        if self.paired_txt is not None:
            return len(self.samples)
        return len(self.long_paths)

    def _load_pair(self, long_path: str, short_path: str, ratio_override=None):
        short_name = os.path.basename(short_path)
        long_name = os.path.basename(long_path)

        if ratio_override is None:
            ratio = int(min(parse_exposure_from_name(long_name) / parse_exposure_from_name(short_name), 300))
        else:
            ratio = int(ratio_override)

        cache_key = (short_path, ratio)
        if self.cache_in_memory and cache_key in self.input_cache:
            inp = self.input_cache[cache_key]
        else:
            raw = rawpy.imread(short_path)
            # Scale the short-exposure RAW input by its exposure ratio before clipping
            inp = pack_raw_sony(raw) * ratio
            inp = np.minimum(inp, 1.0)
            if self.cache_in_memory:
                self.input_cache[cache_key] = inp

        if self.cache_in_memory and long_path in self.gt_cache:
            gt = self.gt_cache[long_path]
        else:
            raw = rawpy.imread(long_path)
            gt = pack_raw_sony(raw)
            gt = np.minimum(gt, 1.0)
            if self.cache_in_memory:
                self.gt_cache[long_path] = gt

        return inp, gt, ratio

    def _sample_patch_coords(self, h: int, w: int):
        ps = self.crop_size
        coords = []

        if self.patch_mode == 'non_overlapped':
            nh = h // ps
            nw = w // ps

            if nh * nw >= self.num_patches:
                h0 = np.random.randint(0, h - nh * ps + 1)
                w0 = np.random.randint(0, w - nw * ps + 1)

                for i in range(nh):
                    for j in range(nw):
                        yy = h0 + i * ps
                        xx = w0 + j * ps
                        coords.append((yy, xx))

                random.shuffle(coords)
                coords = coords[:self.num_patches]
            else:
                # fallback: random crop
                for _ in range(self.num_patches):
                    yy = np.random.randint(0, h - ps + 1)
                    xx = np.random.randint(0, w - ps + 1)
                    coords.append((yy, xx))
        else:
            for _ in range(self.num_patches):
                yy = np.random.randint(0, h - ps + 1)
                xx = np.random.randint(0, w - ps + 1)
                coords.append((yy, xx))

        return coords

    def __getitem__(self, idx):
        """
        long_path = self.long_paths[idx]
        key = os.path.basename(long_path)[:5]
        short_path = random.choice(self.short_index[key])

        inp, gt, ratio = self._load_pair(long_path, short_path)
        """
        if self.paired_txt is not None:
            sample = self.samples[idx]
            short_path = sample['short_path']
            long_path = sample['long_path']
            ratio_override = sample['ratio']
            inp, gt, ratio = self._load_pair(long_path, short_path, ratio_override=ratio_override)
        else:
            long_path = self.long_paths[idx]
            key = os.path.basename(long_path)[:5]
            short_path = random.choice(self.short_index[key])
            inp, gt, ratio = self._load_pair(long_path, short_path)
            
        h, w, _ = inp.shape

        coords = self._sample_patch_coords(h, w)

        inp_patches = []
        gt_patches = []
        for yy, xx in coords:
            inp_patch = inp[yy:yy + self.crop_size, xx:xx + self.crop_size, :]
            gt_patch = gt[yy:yy + self.crop_size, xx:xx + self.crop_size, :]

            if self.if_augmentation:
                inp_patch, gt_patch = random_aug_pair(inp_patch, gt_patch)

            inp_patches.append(hwc_to_chw(inp_patch))
            gt_patches.append(hwc_to_chw(gt_patch))

        inp_patches = torch.stack(inp_patches, dim=0)   # [N, C, H, W]
        gt_patches = torch.stack(gt_patches, dim=0)     # [N, C, H, W]

        return inp_patches, gt_patches



class SIDRawEvalDataset(Dataset):
    def __init__(self, root_dir, paired_txt=None, split_prefix='2', return_ratio=True):
        self.root_dir = root_dir
        self.short_dir = os.path.join(root_dir, 'short')
        self.long_dir = os.path.join(root_dir, 'long')
        self.return_ratio = return_ratio
        self.samples = []

        if paired_txt is not None:
            with open(paired_txt, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    short_name, long_name, ratio = line.split()
                    self.samples.append({
                        'short_path': os.path.join(self.short_dir, short_name),
                        'long_path': os.path.join(self.long_dir, long_name),
                        'ratio': int(ratio),
                    })
        else:
            long_names = sorted([x for x in os.listdir(self.long_dir) if x.startswith(split_prefix)])
            for long_name in long_names:
                scene_id = long_name[:5]
                short_names = sorted([x for x in os.listdir(self.short_dir) if x.startswith(scene_id)])
                long_exp = float(long_name[9:-5])
                for short_name in short_names:
                    short_exp = float(short_name[9:-5])
                    ratio = int(min(long_exp / short_exp, 300))
                    self.samples.append({
                        'short_path': os.path.join(self.short_dir, short_name),
                        'long_path': os.path.join(self.long_dir, long_name),
                        'ratio': ratio,
                    })

    def __getitem__(self, index):
        sample = self.samples[index]
        short_raw = rawpy.imread(sample['short_path'])
        long_raw = rawpy.imread(sample['long_path'])

        ratio = sample['ratio']
        blur = pack_raw_sony(short_raw) * ratio
        sharp = pack_raw_sony(long_raw)

        blur = np.clip(blur, 0, 1)
        sharp = np.clip(sharp, 0, 1)

        blur = torch.from_numpy(blur.transpose(2, 0, 1)).float()
        sharp = torch.from_numpy(sharp.transpose(2, 0, 1)).float()

        if self.return_ratio:
            return blur, sharp, ratio
        else:
            return blur, sharp
        
    def __len__(self):
        return len(self.samples)



def postprocess_long_rgb_sony(raw):
    im = raw.postprocess(
        use_camera_wb=True,
        half_size=False,
        no_auto_bright=True,
        output_bps=16
    )
    return np.float32(im / 65535.0)




class SIDRawTrainDatasetCans(Dataset):
    def __init__(
        self,
        root_dir: str,
        crop_size: int = 1024,
        if_augmentation: bool = True,
        cache_in_memory: bool = False,
        split_prefix: str = '0',
        paired_txt: str = None,
        num_patches: int = 1,
        patch_mode: str = 'random',   # 'non_overlapped' or 'random'
        return_rgb_gt: bool = False,

    ):
        self.root_dir = root_dir
        self.short_dir = os.path.join(root_dir, 'short')
        self.long_dir = os.path.join(root_dir, 'long')
        self.crop_size = crop_size
        self.if_augmentation = if_augmentation
        self.cache_in_memory = cache_in_memory
        self.num_patches = num_patches
        self.patch_mode = patch_mode
        self.return_rgb_gt = return_rgb_gt
        self.paired_txt = paired_txt
        self.samples = []
        """
        self.long_paths = sorted(glob.glob(os.path.join(self.long_dir, f'{split_prefix}*.ARW')))
        self.short_index = {}
        for p in sorted(glob.glob(os.path.join(self.short_dir, f'{split_prefix}*.ARW'))):
            key = os.path.basename(p)[:5]
            self.short_index.setdefault(key, []).append(p)
        """
        self.short_index = {}

        if paired_txt is not None:
            with open(paired_txt, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    short_name, long_name, ratio = line.split()
                    self.samples.append({
                        'short_path': os.path.join(self.short_dir, short_name),
                        'long_path': os.path.join(self.long_dir, long_name),
                        'ratio': int(ratio),
                    })
            self.long_paths = None
        else:
            self.long_paths = sorted(glob.glob(os.path.join(self.long_dir, f'{split_prefix}*.ARW')))
            for p in sorted(glob.glob(os.path.join(self.short_dir, f'{split_prefix}*.ARW'))):
                key = os.path.basename(p)[:5]
                self.short_index.setdefault(key, []).append(p)

        self.input_cache = {}
        self.gt_cache = {}
        self.gt_rgb_cache = {}
    """
    def __len__(self):
        return len(self.long_paths)
    """
    def __len__(self):
        if self.paired_txt is not None:
            return len(self.samples)
        return len(self.long_paths)

    
    def _load_pair(self, long_path: str, short_path: str, ratio_override=None):
        short_name = os.path.basename(short_path)
        long_name = os.path.basename(long_path)

        if ratio_override is None:
            ratio = int(min(parse_exposure_from_name(long_name) / parse_exposure_from_name(short_name), 300))
        else:
            ratio = int(ratio_override)

        cache_key = (short_path, ratio)
        if self.cache_in_memory and cache_key in self.input_cache:
            inp = self.input_cache[cache_key]
        else:
            raw = rawpy.imread(short_path)
            inp = pack_raw_sony(raw) * ratio
            inp = np.minimum(inp, 1.0)
            if self.cache_in_memory:
                self.input_cache[cache_key] = inp

        if self.cache_in_memory and long_path in self.gt_cache:
            gt_raw = self.gt_cache[long_path]
        else:
            raw = rawpy.imread(long_path)
            gt_raw = pack_raw_sony(raw)
            gt_raw = np.minimum(gt_raw, 1.0)
            if self.cache_in_memory:
                self.gt_cache[long_path] = gt_raw

        gt_rgb = None
        if self.return_rgb_gt:
            if self.cache_in_memory and long_path in self.gt_rgb_cache:
                gt_rgb = self.gt_rgb_cache[long_path]
            else:
                raw = rawpy.imread(long_path)
                gt_rgb = postprocess_long_rgb_sony(raw)
                if self.cache_in_memory:
                    self.gt_rgb_cache[long_path] = gt_rgb

        return inp, gt_raw, gt_rgb, ratio
        
    def _sample_patch_coords(self, h: int, w: int):
        ps = self.crop_size
        coords = []

        if self.patch_mode == 'non_overlapped':
            nh = h // ps
            nw = w // ps

            if nh * nw >= self.num_patches:
                h0 = np.random.randint(0, h - nh * ps + 1)
                w0 = np.random.randint(0, w - nw * ps + 1)

                for i in range(nh):
                    for j in range(nw):
                        yy = h0 + i * ps
                        xx = w0 + j * ps
                        coords.append((yy, xx))

                random.shuffle(coords)
                coords = coords[:self.num_patches]
            else:
                # fallback: random crop
                for _ in range(self.num_patches):
                    yy = np.random.randint(0, h - ps + 1)
                    xx = np.random.randint(0, w - ps + 1)
                    coords.append((yy, xx))
        else:
            for _ in range(self.num_patches):
                yy = np.random.randint(0, h - ps + 1)
                xx = np.random.randint(0, w - ps + 1)
                coords.append((yy, xx))

        return coords

    def __getitem__(self, idx):
        if self.paired_txt is not None:
            sample = self.samples[idx]
            short_path = sample['short_path']
            long_path = sample['long_path']
            ratio_override = sample['ratio']
            inp, gt_raw, gt_rgb, ratio = self._load_pair(long_path, short_path, ratio_override=ratio_override)
        else:
            long_path = self.long_paths[idx]
            key = os.path.basename(long_path)[:5]
            short_path = random.choice(self.short_index[key])
            inp, gt_raw, gt_rgb, ratio = self._load_pair(long_path, short_path)

        h, w, _ = inp.shape

        coords = self._sample_patch_coords(h, w)

        inp_patches = []
        gt_raw_patches = []
        gt_rgb_patches = []

        for yy, xx in coords:
            inp_patch = inp[yy:yy + self.crop_size, xx:xx + self.crop_size, :]
            gt_raw_patch = gt_raw[yy:yy + self.crop_size, xx:xx + self.crop_size, :]

            if self.return_rgb_gt:
                rgb_yy = yy * 2
                rgb_xx = xx * 2
                rgb_ps = self.crop_size * 2
                gt_rgb_patch = gt_rgb[rgb_yy:rgb_yy + rgb_ps, rgb_xx:rgb_xx + rgb_ps, :]
            else:
                gt_rgb_patch = None

            if self.if_augmentation:
                if np.random.randint(2) == 1:
                    inp_patch = np.flip(inp_patch, axis=0)
                    gt_raw_patch = np.flip(gt_raw_patch, axis=0)
                    if gt_rgb_patch is not None:
                        gt_rgb_patch = np.flip(gt_rgb_patch, axis=0)

                if np.random.randint(2) == 1:
                    inp_patch = np.flip(inp_patch, axis=1)
                    gt_raw_patch = np.flip(gt_raw_patch, axis=1)
                    if gt_rgb_patch is not None:
                        gt_rgb_patch = np.flip(gt_rgb_patch, axis=1)

            inp_patches.append(hwc_to_chw(inp_patch))
            gt_raw_patches.append(hwc_to_chw(gt_raw_patch))
            if gt_rgb_patch is not None:
                gt_rgb_patches.append(hwc_to_chw(gt_rgb_patch.copy()))

        inp_patches = torch.stack(inp_patches, dim=0)
        gt_raw_patches = torch.stack(gt_raw_patches, dim=0)

        if self.return_rgb_gt:
            gt_rgb_patches = torch.stack(gt_rgb_patches, dim=0)
            return inp_patches, gt_raw_patches, gt_rgb_patches

        return inp_patches, gt_raw_patches


class SIDRawEvalDatasetCANS(Dataset):
    def __init__(self, root_dir, paired_txt=None, split_prefix='1', return_ratio=True):
        self.root_dir = root_dir
        self.short_dir = os.path.join(root_dir, 'short')
        self.long_dir = os.path.join(root_dir, 'long')
        self.return_ratio = return_ratio
        self.samples = []

        if paired_txt is not None:
            with open(paired_txt, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    short_name, long_name, ratio = line.split()
                    self.samples.append({
                        'short_path': os.path.join(self.short_dir, short_name),
                        'long_path': os.path.join(self.long_dir, long_name),
                        'ratio': int(ratio),
                    })
        else:
            long_names = sorted([x for x in os.listdir(self.long_dir) if x.startswith(split_prefix)])
            for long_name in long_names:
                scene_id = long_name[:5]
                short_names = sorted([x for x in os.listdir(self.short_dir) if x.startswith(scene_id)])
                long_exp = float(long_name[9:-5])
                for short_name in short_names:
                    short_exp = float(short_name[9:-5])
                    ratio = int(min(long_exp / short_exp, 300))
                    self.samples.append({
                        'short_path': os.path.join(self.short_dir, short_name),
                        'long_path': os.path.join(self.long_dir, long_name),
                        'ratio': ratio,
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        short_raw = rawpy.imread(sample['short_path'])
        long_raw = rawpy.imread(sample['long_path'])

        ratio = sample['ratio']
        blur = pack_raw_sony(short_raw) * ratio
        sharp_raw = pack_raw_sony(long_raw)
        sharp_rgb = postprocess_long_rgb_sony(long_raw)

        blur = np.clip(blur, 0, 1)
        sharp_raw = np.clip(sharp_raw, 0, 1)
        sharp_rgb = np.clip(sharp_rgb, 0, 1)

        blur = torch.from_numpy(blur.transpose(2, 0, 1)).float()
        sharp_raw = torch.from_numpy(sharp_raw.transpose(2, 0, 1)).float()
        sharp_rgb = torch.from_numpy(sharp_rgb.transpose(2, 0, 1)).float()

        if self.return_ratio:
            return blur, sharp_raw, sharp_rgb, ratio
        else:
            return blur, sharp_raw, sharp_rgb