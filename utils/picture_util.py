import rawpy
import torch
import numpy as np
import torch.nn.functional as F

def pad_image(image):
    if image.dim() == 4:  # [B, C, H, W]
        b, c, h, w = image.shape
        padded_images = []
        for i in range(b):
            padded_image = _pad_single_image(image[i]) 
            padded_images.append(padded_image)
        return torch.stack(padded_images, dim=0)
    else:  # [C, H, W]
        return _pad_single_image(image)


def _pad_single_image(image):
    _, h, w = image.shape

    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8

    #  (left, right, top, bottom)
    padding = (0, pad_w, 0, pad_h)

    padded_image = F.pad(image, padding, mode='reflect')
    return padded_image

def upscale(tensor, scale=4, mode='bicubic'):
    tensor = F.interpolate(tensor, scale_factor=scale, mode=mode)
    return tensor