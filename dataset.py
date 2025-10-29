import torch
from torch.utils.data import Dataset
from torchvision import transforms
import os
from PIL import Image
import math
import torch.nn.functional as F

import numpy as np
import random
from scipy.ndimage import gaussian_filter


# 自定义Dataset
class MyDataset(Dataset):
    def __init__(self, path, input_transform=None, target_transform=None, kernel_size=5, sigma=1.0, is_train=False):
        self.path = path
        self.input_transform = input_transform
        self.target_transform = target_transform
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.is_train = is_train
        self.image_paths = sorted(os.listdir(os.path.join(path, 'CT')))
        self.target_paths = sorted(os.listdir(os.path.join(path, 'CTA')))

    def __len__(self):
        return len(self.image_paths)

    def apply_augmentations(self, ct_img, cta_img):

        if random.random() < 0.5:
            angle = random.uniform(-15, 15)
            ct_img = ct_img.rotate(angle, resample=Image.BILINEAR)
            cta_img = cta_img.rotate(angle, resample=Image.BILINEAR)


        if random.random() < 0.5:
            ct_img = ct_img.transpose(Image.FLIP_LEFT_RIGHT)
            cta_img = cta_img.transpose(Image.FLIP_LEFT_RIGHT)

        if random.random() < 0.5:
            ct_img = ct_img.transpose(Image.FLIP_TOP_BOTTOM)
            cta_img = cta_img.transpose(Image.FLIP_TOP_BOTTOM)

        return ct_img, cta_img

    def __getitem__(self, idx):
        image_path = os.path.join(self.path, 'CT', self.image_paths[idx])
        target_path = os.path.join(self.path, 'CTA', self.target_paths[idx])

        image = Image.open(image_path).convert('L')
        target = Image.open(target_path).convert('L')

        if self.is_train:
            image, target = self.apply_augmentations(image, target)

        if self.input_transform:
            image = self.input_transform(image)
        if self.target_transform:
            target = self.target_transform(target)

        return image, target