import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

def denormalize(tensor):
    return tensor * 0.5 + 0.5

def calculate_ssim_single_channel(img1, img2, win_size=7):
    ssim_values = []
    for i in range(img1.shape[0]):
        img1_single = denormalize(img1[i].squeeze()).detach().cpu().numpy()
        img2_single = denormalize(img2[i].squeeze()).detach().cpu().numpy()
        ssim_value = ssim(img1_single, img2_single, data_range=1, win_size=win_size)
        ssim_values.append(ssim_value)
    return np.mean(ssim_values)

def calculate_ssim_multi_channel(img1, img2, win_size=7):
    ssim_values = []
    for i in range(img1.shape[0]):
        img1_single = denormalize(img1[i]).permute(1, 2, 0).detach().cpu().numpy()
        img2_single = denormalize(img2[i]).permute(1, 2, 0).detach().cpu().numpy()
        ssim_value = ssim(img1_single, img2_single, multichannel=True, data_range=1, win_size=win_size, channel_axis=-1)
        ssim_values.append(ssim_value)
    return np.mean(ssim_values)

def calculate_psnr(img1, img2):
    psnr_values = []
    for i in range(img1.shape[0]):
        img1_single = denormalize(img1[i]).detach().cpu().numpy()
        img2_single = denormalize(img2[i]).detach().cpu().numpy()
        psnr_value = psnr(img1_single, img2_single, data_range=1)
        psnr_values.append(psnr_value)
    return np.mean(psnr_values)

def calculate_mape(img1, img2):
    mape_values = []
    for i in range(img1.shape[0]):
        img1_single = img1[i].detach().cpu().numpy()
        img2_single = img2[i].detach().cpu().numpy()
        mask = np.abs(img1_single) > 1e-8
        actual, predicted = np.array(img1_single), np.array(img2_single)

        # actual = np.where(actual == 0, 1, actual)
        mape_value = np.mean(np.abs((actual - predicted) / actual)) * 100
        mape_values.append(mape_value)
    return np.mean(mape_values)

def calculate_mae(img1, img2):
    mae_values = []
    for i in range(img1.shape[0]):
        img1_single = denormalize(img1[i])
        img2_single = denormalize(img2[i])
        mae_value = F.l1_loss(img1_single, img2_single).item()
        mae_values.append(mae_value)
    return np.mean(mae_values)

def calculate_metrics(img1_batch, img2_batch, win_size=7):
    ssim_values = []
    psnr_values = []
    mae_values = []


    for img1, img2 in zip(img1_batch, img2_batch):
        ssim_value = calculate_ssim_multi_channel(img1.unsqueeze(0), img2.unsqueeze(0), win_size) if img1.size(0) == 3 else calculate_ssim_single_channel(img1.unsqueeze(0), img2.unsqueeze(0), win_size)
        psnr_value = calculate_psnr(img1.unsqueeze(0), img2.unsqueeze(0))
        mae_value = calculate_mae(img1.unsqueeze(0), img2.unsqueeze(0))
        mape_value = calculate_mape(img1.unsqueeze(0), img2.unsqueeze(0))

        ssim_values.append(ssim_value)
        psnr_values.append(psnr_value)
        mae_values.append(mae_value)


    return np.mean(ssim_values), np.mean(mae_values), np.mean(psnr_values)


def gaussian_filter_3d(kernel_size=11, sigma=1.5):
    coords = torch.arange(kernel_size).float() - kernel_size // 2
    x, y, z = torch.meshgrid(coords, coords, coords, indexing='ij')
    kernel = torch.exp(-(x * x + y * y + z * z) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel.unsqueeze(0).unsqueeze(0)


def calculate_batch_ssim_3d(img1, img2, window_size=11, sigma=1.5):

    if img1.dim() != 5 or img2.dim() != 5:
        raise ValueError("input must 5D tenser [B, C, D, H, W]")

    img1 = denormalize(img1)
    img2 = denormalize(img2)

    batch_size, channels = img1.shape[:2]

    window = gaussian_filter_3d(window_size, sigma).to(img1.device)
    window = window.expand(channels, 1, window_size, window_size, window_size)

    ssim_values = []

    for b in range(batch_size):
        img1_sample = img1[b:b + 1]  # [1, C, D, H, W]
        img2_sample = img2[b:b + 1]

        mu1 = F.conv3d(img1_sample, window, padding=window_size // 2, groups=channels)
        mu2 = F.conv3d(img2_sample, window, padding=window_size // 2, groups=channels)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv3d(img1_sample * img1_sample, window, padding=window_size // 2, groups=channels) - mu1_sq
        sigma2_sq = F.conv3d(img2_sample * img2_sample, window, padding=window_size // 2, groups=channels) - mu2_sq
        sigma12 = F.conv3d(img1_sample * img2_sample, window, padding=window_size // 2, groups=channels) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        ssim_val = ssim_map.mean().item()
        ssim_values.append(ssim_val)

    return np.mean(ssim_values)

