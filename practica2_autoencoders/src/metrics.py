import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import SEED
from src.dataset import add_gaussian_noise, prepare_superres_pair


def _gaussian_window(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    window_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    return window_2d.unsqueeze(0).unsqueeze(0)


def compute_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return F.mse_loss(pred, target).item()


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse_per_image = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr_per_image = 10.0 * torch.log10(1.0 / torch.clamp(mse_per_image, min=1e-10))
    return psnr_per_image.mean().item()


def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    height = pred.shape[-1]
    window_size = min(7, height if height % 2 == 1 else height - 1)
    pad = window_size // 2
    window = _gaussian_window(window_size, 1.5, pred.device, pred.dtype)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu1 = F.conv2d(pred, window, padding=pad, groups=1)
    mu2 = F.conv2d(target, window, padding=pad, groups=1)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=1) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=1) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=1) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / denominator
    return ssim_map.mean().item()


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    task: str,
    sigma: float = 0.0,
    in_size: int = 28,
    out_size: int = 28,
    seed: int = SEED,
) -> dict[str, float]:
    model.eval()
    total_samples = 0
    total_mse = 0.0
    total_psnr = 0.0
    total_ssim = 0.0

    generator = torch.Generator().manual_seed(seed) if task == "denoising" else None

    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)
            batch_size = images.size(0)

            if task == "denoising":
                degraded = add_gaussian_noise(images, sigma=sigma, generator=generator)
                target = images
            elif task == "superres":
                degraded, target = prepare_superres_pair(images, in_size=in_size, out_size=out_size)
            else:
                raise ValueError(f"Tarea no soportada: {task}")

            recon = model(degraded)

            total_mse += compute_mse(recon, target) * batch_size
            total_psnr += compute_psnr(recon, target) * batch_size
            total_ssim += compute_ssim(recon, target) * batch_size
            total_samples += batch_size

    return {
        "mse": total_mse / total_samples,
        "psnr": total_psnr / total_samples,
        "ssim": total_ssim / total_samples,
    }