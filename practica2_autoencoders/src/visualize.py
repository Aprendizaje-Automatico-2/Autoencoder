from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import NUM_VIS_SAMPLES, SEED
from src.dataset import add_gaussian_noise, prepare_superres_pair


def save_comparison_grid(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    task: str,
    save_path: Path,
    sigma: float = 0.0,
    in_size: int = 28,
    out_size: int = 28,
    num_samples: int = NUM_VIS_SAMPLES,
    seed: int = SEED,
) -> None:
    model.eval()
    images, _ = next(iter(dataloader))
    images = images[:num_samples].to(device)

    if task == "denoising":
        generator = torch.Generator().manual_seed(seed)
        degraded = add_gaussian_noise(images, sigma=sigma, generator=generator)
        originals = images
        top_title = "Original"
        mid_title = f"Ruido (σ={sigma})"
    elif task == "superres":
        degraded, originals = prepare_superres_pair(images, in_size=in_size, out_size=out_size)
        top_title = f"Original ({out_size}x{out_size})"
        mid_title = f"Entrada ({in_size}x{in_size})"
    else:
        raise ValueError(f"Tarea no soportada: {task}")

    with torch.no_grad():
        reconstructions = model(degraded)

    originals_cpu = originals.cpu()
    degraded_cpu = degraded.cpu()
    reconstructions_cpu = reconstructions.cpu()

    fig, axes = plt.subplots(3, num_samples, figsize=(num_samples * 1.5, 4.8))

    for i in range(num_samples):
        axes[0, i].imshow(originals_cpu[i].squeeze(), cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, i].set_title(top_title, fontsize=8)
        axes[0, i].axis("off")

        axes[1, i].imshow(
            degraded_cpu[i].squeeze(),
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        axes[1, i].set_title(mid_title, fontsize=8)
        axes[1, i].axis("off")

        axes[2, i].imshow(reconstructions_cpu[i].squeeze(), cmap="gray", vmin=0.0, vmax=1.0)
        axes[2, i].set_title("Reconstruida", fontsize=8)
        axes[2, i].axis("off")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)