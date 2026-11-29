import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import (
    BASE_NOISE_SIGMA,
    DEVICE,
    EPOCHS_ADVANCED,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    NOISE_LEVELS,
    SEED,
    ensure_dirs,
    set_seed,
)
from src.dataset import add_gaussian_noise, get_mnist_loaders
from src.metrics import compute_mse, compute_psnr, compute_ssim, evaluate_model
from src.models import AutoencoderCNN
from src.train import train_autoencoder
from src.visualize import save_comparison_grid


def _evaluate_noisy_baseline(test_loader: DataLoader, sigma: float) -> dict[str, float]:
    total_samples = 0
    total_mse = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    generator = torch.Generator().manual_seed(SEED)

    for images, _ in test_loader:
        images = images.to(DEVICE)
        batch_size = images.size(0)
        noisy = add_gaussian_noise(images, sigma=sigma, generator=generator)

        total_mse += compute_mse(noisy, images) * batch_size
        total_psnr += compute_psnr(noisy, images) * batch_size
        total_ssim += compute_ssim(noisy, images) * batch_size
        total_samples += batch_size

    return {
        "mse": total_mse / total_samples,
        "psnr": total_psnr / total_samples,
        "ssim": total_ssim / total_samples,
    }


def _plot_denoising_curves(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(df["sigma"], df["psnr_entrada_db"], marker="o", linestyle="--", label="Entrada con ruido")
    axes[0].plot(df["sigma"], df["psnr_reconstruida_db"], marker="s", label="Autoencoder CNN")
    axes[0].set_title("PSNR vs. Nivel de ruido (σ)")
    axes[0].set_xlabel("Desviación típica del ruido (σ)")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(df["sigma"], df["ssim_entrada"], marker="o", linestyle="--", label="Entrada con ruido")
    axes[1].plot(df["sigma"], df["ssim_reconstruida"], marker="s", label="Autoencoder CNN")
    axes[1].set_title("SSIM vs. Nivel de ruido (σ)")
    axes[1].set_xlabel("Desviación típica del ruido (σ)")
    axes[1].set_ylabel("SSIM")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_denoising_degradation_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run() -> pd.DataFrame:
    ensure_dirs()
    set_seed()
    train_loader, test_loader = get_mnist_loaders()

    records = []

    for sigma in NOISE_LEVELS:
        nivel = "Basico" if sigma == BASE_NOISE_SIGMA else "Avanzado"
        print(f"\n=== Tarea 1: Denoising | Nivel {nivel} | sigma={sigma} ===")

        baseline = _evaluate_noisy_baseline(test_loader, sigma=sigma)

        set_seed()
        model = AutoencoderCNN(input_size=28, output_size=28)
        weights_path = MODELS_DIR / f"denoising_cnn_sigma_{sigma:.1f}.pt"

        model, _ = train_autoencoder(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=DEVICE,
            task="denoising",
            epochs=EPOCHS_ADVANCED,
            sigma=sigma,
            save_path=weights_path,
        )

        metrics = evaluate_model(
            model=model,
            test_loader=test_loader,
            device=DEVICE,
            task="denoising",
            sigma=sigma,
        )

        fig_path = FIGURES_DIR / f"02_denoising_sigma_{sigma:.1f}.png"
        save_comparison_grid(
            model=model,
            dataloader=test_loader,
            device=DEVICE,
            task="denoising",
            save_path=fig_path,
            sigma=sigma,
        )

        records.append(
            {
                "nivel": nivel,
                "sigma": sigma,
                "mse_entrada": round(baseline["mse"], 6),
                "mse_reconstruida": round(metrics["mse"], 6),
                "psnr_entrada_db": round(baseline["psnr"], 4),
                "psnr_reconstruida_db": round(metrics["psnr"], 4),
                "ganancia_psnr_db": round(metrics["psnr"] - baseline["psnr"], 4),
                "ssim_entrada": round(baseline["ssim"], 4),
                "ssim_reconstruida": round(metrics["ssim"], 4),
            }
        )

    df = pd.DataFrame(records)
    csv_path = METRICS_DIR / "02_denoising_results.csv"
    df.to_csv(csv_path, index=False)
    _plot_denoising_curves(df)

    print("\nResultados Tarea 1 (Eliminación de ruido):")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()