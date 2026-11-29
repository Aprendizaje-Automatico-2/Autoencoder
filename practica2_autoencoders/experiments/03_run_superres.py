import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from src.config import (
    ALL_SR_CONFIGS,
    BASIC_SR_CONFIGS,
    DEVICE,
    EPOCHS_ADVANCED,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    ensure_dirs,
    set_seed,
)
from src.dataset import get_mnist_loaders, prepare_superres_pair
from src.metrics import compute_mse, compute_psnr, compute_ssim, evaluate_model
from src.models import AutoencoderCNN
from src.train import train_autoencoder
from src.visualize import save_comparison_grid


def _evaluate_bicubic_baseline(
    test_loader: DataLoader, in_size: int, out_size: int
) -> dict[str, float]:
    total_samples = 0
    total_mse = 0.0
    total_psnr = 0.0
    total_ssim = 0.0

    for images, _ in test_loader:
        images = images.to(DEVICE)
        batch_size = images.size(0)
        low_res, target_res = prepare_superres_pair(images, in_size=in_size, out_size=out_size)
        bicubic = torch.clamp(
            v2.functional.resize(
                low_res,
                size=[out_size, out_size],
                interpolation=v2.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            0.0,
            1.0,
        )

        total_mse += compute_mse(bicubic, target_res) * batch_size
        total_psnr += compute_psnr(bicubic, target_res) * batch_size
        total_ssim += compute_ssim(bicubic, target_res) * batch_size
        total_samples += batch_size

    return {
        "mse": total_mse / total_samples,
        "psnr": total_psnr / total_samples,
        "ssim": total_ssim / total_samples,
    }


def _plot_superres_comparison(df: pd.DataFrame) -> None:
    x = np.arange(len(df))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].bar(x - width / 2, df["psnr_bicubica_db"], width, label="Interpolación Bicúbica")
    axes[0].bar(x + width / 2, df["psnr_cnn_db"], width, label="Autoencoder CNN")
    axes[0].set_title("PSNR por configuración de escala")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["escala"], rotation=15)
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].bar(x - width / 2, df["ssim_bicubica"], width, label="Interpolación Bicúbica")
    axes[1].bar(x + width / 2, df["ssim_cnn"], width, label="Autoencoder CNN")
    axes[1].set_title("SSIM por configuración de escala")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["escala"], rotation=15)
    axes[1].set_ylabel("SSIM")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_superres_vs_bicubic.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run() -> pd.DataFrame:
    ensure_dirs()
    set_seed()
    train_loader, test_loader = get_mnist_loaders()

    records = []

    for in_size, out_size in ALL_SR_CONFIGS:
        nivel = "Basico" if (in_size, out_size) in BASIC_SR_CONFIGS else "Avanzado"
        escala = f"{in_size}x{in_size} -> {out_size}x{out_size}"
        print(f"\n=== Tarea 2: Superresolución | Nivel {nivel} | {escala} ===")

        baseline = _evaluate_bicubic_baseline(test_loader, in_size=in_size, out_size=out_size)

        set_seed()
        model = AutoencoderCNN(input_size=in_size, output_size=out_size)
        weights_path = MODELS_DIR / f"superres_cnn_{in_size}to{out_size}.pt"

        model, _ = train_autoencoder(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=DEVICE,
            task="superres",
            epochs=EPOCHS_ADVANCED,
            in_size=in_size,
            out_size=out_size,
            save_path=weights_path,
        )

        metrics = evaluate_model(
            model=model,
            test_loader=test_loader,
            device=DEVICE,
            task="superres",
            in_size=in_size,
            out_size=out_size,
        )

        fig_path = FIGURES_DIR / f"03_superres_{in_size}to{out_size}.png"
        save_comparison_grid(
            model=model,
            dataloader=test_loader,
            device=DEVICE,
            task="superres",
            save_path=fig_path,
            in_size=in_size,
            out_size=out_size,
        )

        records.append(
            {
                "nivel": nivel,
                "escala": escala,
                "factor_pixeles": round((out_size / in_size) ** 2, 2),
                "mse_bicubica": round(baseline["mse"], 6),
                "mse_cnn": round(metrics["mse"], 6),
                "psnr_bicubica_db": round(baseline["psnr"], 4),
                "psnr_cnn_db": round(metrics["psnr"], 4),
                "ganancia_psnr_db": round(metrics["psnr"] - baseline["psnr"], 4),
                "ssim_bicubica": round(baseline["ssim"], 4),
                "ssim_cnn": round(metrics["ssim"], 4),
            }
        )

    df = pd.DataFrame(records)
    csv_path = METRICS_DIR / "03_superres_results.csv"
    df.to_csv(csv_path, index=False)
    _plot_superres_comparison(df)

    print("\nResultados Tarea 2 (Superresolución):")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()