import time
import pandas as pd

from src.config import (
    BASE_NOISE_SIGMA,
    DEVICE,
    EPOCHS_BASE,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    ensure_dirs,
    set_seed,
)
from src.dataset import get_mnist_loaders
from src.metrics import evaluate_model
from src.models import AutoencoderCNN, AutoencoderDenso, count_trainable_parameters
from src.train import train_autoencoder
from src.visualize import save_comparison_grid


def run() -> pd.DataFrame:
    ensure_dirs()
    set_seed()
    train_loader, test_loader = get_mnist_loaders()

    experiments = [
        {
            "task": "denoising",
            "label": f"Denoising (sigma={BASE_NOISE_SIGMA})",
            "sigma": BASE_NOISE_SIGMA,
            "in_size": 28,
            "out_size": 28,
            "tag": "denoising",
        },
        {
            "task": "superres",
            "label": "Superres (14x14 -> 28x28)",
            "sigma": 0.0,
            "in_size": 14,
            "out_size": 28,
            "tag": "sr_14to28",
        },
    ]

    records = []

    for exp in experiments:
        for arch_name, model_cls in [("Denso", AutoencoderDenso), ("Convolucional", AutoencoderCNN)]:
            set_seed()
            model = model_cls(input_size=exp["in_size"], output_size=exp["out_size"])
            params = count_trainable_parameters(model)

            print(f"\n=== Comparativa | {exp['label']} | {arch_name} ({params:,} params) ===")
            weights_path = MODELS_DIR / f"compare_{exp['tag']}_{arch_name.lower()}.pt"

            t0 = time.perf_counter()
            model, _ = train_autoencoder(
                model=model,
                train_loader=train_loader,
                test_loader=test_loader,
                device=DEVICE,
                task=exp["task"],
                epochs=EPOCHS_BASE,
                sigma=exp["sigma"],
                in_size=exp["in_size"],
                out_size=exp["out_size"],
                save_path=weights_path,
            )
            elapsed = time.perf_counter() - t0

            metrics = evaluate_model(
                model=model,
                test_loader=test_loader,
                device=DEVICE,
                task=exp["task"],
                sigma=exp["sigma"],
                in_size=exp["in_size"],
                out_size=exp["out_size"],
            )

            fig_path = FIGURES_DIR / f"01_compare_{exp['tag']}_{arch_name.lower()}.png"
            save_comparison_grid(
                model=model,
                dataloader=test_loader,
                device=DEVICE,
                task=exp["task"],
                save_path=fig_path,
                sigma=exp["sigma"],
                in_size=exp["in_size"],
                out_size=exp["out_size"],
            )

            records.append(
                {
                    "tarea": exp["label"],
                    "arquitectura": arch_name,
                    "parametros": params,
                    "tiempo_entrenamiento_s": round(elapsed, 2),
                    "mse_test": round(metrics["mse"], 6),
                    "psnr_test_db": round(metrics["psnr"], 4),
                    "ssim_test": round(metrics["ssim"], 4),
                }
            )

    df = pd.DataFrame(records)
    csv_path = METRICS_DIR / "01_architecture_comparison.csv"
    df.to_csv(csv_path, index=False)
    print("\nResumen comparativo Denso vs. Convolucional:")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()