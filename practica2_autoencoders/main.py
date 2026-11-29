import argparse
import importlib
from src.config import DEVICE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        choices=["all", "compare", "denoising", "superres"],
    )
    args = parser.parse_args()

    print(f"Dispositivo de ejecución: {DEVICE}")

    if args.step in ("all", "compare"):
        mod_compare = importlib.import_module("experiments.01_compare_architectures")
        mod_compare.run()

    if args.step in ("all", "denoising"):
        mod_denoising = importlib.import_module("experiments.02_run_denoising")
        mod_denoising.run()

    if args.step in ("all", "superres"):
        mod_superres = importlib.import_module("experiments.03_run_superres")
        mod_superres.run()


if __name__ == "__main__":
    main()