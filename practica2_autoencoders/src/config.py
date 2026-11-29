from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
METRICS_DIR = OUTPUTS_DIR / "metrics"

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
LATENT_DIM = 64
EPOCHS_BASE = 10       
EPOCHS_ADVANCED = 15

BASE_NOISE_SIGMA = 0.4
NOISE_LEVELS = [0.2, 0.4, 0.6, 0.8]

BASIC_SR_CONFIGS = [
    (14, 28),
    (7, 28),
]
ADVANCED_SR_CONFIGS = [
    (4, 28),   
    (7, 14),   
    (14, 56),  
]
ALL_SR_CONFIGS = BASIC_SR_CONFIGS + ADVANCED_SR_CONFIGS

NUM_VIS_SAMPLES = 10

def ensure_dirs() -> None:
    """Crea la estructura de directorios de salida si no existe."""
    for directory in (DATA_DIR, FIGURES_DIR, MODELS_DIR, METRICS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Fija las semillas aleatorias para garantizar reproducibilidad."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)