from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.config import EPOCHS_BASE, LEARNING_RATE, SEED
from src.dataset import add_gaussian_noise, prepare_superres_pair


def _prepare_batch(
    images: torch.Tensor,
    task: str,
    sigma: float,
    in_size: int,
    out_size: int,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if task == "denoising":
        inputs = add_gaussian_noise(images, sigma=sigma, generator=generator)
        return inputs, images
    if task == "superres":
        return prepare_superres_pair(images, in_size=in_size, out_size=out_size)
    raise ValueError(f"Tarea no soportada: {task}")


def train_autoencoder(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    task: str,
    epochs: int = EPOCHS_BASE,
    lr: float = LEARNING_RATE,
    sigma: float = 0.0,
    in_size: int = 28,
    out_size: int = 28,
    save_path: Path | None = None,
    seed: int = SEED,
) -> tuple[nn.Module, dict[str, list[float]]]:
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0

        for images, _ in train_loader:
            images = images.to(device)
            inputs, targets = _prepare_batch(
                images, task=task, sigma=sigma, in_size=in_size, out_size=out_size, generator=None
            )

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()

        train_loss = train_loss_sum / len(train_loader)

        model.eval()
        val_loss_sum = 0.0
        val_gen = torch.Generator().manual_seed(seed) if task == "denoising" else None

        with torch.no_grad():
            for images, _ in test_loader:
                images = images.to(device)
                inputs, targets = _prepare_batch(
                    images, task=task, sigma=sigma, in_size=in_size, out_size=out_size, generator=val_gen
                )
                outputs = model(inputs)
                val_loss_sum += criterion(outputs, targets).item()

        val_loss = val_loss_sum / len(test_loader)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"Epoch {epoch + 1:02d}/{epochs:02d} | Train MSE: {train_loss:.5f} | Val MSE: {val_loss:.5f}")

        if save_path is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)

    if save_path is not None and save_path.exists():
        state_dict = torch.load(save_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)

    return model, history


def load_trained_model(model: nn.Module, weights_path: Path, device: torch.device) -> nn.Module:
    model = model.to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model