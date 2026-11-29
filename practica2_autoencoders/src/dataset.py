import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from src.config import BATCH_SIZE, DATA_DIR


def get_mnist_loaders(batch_size: int = BATCH_SIZE) -> tuple[DataLoader, DataLoader]:
 
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])

    train_dataset = datasets.MNIST(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=str(DATA_DIR), train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def add_gaussian_noise(
    images: torch.Tensor,
    sigma: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
 
    if sigma <= 0.0:
        return images.clone()

    if generator is not None:
        # Se genera en CPU para evitar incompatibilidad de dispositivo con Generator
        noise = torch.randn(images.size(), generator=generator, dtype=images.dtype).to(images.device)
    else:
        noise = torch.randn_like(images)

    noisy_images = images + sigma * noise
    return torch.clamp(noisy_images, 0.0, 1.0)


def prepare_superres_pair(
    images: torch.Tensor,
    in_size: int,
    out_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:

    if in_size == images.shape[-1]:
        low_res = images.clone()
    else:
        low_res = v2.functional.resize(
            images,
            size=[in_size, in_size],
            interpolation=v2.InterpolationMode.BILINEAR,
            antialias=True,
        )

    if out_size == images.shape[-1]:
        target_res = images
    else:
        target_res = v2.functional.resize(
            images,
            size=[out_size, out_size],
            interpolation=v2.InterpolationMode.BICUBIC,
            antialias=True,
        )

    return torch.clamp(low_res, 0.0, 1.0), torch.clamp(target_res, 0.0, 1.0)