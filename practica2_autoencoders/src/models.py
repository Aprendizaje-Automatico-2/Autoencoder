import math
import torch
import torch.nn as nn


def conv2d_out_size(size: int, kernel: int = 3, stride: int = 2, padding: int = 1) -> int:
    return math.floor((size - kernel + 2 * padding) / stride) + 1


class AutoencoderDenso(nn.Module):

    def __init__(self, input_size: int = 28, output_size: int = 28, latent_dim: int = 64):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

        in_features = input_size * input_size
        out_features = output_size * output_size

        self.aplanar = nn.Flatten()
        self.fc_encoder1 = nn.Linear(in_features=in_features, out_features=256)
        self.relu1 = nn.ReLU()
        self.fc_encoder2 = nn.Linear(in_features=256, out_features=128)
        self.relu2 = nn.ReLU()
        self.fc_encoder3 = nn.Linear(in_features=128, out_features=latent_dim)

        self.fc_decoder1 = nn.Linear(in_features=latent_dim, out_features=128)
        self.relu3 = nn.ReLU()
        self.fc_decoder2 = nn.Linear(in_features=128, out_features=256)
        self.relu4 = nn.ReLU()
        self.fc_decoder3 = nn.Linear(in_features=256, out_features=out_features)
        self.sigmoid = nn.Sigmoid()
        self.desaplanar = nn.Unflatten(dim=1, unflattened_size=(1, output_size, output_size))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.aplanar(x)
        x = self.relu1(self.fc_encoder1(x))
        x = self.relu2(self.fc_encoder2(x))
        return self.fc_encoder3(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.relu3(self.fc_decoder1(z))
        x = self.relu4(self.fc_decoder2(x))
        x = self.sigmoid(self.fc_decoder3(x))
        return self.desaplanar(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class AutoencoderCNN(nn.Module):

    def __init__(self, input_size: int = 28, output_size: int = 28, latent_dim: int = 64):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

        stride1 = 2 if input_size >= 7 else 1
        stride2 = 2 if input_size >= 14 else 1

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=stride1, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=stride2, padding=1)
        self.relu2 = nn.ReLU()

        h1 = conv2d_out_size(input_size, kernel=3, stride=stride1, padding=1)
        h2 = conv2d_out_size(h1, kernel=3, stride=stride2, padding=1)
        flat_dim = 32 * h2 * h2

        self.aplanar = nn.Flatten()
        self.fc_encoder = nn.Linear(in_features=flat_dim, out_features=latent_dim)

        self.fc_decoder = nn.Linear(in_features=latent_dim, out_features=32 * 7 * 7)
        self.relu3 = nn.ReLU()
        self.desaplanar = nn.Unflatten(dim=1, unflattened_size=(32, 7, 7))

        if output_size == 14:
            self.decoder_conv = nn.Sequential(
                nn.ConvTranspose2d(32, 16, kernel_size=3, stride=1, padding=1, output_padding=0),
                nn.ReLU(),
                nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.Sigmoid(),
            )
        elif output_size == 28:
            self.decoder_conv = nn.Sequential(
                nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.ReLU(),
                nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.Sigmoid(),
            )
        elif output_size == 56:
            self.decoder_conv = nn.Sequential(
                nn.ConvTranspose2d(32, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.ReLU(),
                nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.ReLU(),
                nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.Sigmoid(),
            )
        else:
            raise ValueError(f"Resolución de salida no soportada: {output_size}. Usa 14, 28 o 56.")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.aplanar(x)
        return self.fc_encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.relu3(self.fc_decoder(z))
        x = self.desaplanar(x)
        return self.decoder_conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)