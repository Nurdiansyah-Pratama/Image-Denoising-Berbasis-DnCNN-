"""Arsitektur DnCNN (Denoising Convolutional Neural Network).

Referensi:
    Zhang, K., Zuo, W., Chen, Y., Meng, D., & Zhang, L. (2017).
    Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising.
    IEEE Transactions on Image Processing, 26(7), 3142-3155.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DnCNN(nn.Module):
    """Deep Residual CNN untuk Image Denoising (default depth = 17 layer).

    Arsitektur:
        - Layer 1        : Conv(3x3, features) + ReLU
        - Layer 2..D-1   : Conv(3x3, features, bias=False) + BatchNorm2d + ReLU
        - Layer D        : Conv(3x3, out_channels) -> memprediksi residual noise R(y)

    Forward pass menerapkan residual learning:
        x_hat = y - R(y)
    sehingga output akhir langsung berupa citra hasil rekonstruksi (bersih).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_layers: int = 17,
        features: int = 64,
        kernel_size: int = 3,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 3:
            raise ValueError("num_layers harus >= 3.")

        padding = kernel_size // 2
        layers: list[nn.Module] = []

        # Layer 1: Conv + ReLU
        layers.append(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=features,
                kernel_size=kernel_size,
                padding=padding,
                bias=True,
            )
        )
        layers.append(nn.ReLU(inplace=True))

        # Layer 2 .. D-1: Conv + (BatchNorm opsional / fused) + ReLU
        for _ in range(num_layers - 2):
            layers.append(
                nn.Conv2d(
                    in_channels=features,
                    out_channels=features,
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=not use_bn,
                )
            )
            if use_bn:
                layers.append(nn.BatchNorm2d(features, eps=1e-4, momentum=0.1))
            layers.append(nn.ReLU(inplace=True))

        # Layer D: Conv -> estimasi peta residual noise R(y)
        layers.append(
            nn.Conv2d(
                in_channels=features,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=True,
            )
        )

        self.dncnn = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Inisialisasi bobot Kaiming Normal + small-init pada layer output residual."""
        conv_layers = [m for m in self.modules() if isinstance(m, nn.Conv2d)]
        for idx, m in enumerate(conv_layers):
            if idx == len(conv_layers) - 1:
                # Output residual layer dimulai dekat 0 agar x_hat awal ~= y (konvergensi cepat)
                nn.init.normal_(m.weight, mean=0.0, std=1e-3)
            else:
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def predict_noise(self, noisy_img: torch.Tensor) -> torch.Tensor:
        """Memprediksi komponen residual noise R(y) dari citra noisy y."""
        return self.dncnn(noisy_img)

    def forward(self, noisy_img: torch.Tensor) -> torch.Tensor:
        """Merekonstruksi citra bersih: x_hat = y - R(y)."""
        residual_noise = self.predict_noise(noisy_img)
        return noisy_img - residual_noise


def count_parameters(model: nn.Module) -> int:
    """Menghitung total parameter yang dapat dilatih pada model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = DnCNN(in_channels=3, out_channels=3, num_layers=17, features=64)
    dummy = torch.randn(1, 3, 128, 128)
    out = model(dummy)
    print(f"DnCNN(17-layer RGB) | Params: {count_parameters(model):,} | Output: {tuple(out.shape)}")
