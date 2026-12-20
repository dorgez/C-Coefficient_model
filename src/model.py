"""U-Net for semantic segmentation, written in plain PyTorch.

Ronneberger et al. 2015, with two common changes: padded convolutions (output size =
input size) and batch normalisation after every convolution.

Shape walk-through for a 512x512 RGB crop, base width 32:
  encoder   3 -> 32 (512) -> 64 (256) -> 128 (128) -> 256 (64) -> bottleneck 512 (32)
  decoder   512 -> 256 (64) -> 128 (128) -> 64 (256) -> 32 (512) -> 1x1 conv -> 6 classes
Each decoder step upsamples x2 and concatenates the encoder feature map of the same size
(the skip connection), which brings back the fine detail lost by pooling: thin roads and
roof edges depend on it.
Input height and width must be divisible by 16 (four poolings).
"""
import torch
from torch import nn


class DoubleConv(nn.Module):
    """(3x3 conv -> BatchNorm -> ReLU) twice. Keeps H and W."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),  # BN has its own bias
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Halve H and W with 2x2 max pooling, then DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Double H and W with a transposed conv, concatenate the skip, then DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + out_ch, out_ch)  # upsampled + skip channels

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 6, base: int = 32):
        super().__init__()
        w = [base, base * 2, base * 4, base * 8, base * 16]  # 32, 64, 128, 256, 512
        self.inc = DoubleConv(in_channels, w[0])
        self.down1 = Down(w[0], w[1])
        self.down2 = Down(w[1], w[2])
        self.down3 = Down(w[2], w[3])
        self.down4 = Down(w[3], w[4])  # bottleneck
        self.up1 = Up(w[4], w[3])
        self.up2 = Up(w[3], w[2])
        self.up3 = Up(w[2], w[1])
        self.up4 = Up(w[1], w[0])
        self.head = nn.Conv2d(w[0], num_classes, kernel_size=1)  # per-pixel class scores

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)     # full resolution
        x2 = self.down1(x1)  # 1/2
        x3 = self.down2(x2)  # 1/4
        x4 = self.down3(x3)  # 1/8
        x5 = self.down4(x4)  # 1/16
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.head(x)  # (N, num_classes, H, W) logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = UNet()
    out = net(torch.randn(2, 3, 512, 512))
    print(f"output {tuple(out.shape)}, parameters {count_parameters(net):,}")
