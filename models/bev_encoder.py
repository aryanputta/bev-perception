"""
BEV feature encoder: refines the voxel-pooled BEV map with a small ResNet.
Compresses spatial redundancy and increases receptive field.
"""

import torch
import torch.nn as nn


class ConvBnRelu(nn.Sequential):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBnRelu(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.conv(x))


class BEVEncoder(nn.Module):
    """
    3-block ResNet that refines the BEV feature map.

    Args:
        in_channels:  C*Z from LiftSplat output
        out_channels: target BEV feature channels
    """

    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        self.net = nn.Sequential(
            ConvBnRelu(in_channels, out_channels, k=3, s=1, p=1),
            ResBlock(out_channels),
            ResBlock(out_channels),
            ResBlock(out_channels),
        )

    def forward(self, x):
        return self.net(x)
