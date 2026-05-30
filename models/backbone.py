"""
Image backbone: EfficientNet-B0 via timm, with FPN neck.
Outputs multi-scale features; we use the final stride-16 feature map.
"""

import torch
import torch.nn as nn

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet-B0 encoder. Returns feature maps at stride 16 (C4).
    out_channels: 112 for B0 at stage 4.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        assert HAS_TIMM, "pip install timm"
        self.net = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            features_only=True,
            out_indices=(3,),       # stride-16 feature map
        )
        self.out_channels = self.net.feature_info.channels()[-1]   # 112

    def forward(self, x):
        # x: (B*N, 3, H, W)
        feats = self.net(x)
        return feats[-1]            # (B*N, 112, H/16, W/16)


class ResNetBackbone(nn.Module):
    """
    ResNet-50 via torchvision, output from layer3 (stride 16, C=1024).
    Lighter alternative: use layer2 for stride 8, C=512.
    """

    def __init__(self, pretrained=True, layer="layer3"):
        super().__init__()
        import torchvision.models as M
        weights = M.ResNet50_Weights.DEFAULT if pretrained else None
        r = M.resnet50(weights=weights)

        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1 = r.layer1
        self.layer2 = r.layer2
        self.layer3 = r.layer3

        channel_map = {"layer2": 512, "layer3": 1024}
        self.out_channels = channel_map[layer]
        self._use_layer = layer

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        if self._use_layer == "layer3":
            x = self.layer3(x)
        return x
