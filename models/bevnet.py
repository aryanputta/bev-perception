"""
BEVNet: full camera-only 3D detection pipeline.

Architecture:
  Images (B, N, 3, H, W)
      → EfficientNet backbone
      → Lift-Splat-Shoot  →  BEV feature map (B, C, Y, X)
      → BEV encoder (ResNet)
      → CenterPoint head  →  heatmap + regression predictions
"""

import torch
import torch.nn as nn

from models.backbone import EfficientNetBackbone, ResNetBackbone
from models.lss import LiftSplat
from models.bev_encoder import BEVEncoder
from models.head import CenterPointHead, NUM_CLASSES


class BEVNet(nn.Module):
    """
    Args:
        grid_conf:      dict — xbound/ybound/zbound/dbound
        image_size:     (H, W) of input images (before backbone)
        bev_channels:   channels in the BEV feature space
        backbone:       "efficientnet" | "resnet50"
        num_classes:    number of detection classes
        with_velocity:  predict velocity vectors (needed for nuScenes NDS)
    """

    def __init__(
        self,
        grid_conf,
        image_size=(256, 704),
        bev_channels=64,
        backbone="efficientnet",
        num_classes=NUM_CLASSES,
        with_velocity=True,
    ):
        super().__init__()
        self.grid_conf = grid_conf

        # ── Backbone ──────────────────────────────────────────────────
        if backbone == "efficientnet":
            self.backbone = EfficientNetBackbone(pretrained=True)
            downsample = 16
        else:
            self.backbone = ResNetBackbone(pretrained=True, layer="layer3")
            downsample = 16

        img_channels = self.backbone.out_channels

        # ── Lift-Splat ────────────────────────────────────────────────
        self.lss = LiftSplat(
            in_channels=img_channels,
            out_channels=bev_channels,
            grid_conf=grid_conf,
            image_size=image_size,
            downsample=downsample,
        )

        # Z-collapsed BEV: C * Z_bins channels
        Z = 1  # flat BEV (zbound has single bin)
        lss_out_ch = bev_channels * Z

        # ── BEV encoder ───────────────────────────────────────────────
        enc_channels = 256
        self.bev_encoder = BEVEncoder(lss_out_ch, enc_channels)

        # ── Detection head ────────────────────────────────────────────
        self.head = CenterPointHead(enc_channels, num_classes, with_velocity)

    def extract_img_feat(self, imgs):
        """Run backbone on all cameras at once."""
        B, N, C, H, W = imgs.shape
        x = imgs.view(B * N, C, H, W)
        feats = self.backbone(x)                            # (B*N, C_back, fH, fW)
        _, C_back, fH, fW = feats.shape
        feats = feats.view(B, N, C_back, fH, fW)
        return feats

    def forward(self, imgs, rots, trans, intrins, post_rots, post_trans):
        """
        Args:
            imgs:       (B, N, 3, H, W)
            rots:       (B, N, 3, 3)  cam→ego rotation
            trans:      (B, N, 3)     cam→ego translation
            intrins:    (B, N, 3, 3)
            post_rots:  (B, N, 3, 3)  image augmentation rotation
            post_trans: (B, N, 3)     image augmentation translation

        Returns:
            dict of head predictions
        """
        img_feats = self.extract_img_feat(imgs)             # (B, N, C, fH, fW)
        bev = self.lss(img_feats, rots, trans, intrins, post_rots, post_trans)
        bev = self.bev_encoder(bev)
        return self.head(bev)
