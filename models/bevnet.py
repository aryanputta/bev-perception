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
        temporal:       use TemporalBEVEncoder (ConvGRU memory across frames)
    """

    def __init__(
        self,
        grid_conf,
        image_size=(256, 704),
        bev_channels=64,
        backbone="efficientnet",
        num_classes=NUM_CLASSES,
        with_velocity=True,
        temporal=False,
    ):
        super().__init__()
        self.grid_conf = grid_conf
        self.temporal  = temporal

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
        if temporal:
            from models.temporal import TemporalBEVEncoder
            xb = (grid_conf["xbound"][0], grid_conf["xbound"][1], grid_conf["xbound"][2])
            yb = (grid_conf["ybound"][0], grid_conf["ybound"][1], grid_conf["ybound"][2])
            self.bev_encoder = TemporalBEVEncoder(
                lss_out_ch, enc_channels, bev_h=128, bev_w=128,
                xbound=xb, ybound=yb,
            )
        else:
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

    def reset_memory(self):
        """Reset temporal GRU hidden state — call at the start of each new scene."""
        if self.temporal and hasattr(self.bev_encoder, "reset_memory"):
            self.bev_encoder.reset_memory()

    def forward(self, imgs, rots, trans, intrins, post_rots, post_trans,
                delta_x=None, delta_y=None, delta_yaw=None):
        """
        Args:
            imgs:       (B, N, 3, H, W)
            rots:       (B, N, 3, 3)  cam→ego rotation
            trans:      (B, N, 3)     cam→ego translation
            intrins:    (B, N, 3, 3)
            post_rots:  (B, N, 3, 3)  image augmentation rotation
            post_trans: (B, N, 3)     image augmentation translation
            delta_x/y/yaw: (B,) ego motion (optional, used when temporal=True)

        Returns:
            dict of head predictions
        """
        img_feats = self.extract_img_feat(imgs)             # (B, N, C, fH, fW)
        bev = self.lss(img_feats, rots, trans, intrins, post_rots, post_trans)
        if self.temporal:
            bev = self.bev_encoder(bev, delta_x, delta_y, delta_yaw)
        else:
            bev = self.bev_encoder(bev)
        return self.head(bev)
