"""
BEVNet v2 — stronger model for the next training run.

Upgrades over v1:
  1. Temporal BEV fusion (ConvGRU over consecutive frames)
  2. BEVDepth-style depth supervision (uses LiDAR projected to image plane)
  3. Velocity head enabled (needed for nuScenes NDS score)
  4. Larger backbone option (EfficientNet-B3, 2× more capacity than B0)
  5. Larger BEV channels (128 vs 64)

Expected NDS improvement: ~+8–12 NDS points over v1 on nuScenes mini.
(BEVDet: ~30 NDS, BEVDet4D with temporal: ~45 NDS on full trainval)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.lss import LiftSplat
from models.temporal import TemporalBEVEncoder
from models.head import CenterPointHead, NUM_CLASSES

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


class EfficientNetB3(nn.Module):
    """EfficientNet-B3 — 2× capacity of B0, stride-16 features."""
    def __init__(self, pretrained=True):
        super().__init__()
        assert HAS_TIMM
        self.net = timm.create_model(
            "efficientnet_b3",
            pretrained=pretrained,
            features_only=True,
            out_indices=(3,),
        )
        self.out_channels = self.net.feature_info.channels()[-1]  # 136

    def forward(self, x):
        return self.net(x)[-1]


class DepthSupervisionHead(nn.Module):
    """
    Auxiliary head: supervise the LiftSplat depth distribution with
    projected LiDAR points.

    Loss = BinaryCrossEntropy between predicted depth prob at each
    LiDAR-occupied bin and a one-hot target.

    This is the key contribution of BEVDepth (Li et al., AAAI 2023).
    """

    def forward(self, depth_logits, lidar_depth_targets):
        """
        Args:
            depth_logits:       (B*N, D, fH, fW) raw logits from DepthNet
            lidar_depth_targets:(B*N, D, fH, fW) one-hot from LiDAR projection
                                 — 1.0 at the depth bin where a LiDAR point fell

        Returns:
            scalar loss
        """
        valid = lidar_depth_targets.sum(dim=1) > 0   # pixels with LiDAR hits
        if valid.sum() == 0:
            return depth_logits.sum() * 0.0

        log_prob = F.log_softmax(depth_logits, dim=1)   # (B*N, D, fH, fW)
        loss = -(lidar_depth_targets * log_prob).sum(dim=1)  # (B*N, fH, fW)
        return loss[valid].mean()


class BEVNetV2(nn.Module):
    """
    Stronger BEVNet with temporal memory and depth supervision.

    For inference: call reset_memory() at the start of each new scene,
    then call forward() sequentially for each timestep.

    Args:
        grid_conf:      as before
        image_size:     (H, W)
        bev_channels:   128 recommended (vs 64 in v1)
        use_temporal:   enable ConvGRU temporal fusion
        with_depth_sup: enable LiDAR depth supervision loss
    """

    def __init__(
        self,
        grid_conf,
        image_size=(256, 704),
        bev_channels=128,
        use_temporal=True,
        with_depth_sup=True,
        num_classes=NUM_CLASSES,
    ):
        super().__init__()
        self.grid_conf     = grid_conf
        self.use_temporal  = use_temporal
        self.with_depth_sup = with_depth_sup

        # ── Backbone (B3 > B0) ────────────────────────────────────────
        self.backbone = EfficientNetB3(pretrained=True)
        img_ch = self.backbone.out_channels   # 136

        # ── Lift-Splat ────────────────────────────────────────────────
        self.lss = LiftSplat(
            in_channels=img_ch,
            out_channels=bev_channels,
            grid_conf=grid_conf,
            image_size=image_size,
            downsample=16,
        )
        lss_out_ch = bev_channels   # Z=1, so C*Z = C

        xb, yb = grid_conf["xbound"], grid_conf["ybound"]
        bev_h = int((xb[1] - xb[0]) / xb[2])
        bev_w = int((yb[1] - yb[0]) / yb[2])

        # ── BEV encoder — temporal or static ─────────────────────────
        enc_ch = 256
        if use_temporal:
            self.bev_encoder = TemporalBEVEncoder(
                lss_out_ch, enc_ch, bev_h, bev_w,
                xbound=tuple(xb), ybound=tuple(yb),
            )
        else:
            from models.bev_encoder import BEVEncoder
            self.bev_encoder = BEVEncoder(lss_out_ch, enc_ch)

        # ── Detection head (velocity enabled for NDS) ─────────────────
        self.head = CenterPointHead(enc_ch, num_classes, with_velocity=True)

        # ── Auxiliary depth head ───────────────────────────────────────
        if with_depth_sup:
            self.depth_sup = DepthSupervisionHead()

    def reset_memory(self):
        if self.use_temporal and hasattr(self.bev_encoder, "reset_memory"):
            self.bev_encoder.reset_memory()

    def extract_img_feat(self, imgs):
        B, N, C, H, W = imgs.shape
        feats = self.backbone(imgs.view(B * N, C, H, W))
        return feats.view(B, N, *feats.shape[1:])

    def forward(self, imgs, rots, trans, intrins, post_rots, post_trans,
                delta_x=None, delta_y=None, delta_yaw=None,
                lidar_depth=None):
        """
        Args:
            imgs/rots/trans/intrins/post_rots/post_trans: as before
            delta_x/y/yaw: (B,) ego motion since last frame (for temporal)
            lidar_depth:   (B*N, D, fH, fW) LiDAR depth targets (optional)

        Returns:
            preds: dict of head outputs
            depth_loss: scalar (0 if not using depth supervision)
        """
        img_feats = self.extract_img_feat(imgs)
        bev_raw   = self.lss(img_feats, rots, trans, intrins, post_rots, post_trans)

        if self.use_temporal:
            bev = self.bev_encoder(bev_raw, delta_x, delta_y, delta_yaw)
        else:
            bev = self.bev_encoder(bev_raw)

        preds = self.head(bev)

        depth_loss = torch.tensor(0.0, device=imgs.device)
        if self.with_depth_sup and lidar_depth is not None:
            # Access depth logits from LSS DepthNet
            B, N = imgs.shape[:2]
            x = img_feats.view(B * N, *img_feats.shape[2:])
            depth_logits, _ = self.lss.depth_net(x)
            depth_loss = self.depth_sup(depth_logits, lidar_depth)

        return preds, depth_loss
