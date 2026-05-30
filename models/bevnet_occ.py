"""
BEVNet with Occupancy Head — the full Tesla-style stack.

Runs BOTH the detection head (bounding boxes) AND the occupancy head
simultaneously, sharing the BEV backbone. This is how production systems
work: detections for tracking, occupancy for planning.

Usage:
    model = BEVNetOcc(grid_conf, occ_conf, image_size=(256, 704))

    # Single frame
    preds = model(imgs, rots, trans, intrins, post_rots, post_trans)
    det_preds = preds["det"]     # CenterPoint outputs
    occ_preds = preds["occ"]     # OccupancyHead outputs
"""

import torch
import torch.nn as nn

from models.backbone import EfficientNetBackbone
from models.lss import LiftSplat
from models.bev_encoder import BEVEncoder
from models.head import CenterPointHead, NUM_CLASSES
from models.occ_head import OccupancyHead, NUM_OCC_CLASSES


# ── Default configs ────────────────────────────────────────────────────────────

DEFAULT_GRID_CONF = {
    "xbound": [-51.2, 51.2, 0.8],
    "ybound": [-51.2, 51.2, 0.8],
    "zbound": [-10.0, 10.0, 20.0],   # flat BEV (1 bin)
    "dbound": [4.0, 45.0, 1.0],
}

DEFAULT_OCC_CONF = {
    "zbound": [-5.0, 3.0, 0.5],      # 16 Z bins, 0.5m each, -5m to +3m
    "num_z":  16,
    "voxel_channels": 64,
    "with_flow": True,
}


class BEVNetOcc(nn.Module):
    """
    Full BEVNet with detection + occupancy heads.

    Args:
        grid_conf:    BEV grid configuration (for LSS and detection)
        occ_conf:     Occupancy-specific config (Z levels, channels)
        image_size:   (H, W)
        bev_channels: channels in shared BEV feature space
        with_velocity: predict velocity in detection head (for NDS)
    """

    def __init__(
        self,
        grid_conf=None,
        occ_conf=None,
        image_size=(256, 704),
        bev_channels=64,
        with_velocity=True,
    ):
        super().__init__()
        grid_conf = grid_conf or DEFAULT_GRID_CONF
        occ_conf  = occ_conf  or DEFAULT_OCC_CONF
        self.grid_conf = grid_conf
        self.occ_conf  = occ_conf

        # ── Shared backbone ───────────────────────────────────────────
        self.backbone = EfficientNetBackbone(pretrained=True)
        img_ch = self.backbone.out_channels

        # ── Shared LSS + BEV encoder ──────────────────────────────────
        self.lss = LiftSplat(
            in_channels=img_ch,
            out_channels=bev_channels,
            grid_conf=grid_conf,
            image_size=image_size,
            downsample=16,
        )
        enc_channels = 256
        self.bev_encoder = BEVEncoder(bev_channels, enc_channels)

        # ── Detection head ────────────────────────────────────────────
        self.det_head = CenterPointHead(
            enc_channels, NUM_CLASSES, with_velocity=with_velocity
        )

        # ── Occupancy head ────────────────────────────────────────────
        self.occ_head = OccupancyHead(
            in_channels=enc_channels,
            num_occ_classes=NUM_OCC_CLASSES,
            num_z=occ_conf["num_z"],
            voxel_channels=occ_conf["voxel_channels"],
            with_flow=occ_conf["with_flow"],
        )

    def extract_img_feat(self, imgs):
        B, N, C, H, W = imgs.shape
        feats = self.backbone(imgs.view(B * N, C, H, W))
        return feats.view(B, N, *feats.shape[1:])

    def forward(self, imgs, rots, trans, intrins, post_rots, post_trans):
        """
        Returns:
            dict:
              "det": CenterPointHead outputs  (heatmap, offset, size, rot, ...)
              "occ": OccupancyHead outputs    (sem_occ, occ_prob, flow)
              "bev": raw BEV feature map      (for visualization)
        """
        img_feats = self.extract_img_feat(imgs)
        bev_raw   = self.lss(img_feats, rots, trans, intrins, post_rots, post_trans)
        bev       = self.bev_encoder(bev_raw)

        return {
            "det": self.det_head(bev),
            "occ": self.occ_head(bev),
            "bev": bev,
        }


# ── Combined loss ──────────────────────────────────────────────────────────────

def compute_combined_loss(preds, batch, device,
                          det_weight=1.0, occ_weight=1.0):
    """
    Combine detection + occupancy losses.

    Args:
        preds:  output of BEVNetOcc.forward()
        batch:  dataloader batch dict

    Returns:
        total_loss, loss_components (dict)
    """
    from models.head import focal_loss, reg_l1_loss
    from models.occ_head import combined_occ_loss

    # ── Detection loss ────────────────────────────────────────────────
    det = preds["det"]
    hm_tgt   = batch["heatmap_target"].to(device)
    reg_mask  = batch["reg_masks"].to(device).unsqueeze(1)
    reg_tgt   = batch["reg_targets"].to(device).permute(0, 3, 1, 2)

    loss_hm  = focal_loss(det["heatmap"], hm_tgt)
    loss_off = reg_l1_loss(det["offset"], reg_tgt[:, :2], reg_mask)
    loss_h   = reg_l1_loss(det["height"], reg_tgt[:, 2:3], reg_mask)
    loss_sz  = reg_l1_loss(det["size"],   reg_tgt[:, 3:6], reg_mask)
    loss_rot = reg_l1_loss(det["rot"],    reg_tgt[:, 6:8], reg_mask)
    det_loss = loss_hm + loss_off + loss_h + loss_sz + loss_rot

    # ── Occupancy loss ────────────────────────────────────────────────
    occ_total = torch.tensor(0.0, device=device)
    occ_comps = {}
    if "occ_sem_gt" in batch:
        sem_gt  = batch["occ_sem_gt"].to(device)
        flow_gt = batch.get("occ_flow_gt")
        if flow_gt is not None:
            flow_gt = flow_gt.to(device)
        occ_total, occ_comps = combined_occ_loss(preds["occ"], sem_gt, flow_gt)

    total = det_weight * det_loss + occ_weight * occ_total

    components = {
        "det_hm":  loss_hm.item(),
        "det_reg": (loss_off + loss_h + loss_sz + loss_rot).item(),
        **{f"occ_{k}": v for k, v in occ_comps.items()},
    }
    return total, components
