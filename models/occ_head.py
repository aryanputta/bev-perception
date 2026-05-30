"""
3D Semantic Occupancy Prediction Head — Tesla AI Day 2022 architecture.

Tesla calls this their "Occupancy Network." It replaces object detection
bounding boxes with a dense 3D voxel grid where every voxel knows:
  1. Is it occupied?
  2. What class occupies it? (car, ped, cyclist, free, unknown...)
  3. How fast is it moving? (occupancy flow)

Why this matters:
  - Handles ANY shape (not just box-shaped objects)
  - Represents deformable objects (pedestrian mid-crouch)
  - Enables generalization to novel object types
  - Directly feeds into neural planners (no box → planner conversion)

Architecture:
  BEV feat (B, C, Y, X)
    → Z-Lifter: expand to (B, C_z, Z, Y, X)    [learned cross-attention over Z]
    → 3D Decoder: sparse-style 3D convolutions
    → Semantic head: (B, num_cls, Z, Y, X)
    → Flow head:     (B, 2,       Z, Y, X)      [vx, vy per voxel]

Reference: Tesla AI Day 2022, BEVDet-Occ, TPVFormer, MonoScene
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ────────────────────────────────────────────────────────────────────
# Occupancy classes (nuScenes + free + unknown)
# ────────────────────────────────────────────────────────────────────

OCC_CLASSES = [
    "free",                  # 0  — empty space
    "car",                   # 1
    "truck",                 # 2
    "construction_vehicle",  # 3
    "bus",                   # 4
    "trailer",               # 5
    "barrier",               # 6
    "motorcycle",            # 7
    "bicycle",               # 8
    "pedestrian",            # 9
    "traffic_cone",          # 10
    "unknown",               # 11 — occupied but outside annotation range
]
NUM_OCC_CLASSES = len(OCC_CLASSES)

# Map nuScenes detection class idx → occupancy class idx
DET_TO_OCC = {i: i + 1 for i in range(10)}   # det[0]=car → occ[1]=car


# ────────────────────────────────────────────────────────────────────
# Z-Lifter: BEV (2D) → 3D voxel features
# ────────────────────────────────────────────────────────────────────

class ZLifter(nn.Module):
    """
    Lifts a 2D BEV feature map to 3D voxel features.

    Each Z-slice gets a learned embedding that modulates the BEV features,
    producing spatially-aware Z variation without needing 3D inputs.

    This is conceptually similar to positional encoding in transformers,
    but for the vertical (Z) axis.

    Args:
        in_channels:  BEV feature channels (from BEV encoder)
        out_channels: 3D voxel feature channels
        num_z:        number of Z bins
    """

    def __init__(self, in_channels, out_channels, num_z):
        super().__init__()
        self.num_z = num_z
        self.out_channels = out_channels

        # Learned Z-slice embeddings — one per height level
        self.z_embed = nn.Embedding(num_z, in_channels)

        # Project BEV + Z-embedding to voxel features
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, bev):
        """
        Args:
            bev: (B, C, H, W) BEV feature map

        Returns:
            voxel: (B, C_out, Z, H, W) 3D voxel features
        """
        B, C, H, W = bev.shape
        slices = []
        for z_idx in range(self.num_z):
            z_emb = self.z_embed(
                torch.tensor(z_idx, device=bev.device)
            )  # (C,)
            z_emb = z_emb.view(1, C, 1, 1).expand(B, -1, H, W)
            z_feat = self.proj(torch.cat([bev, z_emb], dim=1))   # (B, C_out, H, W)
            slices.append(z_feat)
        return torch.stack(slices, dim=2)    # (B, C_out, Z, H, W)


# ────────────────────────────────────────────────────────────────────
# 3D Decoder
# ────────────────────────────────────────────────────────────────────

class Conv3dBnRelu(nn.Sequential):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__(
            nn.Conv3d(in_c, out_c, k, stride=s, padding=p, bias=False),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )


class ResBlock3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            Conv3dBnRelu(channels, channels),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.conv(x))


class OccDecoder3D(nn.Module):
    """
    Lightweight 3D CNN that refines voxel features.
    Keeps small kernel (3×3×3) and few layers for memory efficiency.
    """
    def __init__(self, channels, num_blocks=2):
        super().__init__()
        layers = [Conv3dBnRelu(channels, channels)]
        for _ in range(num_blocks):
            layers.append(ResBlock3D(channels))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ────────────────────────────────────────────────────────────────────
# Occupancy Flow Head
# ────────────────────────────────────────────────────────────────────

class OccFlowHead(nn.Module):
    """
    Predicts per-voxel velocity (vx, vy) for occupied voxels.
    This enables the network to implicitly track objects over time
    without explicit association — Tesla's "occupancy flow."
    """
    def __init__(self, in_channels):
        super().__init__()
        self.net = nn.Sequential(
            Conv3dBnRelu(in_channels, in_channels // 2, k=1, p=0),
            nn.Conv3d(in_channels // 2, 2, 1),   # vx, vy
        )

    def forward(self, x):
        return self.net(x)   # (B, 2, Z, H, W)


# ────────────────────────────────────────────────────────────────────
# Full Occupancy Head
# ────────────────────────────────────────────────────────────────────

class OccupancyHead(nn.Module):
    """
    Full 3D semantic occupancy prediction head.

    Args:
        in_channels:     BEV encoder output channels
        num_occ_classes: number of semantic classes incl. free space
        num_z:           number of Z bins (height levels)
        voxel_channels:  3D feature channels (keep small for memory)
        with_flow:       also predict per-voxel velocity
    """

    def __init__(
        self,
        in_channels=256,
        num_occ_classes=NUM_OCC_CLASSES,
        num_z=16,
        voxel_channels=64,
        with_flow=True,
    ):
        super().__init__()
        self.num_z   = num_z
        self.with_flow = with_flow

        # 2D → 3D
        self.z_lifter  = ZLifter(in_channels, voxel_channels, num_z)
        self.decoder   = OccDecoder3D(voxel_channels, num_blocks=2)

        # Semantic occupancy head
        self.sem_head = nn.Conv3d(voxel_channels, num_occ_classes, 1)

        # Occupancy flow head (only for dynamic classes)
        if with_flow:
            self.flow_head = OccFlowHead(voxel_channels)

        self._init_weights()

    def _init_weights(self):
        # Init free-space logit higher — most voxels are free
        nn.init.constant_(self.sem_head.bias[0], 2.0)    # free space
        nn.init.constant_(self.sem_head.bias[1:], -2.0)  # occupied classes

    def forward(self, bev_feat):
        """
        Args:
            bev_feat: (B, C, H, W) BEV feature map from encoder

        Returns:
            dict with:
              'sem_occ':  (B, num_occ_classes, Z, H, W) logits
              'occ_prob': (B, Z, H, W) binary occupancy probability
              'flow':     (B, 2, Z, H, W) vx/vy per voxel (if with_flow)
        """
        voxel = self.z_lifter(bev_feat)        # (B, C_v, Z, H, W)
        voxel = self.decoder(voxel)            # (B, C_v, Z, H, W)

        sem_logits = self.sem_head(voxel)      # (B, num_cls, Z, H, W)

        # Binary occupancy = P(any non-free class)
        sem_prob = sem_logits.softmax(dim=1)   # (B, num_cls, Z, H, W)
        occ_prob = 1.0 - sem_prob[:, 0]       # (B, Z, H, W)

        out = {"sem_occ": sem_logits, "occ_prob": occ_prob}

        if self.with_flow:
            out["flow"] = self.flow_head(voxel)

        return out


# ────────────────────────────────────────────────────────────────────
# Losses
# ────────────────────────────────────────────────────────────────────

def occ_semantic_loss(pred_logits, target, free_weight=0.1):
    """
    Cross-entropy loss for semantic occupancy.
    Down-weights free-space voxels since they dominate the volume.

    Args:
        pred_logits: (B, num_cls, Z, H, W)
        target:      (B, Z, H, W)  integer class labels (0=free)
        free_weight: weight for free-space class in CE

    Returns:
        scalar loss
    """
    B, C, Z, H, W = pred_logits.shape
    weights = torch.ones(C, device=pred_logits.device)
    weights[0] = free_weight   # heavily down-weight free space

    pred = pred_logits.permute(0, 2, 3, 4, 1).reshape(-1, C)   # (B*Z*H*W, C)
    tgt  = target.reshape(-1).long()                             # (B*Z*H*W,)

    return F.cross_entropy(pred, tgt, weight=weights, ignore_index=-1)


def occ_flow_loss(pred_flow, gt_flow, occ_mask):
    """
    L1 flow loss, only on actually-occupied voxels.

    Args:
        pred_flow: (B, 2, Z, H, W)
        gt_flow:   (B, 2, Z, H, W)
        occ_mask:  (B, Z, H, W) bool — True where occupied
    """
    mask = occ_mask.unsqueeze(1).expand_as(pred_flow)
    if mask.sum() == 0:
        return pred_flow.sum() * 0.0
    return F.l1_loss(pred_flow[mask], gt_flow[mask])


def occ_lovasz_loss(pred_logits, target):
    """
    Lovász-Softmax loss — directly optimizes mean IoU over voxels.
    Much better than plain CE for class-imbalanced occupancy grids.

    Simplified scalar version (full Lovász needs sorted classes).
    Uses the surrogate from Berman et al. 2018.
    """
    B, C, Z, H, W = pred_logits.shape
    pred = pred_logits.softmax(dim=1)
    pred = pred.permute(0, 2, 3, 4, 1).reshape(-1, C)   # (N, C)
    tgt  = target.reshape(-1).long()                      # (N,)

    valid = tgt >= 0
    pred, tgt = pred[valid], tgt[valid]
    if tgt.numel() == 0:
        return pred.sum() * 0.0

    # One-hot target
    tgt_oh = torch.zeros_like(pred)
    tgt_oh.scatter_(1, tgt.unsqueeze(1), 1)

    errors = (tgt_oh - pred).abs()                        # (N, C)
    # Sort errors for Lovász extension
    errors_sorted, perm = errors.sort(0, descending=True)
    tgt_sorted = tgt_oh[perm]

    inter = (1 - errors_sorted) * tgt_sorted
    union = errors_sorted + tgt_sorted - inter
    iou   = inter.sum(0) / union.sum(0).clamp(min=1e-6)
    return 1 - iou.mean()


def combined_occ_loss(pred, target_sem, target_flow=None,
                      lambda_lovasz=0.5, lambda_flow=0.5):
    """
    Full occupancy loss: CE + Lovász + Flow.

    Args:
        pred:         dict from OccupancyHead.forward()
        target_sem:   (B, Z, H, W) integer class labels
        target_flow:  (B, 2, Z, H, W) or None
    """
    logits = pred["sem_occ"]

    loss_ce = occ_semantic_loss(logits, target_sem)
    loss_lv = occ_lovasz_loss(logits, target_sem)
    total   = loss_ce + lambda_lovasz * loss_lv

    flow_loss = torch.tensor(0.0, device=logits.device)
    if target_flow is not None and "flow" in pred:
        occ_mask = (target_sem > 0)   # occupied = non-free
        flow_loss = occ_flow_loss(pred["flow"], target_flow, occ_mask)
        total = total + lambda_flow * flow_loss

    return total, {
        "occ_ce":     loss_ce.item(),
        "occ_lovasz": loss_lv.item(),
        "occ_flow":   flow_loss.item(),
    }
