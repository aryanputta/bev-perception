"""
CenterPoint-style detection head for BEV 3D object detection.

Paper: "Center-based 3D Object Detection and Tracking"  Yin et al., CVPR 2021.

Predicts per-class heatmaps + regression offsets from the BEV feature map.
Decodes into 3D bounding boxes at inference time.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


NUSCENES_CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]

NUM_CLASSES = len(NUSCENES_CLASSES)


class ConvBnRelu(nn.Sequential):
    def __init__(self, in_c, out_c, k=3, p=1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class _Head(nn.Module):
    """Single prediction head (heatmap, offset, size, etc.)."""

    def __init__(self, in_channels, out_channels, num_conv=2):
        super().__init__()
        layers = []
        for _ in range(num_conv - 1):
            layers.append(ConvBnRelu(in_channels, in_channels))
        layers.append(nn.Conv2d(in_channels, out_channels, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CenterPointHead(nn.Module):
    """
    Predicts:
      heatmap : (B, num_classes, Y, X)   — Gaussian peak per object center
      offset  : (B, 2, Y, X)             — sub-voxel x/y refinement
      height  : (B, 1, Y, X)             — z center
      size    : (B, 3, Y, X)             — log(w, l, h)
      rot     : (B, 2, Y, X)             — sin(yaw), cos(yaw)
      vel     : (B, 2, Y, X)             — vx, vy (optional, for tracking)
    """

    def __init__(self, in_channels, num_classes=NUM_CLASSES, with_velocity=True):
        super().__init__()
        self.num_classes = num_classes
        self.with_velocity = with_velocity

        self.heatmap = _Head(in_channels, num_classes)
        self.offset  = _Head(in_channels, 2)
        self.height  = _Head(in_channels, 1)
        self.size    = _Head(in_channels, 3)
        self.rot     = _Head(in_channels, 2)
        if with_velocity:
            self.vel = _Head(in_channels, 2)

        self._init_weights()

    def _init_weights(self):
        # Focal-loss style heatmap bias initialisation
        nn.init.constant_(self.heatmap.net[-1].bias, -2.19)

    def forward(self, bev):
        out = {
            "heatmap": self.heatmap(bev).sigmoid(),
            "offset":  self.offset(bev),
            "height":  self.height(bev),
            "size":    self.size(bev),
            "rot":     self.rot(bev),
        }
        if self.with_velocity:
            out["vel"] = self.vel(bev)
        return out


# ──────────────────────────────────────────────
# Loss functions
# ──────────────────────────────────────────────

def gaussian_radius(det_size, min_overlap=0.7):
    """Compute the Gaussian radius for a box of given (height, width)."""
    h, w = det_size
    a1 = 1
    b1 = h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1 = (b1 - sq1) / (2 * a1)

    a2 = 4
    b2 = 2 * (h + w)
    c2 = (1 - min_overlap) * w * h
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2 = (b2 - sq2) / (2 * a2)

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3 = (b3 + sq3) / (2 * a3)

    return max(0, int(min(r1, r2, r3)))


def draw_gaussian(heatmap, center, radius, k=1):
    """Draw a 2D Gaussian onto heatmap in-place."""
    diameter = 2 * radius + 1
    sigma = diameter / 6
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=heatmap.device)
    gaussian = torch.exp(-x ** 2 / (2 * sigma ** 2))
    gaussian = torch.ger(gaussian, gaussian)
    gaussian /= gaussian.max()

    cx, cy = int(center[0]), int(center[1])
    H, W = heatmap.shape

    x0 = max(0, cx - radius)
    x1 = min(W, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(H, cy + radius + 1)

    gx0 = max(0, radius - cx)
    gx1 = gx0 + (x1 - x0)
    gy0 = max(0, radius - cy)
    gy1 = gy0 + (y1 - y0)

    heatmap[y0:y1, x0:x1] = torch.max(
        heatmap[y0:y1, x0:x1],
        k * gaussian[gy0:gy1, gx0:gx1]
    )
    return heatmap


def focal_loss(pred, target, alpha=2, beta=4):
    """Modified focal loss for heatmap regression (CornerNet formulation)."""
    pos_mask = (target == 1).float()
    neg_mask = (target < 1).float()

    pos_loss = -((1 - pred) ** alpha) * torch.log(pred.clamp(min=1e-6)) * pos_mask
    neg_loss = -(((1 - target) ** beta) * (pred ** alpha)
                 * torch.log((1 - pred).clamp(min=1e-6)) * neg_mask)

    num_pos = pos_mask.sum().clamp(min=1)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def reg_l1_loss(pred, target, mask):
    """L1 regression loss over valid (positive) positions."""
    loss = F.l1_loss(pred * mask, target * mask, reduction="sum")
    return loss / (mask.sum().clamp(min=1))


# ──────────────────────────────────────────────
# Decoding
# ──────────────────────────────────────────────

def topk_heatmap(heatmap, k=500):
    """Extract top-k peaks from a (B, C, H, W) heatmap via max-pool NMS."""
    # 3x3 max-pool suppresses non-maxima
    pad = nn.functional.max_pool2d(heatmap, 3, stride=1, padding=1)
    heatmap = heatmap * (heatmap == pad).float()

    B, C, H, W = heatmap.shape
    flat = heatmap.view(B, -1)
    scores, flat_idx = flat.topk(k, dim=-1)

    cls_ids = flat_idx // (H * W)
    spatial = flat_idx % (H * W)
    ys = (spatial // W).float()
    xs = (spatial % W).float()
    return scores, cls_ids, ys, xs


def decode_detections(preds, grid_conf, k=500, score_thresh=0.1):
    """
    Decode raw head outputs into lists of boxes per batch element.

    Returns list of dicts with keys: boxes (N,7), scores (N,), labels (N,)
    """
    xbound = grid_conf["xbound"]
    ybound = grid_conf["ybound"]
    dx = (xbound[1] - xbound[0]) / preds["heatmap"].shape[-1]
    dy = (ybound[1] - ybound[0]) / preds["heatmap"].shape[-2]
    x0 = xbound[0] + dx / 2
    y0 = ybound[0] + dy / 2

    heatmap = preds["heatmap"]
    scores, cls_ids, ys, xs = topk_heatmap(heatmap, k=k)

    B = heatmap.shape[0]
    results = []
    for b in range(B):
        sc = scores[b]                          # (k,)
        cl = cls_ids[b]
        yi = ys[b].long()
        xi = xs[b].long()

        # Gather regression values at peak locations
        off = preds["offset"][b, :, yi, xi].T  # (k, 2)
        h   = preds["height"][b, 0, yi, xi]    # (k,)
        sz  = preds["size"][b, :, yi, xi].T     # (k, 3)
        rot = preds["rot"][b, :, yi, xi].T      # (k, 2)

        cx = (xs[b] + off[:, 0]) * dx + x0
        cy = (ys[b] + off[:, 1]) * dy + y0
        cz = h
        w  = sz[:, 0].exp()
        l  = sz[:, 1].exp()
        hh = sz[:, 2].exp()
        yaw = torch.atan2(rot[:, 0], rot[:, 1])

        boxes = torch.stack([cx, cy, cz, w, l, hh, yaw], dim=-1)   # (k, 7)

        keep = sc > score_thresh
        results.append({
            "boxes":  boxes[keep].detach().cpu().numpy(),
            "scores": sc[keep].detach().cpu().numpy(),
            "labels": cl[keep].detach().cpu().numpy(),
        })
    return results
