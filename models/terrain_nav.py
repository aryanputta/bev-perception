"""
Terrain Relative Navigation (TRN) — SpaceX-style visual landing guidance.

TRN is the core technology behind:
  - Falcon 9 booster recovery (visual drone-ship identification)
  - Starship landing (camera-to-terrain map matching)
  - NASA ALHAT (Autonomous Landing Hazard Avoidance Technology)
  - Mars landing (Perseverance terrain-relative navigation)

How it works:
  1. Downward-facing camera captures terrain during descent
  2. Features extracted from current frame match against a pre-stored terrain map
  3. Cross-correlation gives position fix (lat/lon) relative to landing pad
  4. Fused with IMU + GPS to get precise landing position estimate

Architecture here adapts the LSS BEV projection:
  - Instead of 6 side cameras → BEV, we have 1 downward camera → terrain grid
  - Instead of detecting cars, we detect landing hazards (rocks, slopes, craters)
  - Cross-correlation replaces scatter; the map is pre-loaded not predicted
  - Outputs: (dx, dy) position correction + hazard_map (safe landing zones)

This is directly applicable to:
  - SpaceX Starship landing vision
  - NVIDIA DRIVE for low-speed precision parking
  - Mars/Moon rovers (terrain mapping)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


# ── Terrain feature extractor ────────────────────────────────────────────────

class TerrainFeatureNet(nn.Module):
    """
    Lightweight CNN to extract terrain-discriminative features from a
    downward-facing camera image.

    Architecture: MobileNet-style depthwise separable convs (fast on embedded).
    Outputs a C-channel feature map at 1/8 resolution.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()

        def dw_block(c_in, c_out, stride=1):
            return nn.Sequential(
                nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in, bias=False),
                nn.BatchNorm2d(c_in),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_in, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.layers = nn.Sequential(
            dw_block(32, 64,  stride=2),
            dw_block(64, 64,  stride=1),
            dw_block(64, out_channels, stride=2),
            dw_block(out_channels, out_channels, stride=1),
        )
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(self.stem(x))


# ── Map feature encoder ──────────────────────────────────────────────────────

class TerrainMapEncoder(nn.Module):
    """
    Encodes a pre-stored overhead terrain map (satellite/LiDAR DEM rendered
    as RGB) into the same feature space as TerrainFeatureNet, so cross-
    correlation can find the position match.

    In production (SpaceX Starship):
      - Map is pre-loaded before launch from high-res satellite imagery
      - During descent, sliding window correlation finds current position
      - Resolution: ~0.5m/px for final 1km of descent
    """

    def __init__(self, out_channels: int = 64):
        super().__init__()
        self.encoder = TerrainFeatureNet(in_channels=3, out_channels=out_channels)

    def forward(self, terrain_map: torch.Tensor) -> torch.Tensor:
        return self.encoder(terrain_map)


# ── Differentiable cross-correlation for position matching ──────────────────

def normalized_cross_correlation(
    query: torch.Tensor,   # (B, C, qH, qW) — current camera features
    template: torch.Tensor  # (B, C, mH, mW) — map features (mH >= qH)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute NCC between query and sliding windows of the template map.

    Returns:
        corr_map: (B, 1, dH, dW) — correlation score at each offset
        (dy, dx): estimated position offset from map center, in feature pixels
    """
    B, C, qH, qW = query.shape
    _, _, mH, mW = template.shape

    # L2-normalize both for NCC
    q = F.normalize(query.reshape(B, C, -1), dim=1).reshape(B, C, qH, qW)

    corr_maps = []
    for b in range(B):
        # Use query as conv kernel sliding over template
        t = template[b:b+1]   # (1, C, mH, mW)
        k = q[b:b+1]          # (1, C, qH, qW)  → conv kernel

        # Reshape kernel to (1, C*qH*qW, 1, 1) — not standard, so use unfold
        # Simpler: use F.conv2d with the query as the kernel
        k_flat = k.reshape(1, C * qH * qW, 1, 1)   # won't work for sliding window

        # Proper sliding-window NCC via unfold
        t_unfold = F.unfold(t, kernel_size=(qH, qW))  # (1, C*qH*qW, L)
        t_norm   = F.normalize(t_unfold, dim=1)        # (1, C*qH*qW, L)
        q_flat   = k.reshape(1, -1, 1)                  # (1, C*qH*qW, 1)

        corr = (t_norm * q_flat).sum(1)               # (1, L)
        dH   = mH - qH + 1
        dW   = mW - qW + 1
        corr = corr.reshape(1, 1, dH, dW)
        corr_maps.append(corr)

    corr_map = torch.cat(corr_maps, dim=0)   # (B, 1, dH, dW)

    # Find peak location (soft-argmax for differentiability)
    flat     = corr_map.reshape(B, -1)
    weights  = F.softmax(flat * 10.0, dim=-1).reshape(B, 1, dH, dW)

    ys = torch.linspace(-1, 1, dH, device=corr_map.device)
    xs = torch.linspace(-1, 1, dW, device=corr_map.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    dy = (weights * grid_y).sum(dim=[2, 3])   # (B, 1)
    dx = (weights * grid_x).sum(dim=[2, 3])   # (B, 1)

    return corr_map, torch.cat([dy, dx], dim=-1)   # position offset in [-1,1]


# ── Hazard detection head ────────────────────────────────────────────────────

class LandingHazardHead(nn.Module):
    """
    Classifies each BEV grid cell as safe/hazardous for landing.

    Hazard classes:
      0 = safe flat terrain
      1 = slope > 5 degrees
      2 = rock / boulder
      3 = crater / depression
      4 = unknown / occluded

    Used by Starship landing guidance to select the safest touchdown point.
    """
    NUM_CLASSES = 5

    def __init__(self, in_channels: int = 64, grid_size: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, self.NUM_CLASSES, 1),
        )
        self.grid_size = grid_size

    def forward(self, bev_features: torch.Tensor) -> torch.Tensor:
        """Returns (B, NUM_CLASSES, H, W) logits."""
        x = F.interpolate(bev_features, (self.grid_size, self.grid_size),
                          mode="bilinear", align_corners=False)
        return self.conv(x)


# ── Full TRN model ────────────────────────────────────────────────────────────

class TerrainRelativeNav(nn.Module):
    """
    Full Terrain Relative Navigation model for visual landing guidance.

    Inputs:
        camera_img:   (B, 3, H, W)  — downward-facing camera (current frame)
        terrain_map:  (B, 3, mH, mW) — pre-loaded overhead terrain map

    Outputs:
        pos_offset:   (B, 2)         — (dy, dx) position correction, normalised [-1,1]
        hazard_map:   (B, 5, G, G)   — per-cell landing hazard logits
        corr_map:     (B, 1, dH, dW) — raw NCC correlation surface (for debugging)

    Interview talking point:
        "I built a mini TRN that mirrors how Starship finds its position during
         the final 1km of descent. The core is a differentiable NCC layer that
         lets us train the feature extractor end-to-end with GPS-labelled
         descent footage, instead of hand-crafting keypoint detectors."
    """

    def __init__(self, feat_channels: int = 64, grid_size: int = 64):
        super().__init__()
        self.camera_net  = TerrainFeatureNet(3, feat_channels)
        self.map_encoder = TerrainMapEncoder(feat_channels)
        self.hazard_head = LandingHazardHead(feat_channels, grid_size)

    def forward(self, camera_img: torch.Tensor,
                terrain_map: torch.Tensor) -> dict:
        cam_feat = self.camera_net(camera_img)
        map_feat = self.map_encoder(terrain_map)

        corr_map, pos_offset = normalized_cross_correlation(cam_feat, map_feat)
        hazard_map = self.hazard_head(cam_feat)

        return {
            "pos_offset": pos_offset,     # (B, 2) normalised dy,dx
            "hazard_map": hazard_map,     # (B, 5, G, G) hazard logits
            "corr_map":   corr_map,       # (B, 1, dH, dW)
            "cam_feat":   cam_feat,       # for visualisation
        }

    def find_safe_landing_zone(self, hazard_logits: torch.Tensor,
                                min_radius_cells: int = 3) -> torch.Tensor:
        """
        Given hazard_logits (B, 5, G, G), return (B, 2) best landing coordinate
        in normalised [-1,1] grid coordinates.

        Strategy: find the largest circle of safe cells (class 0) that is
        at least min_radius_cells from any hazard.
        """
        safe_prob = torch.softmax(hazard_logits, dim=1)[:, 0]  # (B, G, G)

        # Distance transform approximation: erode by min_radius using avg pool
        kernel = 2 * min_radius_cells + 1
        safe_score = F.avg_pool2d(
            safe_prob.unsqueeze(1), kernel, stride=1,
            padding=min_radius_cells
        ).squeeze(1)   # (B, G, G)

        B, G, _ = safe_score.shape
        flat_idx = safe_score.reshape(B, -1).argmax(dim=1)  # (B,)
        row = flat_idx // G
        col = flat_idx % G

        # Normalise to [-1, 1]
        y = (row.float() / (G - 1)) * 2 - 1
        x = (col.float() / (G - 1)) * 2 - 1
        return torch.stack([y, x], dim=1)  # (B, 2)


# ── Training utilities ────────────────────────────────────────────────────────

def trn_loss(pred: dict, pos_gt: torch.Tensor,
             hazard_gt: Optional[torch.Tensor] = None,
             pos_weight: float = 1.0, hazard_weight: float = 0.5) -> torch.Tensor:
    """
    Combined TRN training loss.

    Args:
        pred:       output dict from TerrainRelativeNav.forward()
        pos_gt:     (B, 2) ground-truth position offset (from GPS/IMU)
        hazard_gt:  (B, G, G) int64 hazard class labels (optional)
    """
    pos_loss = F.mse_loss(pred["pos_offset"], pos_gt)
    total    = pos_weight * pos_loss

    if hazard_gt is not None and "hazard_map" in pred:
        haz_loss = F.cross_entropy(pred["hazard_map"], hazard_gt)
        total    = total + hazard_weight * haz_loss

    return total


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = TerrainRelativeNav(feat_channels=64, grid_size=64).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Params: {n_params:.2f}M")

    B = 2
    cam   = torch.randn(B, 3, 256, 256, device=device)
    tmap  = torch.randn(B, 3, 512, 512, device=device)
    out   = model(cam, tmap)

    print(f"pos_offset:  {out['pos_offset'].shape}  {out['pos_offset']}")
    print(f"hazard_map:  {out['hazard_map'].shape}")
    print(f"corr_map:    {out['corr_map'].shape}")

    lz = model.find_safe_landing_zone(out["hazard_map"])
    print(f"Landing zone: {lz}")

    # Loss
    pos_gt = torch.zeros(B, 2, device=device)
    loss = trn_loss(out, pos_gt)
    print(f"Loss: {loss.item():.4f}")
    print("TerrainRelativeNav: OK")
