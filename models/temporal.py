"""
Temporal BEV fusion — queues the last T BEV feature maps and fuses them
with a lightweight deformable-attention or GRU module.

This is the key architectural upgrade from BEVDet → BEVDet4D / BEV-Former.
Tesla's occupancy network is believed to use a similar temporal memory approach.

Usage:
    Replace BEVEncoder in BEVNet with TemporalBEVEncoder.
    Pass ego motion (delta pose) between frames to align past BEV to current.

Why temporal helps:
  - Monocular depth is ambiguous in a single frame.
  - Objects leaving the camera FOV can still be tracked in BEV memory.
  - Velocity estimation becomes trivial (displacement / dt).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVAligner(nn.Module):
    """
    Warp a previous BEV feature map into the current ego frame using
    the relative ego motion (dx, dy, dyaw).

    Uses affine grid sampling — no learnable params, just geometry.
    """

    def __init__(self, bev_h, bev_w, xbound, ybound):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        dx_m = (xbound[1] - xbound[0]) / bev_w   # meters per pixel
        dy_m = (ybound[1] - ybound[0]) / bev_h

        self.register_buffer("dx_m", torch.tensor(dx_m))
        self.register_buffer("dy_m", torch.tensor(dy_m))

    def forward(self, prev_bev, delta_x, delta_y, delta_yaw):
        """
        Args:
            prev_bev:   (B, C, H, W) previous BEV in previous ego frame
            delta_x:    (B,) ego displacement in x (m)
            delta_y:    (B,) ego displacement in y (m)
            delta_yaw:  (B,) ego yaw change (rad)

        Returns:
            aligned_bev: (B, C, H, W) previous BEV warped to current ego frame
        """
        B, C, H, W = prev_bev.shape
        device = prev_bev.device

        cos_a = torch.cos(-delta_yaw)
        sin_a = torch.sin(-delta_yaw)

        # Translation in normalised grid coords [-1, 1]
        tx = -delta_x / (self.dx_m * W / 2)
        ty = -delta_y / (self.dy_m * H / 2)

        # Affine matrix (B, 2, 3)
        theta = torch.stack([
            torch.stack([cos_a, -sin_a, tx], dim=-1),
            torch.stack([sin_a,  cos_a, ty], dim=-1),
        ], dim=1)  # (B, 2, 3)

        grid = F.affine_grid(theta, prev_bev.shape, align_corners=False)
        return F.grid_sample(prev_bev, grid, align_corners=False,
                             mode="bilinear", padding_mode="zeros")


class TemporalGRUFusion(nn.Module):
    """
    ConvGRU that fuses current BEV features with a temporal memory state.

    At each timestep:
        memory = GRU(current_bev_aligned, memory)

    The memory acts as a running summary of the scene history.
    """

    def __init__(self, channels):
        super().__init__()
        C = channels
        # Reset gate
        self.reset = nn.Sequential(
            nn.Conv2d(C * 2, C, 3, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.Sigmoid(),
        )
        # Update gate
        self.update = nn.Sequential(
            nn.Conv2d(C * 2, C, 3, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.Sigmoid(),
        )
        # New candidate
        self.new = nn.Sequential(
            nn.Conv2d(C * 2, C, 3, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.Tanh(),
        )

    def forward(self, x, h):
        """
        Args:
            x: (B, C, H, W)  current BEV (already ego-aligned)
            h: (B, C, H, W)  previous hidden state (zeros at scene start)
        Returns:
            h_new: (B, C, H, W)
        """
        xh = torch.cat([x, h], dim=1)
        r  = self.reset(xh)
        z  = self.update(xh)
        n  = self.new(torch.cat([x, r * h], dim=1))
        return (1 - z) * h + z * n


class TemporalBEVEncoder(nn.Module):
    """
    Drop-in replacement for BEVEncoder that adds temporal memory.

    Args:
        in_channels:   channels from LiftSplat (C * Z)
        out_channels:  BEV feature channels
        bev_h, bev_w:  spatial dims of BEV grid
        xbound, ybound: grid bounds (for ego alignment)
    """

    def __init__(self, in_channels, out_channels=256,
                 bev_h=128, bev_w=128,
                 xbound=(-51.2, 51.2, 0.8),
                 ybound=(-51.2, 51.2, 0.8)):
        super().__init__()
        from models.bev_encoder import ConvBnRelu, ResBlock

        self.project = nn.Sequential(
            ConvBnRelu(in_channels, out_channels),
            ResBlock(out_channels),
        )
        self.aligner = BEVAligner(bev_h, bev_w, xbound, ybound)
        self.gru     = TemporalGRUFusion(out_channels)
        self.refine  = nn.Sequential(
            ResBlock(out_channels),
            ResBlock(out_channels),
        )
        self.hidden = None   # scene-level hidden state

    def reset_memory(self):
        """Call at the start of each new scene."""
        self.hidden = None

    def forward(self, x, delta_x=None, delta_y=None, delta_yaw=None):
        """
        Args:
            x:          (B, C_in, H, W)  raw LiftSplat BEV
            delta_x/y/yaw: (B,) ego motion since last frame (zeros if unknown)

        Returns:
            bev: (B, out_channels, H, W)
        """
        B, _, H, W = x.shape
        device = x.device

        feat = self.project(x)   # (B, C, H, W)

        if self.hidden is None:
            self.hidden = torch.zeros_like(feat)

        # Align previous memory to current ego frame
        if delta_x is not None:
            aligned = self.aligner(self.hidden, delta_x, delta_y, delta_yaw)
        else:
            aligned = self.hidden

        # Fuse with GRU
        h_new = self.gru(feat, aligned)
        self.hidden = h_new.detach()   # detach to avoid BPTT across scenes

        return self.refine(h_new)
