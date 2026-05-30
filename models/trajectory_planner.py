"""
Neural Trajectory Planner — closes the loop from occupancy to action.

Takes:
  - BEV features (from encoder)
  - Occupancy predictions (free/occupied voxels)
  - Optional: VLM goal embedding (e.g. "turn left at the intersection")

Outputs:
  - 6 future waypoints [(x1,y1),...,(x6,y6)] in ego frame
    spaced 0.5s apart → 3 seconds of planned motion

This is the "SHOOT" step that Lift-Splat-Shoot originally referred to
(shooting rays through the BEV to plan). Tesla's neural planner does
exactly this — predicts future trajectory from BEV representations.

Training:
  - GT waypoints: future ego poses from nuScenes
  - Loss: L2 waypoint + collision penalty (occupied voxels on trajectory)

Reference: ST-P3, UniAD, DriveVLM planner head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BEVGlobalPool(nn.Module):
    """Compress BEV (B, C, H, W) → (B, C) via spatial attention pooling."""
    def __init__(self, channels):
        super().__init__()
        self.attn = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        w = self.attn(x).softmax(dim=-1).softmax(dim=-2)  # spatial softmax
        return (x * w).sum(dim=(-2, -1))                  # (B, C)


class TrajectoryPlanner(nn.Module):
    """
    MLP-based neural trajectory planner operating on BEV features.

    Args:
        bev_channels:      C from BEV encoder
        lang_dim:          language conditioning dimension (0 = no language)
        num_waypoints:     how many future positions to predict (default 6)
        hidden_dim:        MLP hidden dimension
        occ_penalty_weight: collision avoidance loss weight during training
    """

    def __init__(
        self,
        bev_channels: int = 256,
        lang_dim: int = 0,
        num_waypoints: int = 6,
        hidden_dim: int = 512,
        occ_penalty_weight: float = 1.0,
    ):
        super().__init__()
        self.num_waypoints = num_waypoints
        self.occ_penalty_weight = occ_penalty_weight

        # BEV feature compression
        self.bev_pool = BEVGlobalPool(bev_channels)
        in_dim = bev_channels + lang_dim

        # Waypoint prediction MLP
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_waypoints * 2),  # (x, y) per waypoint
        )

        # Uncertainty head — predict per-waypoint confidence
        self.uncertainty = nn.Sequential(
            nn.Linear(hidden_dim, num_waypoints),
            nn.Softplus(),   # always positive
        )
        self._hidden_cache = None

    def forward(
        self,
        bev_feat: torch.Tensor,
        lang_embed: torch.Tensor = None,
        occ_grid: torch.Tensor = None,
    ) -> dict:
        """
        Args:
            bev_feat:   (B, C, H, W)
            lang_embed: (B, lang_dim) optional language goal embedding
            occ_grid:   (B, Y, X) optional occupancy for collision penalty

        Returns:
            dict:
              'waypoints':    (B, N, 2) in ego frame (metres)
              'uncertainty':  (B, N) per-waypoint std dev
        """
        pooled = self.bev_pool(bev_feat)    # (B, C)

        if lang_embed is not None:
            feat = torch.cat([pooled, lang_embed], dim=-1)
        else:
            feat = pooled

        h = feat
        # Run through first layers to get hidden state for uncertainty
        for layer in self.mlp[:-1]:
            h = layer(h)
        self._hidden_cache = h.detach()
        waypoints = self.mlp[-1](h).view(-1, self.num_waypoints, 2)  # (B, N, 2)

        # Uncertainty from intermediate representation
        unc = self.uncertainty(h)           # (B, N)

        return {"waypoints": waypoints, "uncertainty": unc}

    def trajectory_loss(
        self,
        pred_wp: torch.Tensor,
        gt_wp: torch.Tensor,
        occ_grid: torch.Tensor = None,
        xbound=(-51.2, 51.2, 0.8),
        ybound=(-51.2, 51.2, 0.8),
    ) -> dict:
        """
        Compute trajectory training loss.

        Args:
            pred_wp:  (B, N, 2) predicted waypoints
            gt_wp:    (B, N, 2) ground-truth future ego positions
            occ_grid: (B, Y, X) occupancy (1=occupied) for penalty

        Returns:
            dict of loss components
        """
        # L2 waypoint regression loss
        l2 = F.mse_loss(pred_wp, gt_wp)

        # Collision penalty: penalise waypoints that land in occupied voxels
        coll_loss = torch.tensor(0.0, device=pred_wp.device)
        if occ_grid is not None:
            B, Y, X = occ_grid.shape
            # Normalise waypoint coords to [-1, 1] for grid_sample
            wp_norm = pred_wp.clone()
            wp_norm[..., 0] = (wp_norm[..., 0] - xbound[0]) / (xbound[1] - xbound[0]) * 2 - 1
            wp_norm[..., 1] = (wp_norm[..., 1] - ybound[0]) / (ybound[1] - ybound[0]) * 2 - 1
            # grid_sample expects (B, 1, N, 2)
            grid = wp_norm.unsqueeze(1)                          # (B, 1, N, 2)
            occ_at_wp = F.grid_sample(
                occ_grid.float().unsqueeze(1),                   # (B, 1, Y, X)
                grid, align_corners=False, mode="bilinear",
                padding_mode="zeros",
            ).squeeze(1).squeeze(1)                              # (B, N)
            coll_loss = occ_at_wp.mean()

        total = l2 + self.occ_penalty_weight * coll_loss
        return {
            "wp_l2":    l2,
            "coll":     coll_loss,
            "plan_total": total,
        }


# ── GT waypoint extraction from nuScenes ─────────────────────────────────────

def get_future_waypoints(nusc, sample_token: str,
                         num_waypoints: int = 6,
                         dt: float = 0.5) -> np.ndarray:
    """
    Extract N future ego-vehicle positions in current ego frame.

    Args:
        nusc:          NuScenes instance
        sample_token:  current sample token
        num_waypoints: how many future steps
        dt:            seconds between steps (nuScenes annotates at 2Hz → 0.5s)

    Returns:
        (N, 2) array of (x, y) positions in current ego frame
        Returns zeros for missing future frames.
    """
    from pyquaternion import Quaternion

    sample = nusc.get("sample", sample_token)

    # Current ego pose
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    curr_pose = nusc.get("ego_pose", sd["ego_pose_token"])
    curr_rot  = Quaternion(curr_pose["rotation"]).inverse
    curr_trans = np.array(curr_pose["translation"])

    waypoints = np.zeros((num_waypoints, 2), dtype=np.float32)

    tok = sample["next"]
    for i in range(num_waypoints):
        if not tok:
            break
        s = nusc.get("sample", tok)
        sd_f = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
        pose  = nusc.get("ego_pose", sd_f["ego_pose_token"])
        pos   = np.array(pose["translation"])

        # Transform future position to current ego frame
        delta = pos - curr_trans
        delta_ego = curr_rot.rotate(delta)
        waypoints[i] = delta_ego[:2]   # x, y only

        tok = s["next"]

    return waypoints
