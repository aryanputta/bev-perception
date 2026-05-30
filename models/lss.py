"""
Lift-Splat-Shoot core module.

Paper: "Lift, Splat, Shoot: Encoding Images from Arbitrary Camera Rigs
        by Implicitly Unprojecting to 3D"  Philion & Fidler, ECCV 2020.

Steps:
  1. LIFT   — predict a depth distribution per pixel; expand 2D features to 3D
  2. SPLAT  — voxelize all camera frustums into a shared BEV grid
  3. (SHOOT — done in the detection head)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.geometry import create_frustum, img2ego, gen_dx_bx


class DepthNet(nn.Module):
    """
    Predicts a D-bin depth distribution + C context features per pixel.
    Input:  (B*N, C_in, fH, fW)
    Output: depth logits (B*N, D, fH, fW) and context (B*N, C_out, fH, fW)
    """

    def __init__(self, C_in, C_out, D):
        super().__init__()
        self.D = D
        self.C = C_out
        self.net = nn.Sequential(
            nn.Conv2d(C_in, C_in, 3, padding=1),
            nn.BatchNorm2d(C_in),
            nn.ReLU(inplace=True),
            nn.Conv2d(C_in, D + C_out, 1),
        )

    def forward(self, x):
        out = self.net(x)                               # (B*N, D+C, fH, fW)
        depth_logits = out[:, :self.D]                  # (B*N, D, fH, fW)
        context = out[:, self.D:]                       # (B*N, C, fH, fW)
        return depth_logits, context


class LiftSplat(nn.Module):
    """
    Converts per-camera 2D features into a unified BEV feature map.

    Grid config example:
        xbound: [-51.2, 51.2, 0.8]   # x range in ego frame (m), resolution
        ybound: [-51.2, 51.2, 0.8]   # y range
        zbound: [-10.0, 10.0, 20.0]  # z: single bin for flat BEV
        dbound: [4.0,  45.0,  1.0]   # depth range for frustum

    Args:
        in_channels:  backbone feature channels
        out_channels: BEV feature channels
        grid_conf:    dict with xbound/ybound/zbound/dbound
        image_size:   (H, W) of input images (before backbone downsampling)
        downsample:   backbone stride (16 for EfficientNet-B0 at stage 4)
    """

    def __init__(self, in_channels, out_channels, grid_conf, image_size, downsample=16):
        super().__init__()
        self.grid_conf = grid_conf
        self.downsample = downsample

        dx, bx, nx = gen_dx_bx(
            grid_conf["xbound"],
            grid_conf["ybound"],
            grid_conf["zbound"],
        )
        self.register_buffer("dx", dx)     # (3,) voxel size
        self.register_buffer("bx", bx)     # (3,) voxel origin
        self.register_buffer("nx", nx)     # (3,) grid shape [X, Y, Z]

        # Feature map resolution
        fH = image_size[0] // downsample
        fW = image_size[1] // downsample
        self.fH = fH
        self.fW = fW

        d_bound = grid_conf["dbound"]
        self.D = int((d_bound[1] - d_bound[0]) / d_bound[2])
        self.C = out_channels

        # Build the frustum grid (fixed, not learned)
        frustum = create_frustum(d_bound, fH, fW)
        self.register_buffer("frustum", frustum)    # (D, fH, fW, 3)

        self.depth_net = DepthNet(in_channels, out_channels, self.D)

        # Scale pixel coordinates in frustum from feature-map space to image space
        # (needed because post_rots/trans operate on full-res image coords)
        self._scale_frustum(image_size)

    def _scale_frustum(self, image_size):
        H, W = image_size
        # frustum u/v are in feature-map pixel space; scale to image pixel space
        self.frustum[..., 0] = self.frustum[..., 0] * (W / self.fW)
        self.frustum[..., 1] = self.frustum[..., 1] * (H / self.fH)

    def get_geometry(self, rots, trans, intrins, post_rots, post_trans):
        """Return (B, N, D, fH, fW, 3) 3D points in ego frame."""
        return img2ego(self.frustum, rots, trans, intrins, post_rots, post_trans)

    def voxel_pooling(self, geom, feats):
        """
        Scatter camera features into the BEV voxel grid.

        Args:
            geom:  (B, N, D, fH, fW, 3)  3D points in ego frame
            feats: (B, N, D, fH, fW, C)  per-point features

        Returns:
            bev: (B, C*Z, Y, X)  BEV feature map
        """
        B, N, D, fH, fW, _ = geom.shape
        C = feats.shape[-1]
        Xnx, Ynx, Znx = self.nx[0].item(), self.nx[1].item(), self.nx[2].item()

        # Convert 3D coords to voxel indices
        geom_idx = ((geom - self.bx + self.dx / 2) / self.dx).long()  # (B,N,D,fH,fW,3)

        # Mask out-of-bounds points
        mask = (
            (geom_idx[..., 0] >= 0) & (geom_idx[..., 0] < Xnx) &
            (geom_idx[..., 1] >= 0) & (geom_idx[..., 1] < Ynx) &
            (geom_idx[..., 2] >= 0) & (geom_idx[..., 2] < Znx)
        )  # (B,N,D,fH,fW)

        # Flatten spatial dims (reshape handles non-contiguous tensors after permute)
        geom_idx = geom_idx.reshape(B, -1, 3)                 # (B, N*D*fH*fW, 3)
        feats_flat = feats.reshape(B, -1, C)                  # (B, N*D*fH*fW, C)
        mask = mask.reshape(B, -1)                            # (B, N*D*fH*fW)

        # Linearize voxel index: idx = x + X*(y + Y*z)
        lin_idx = (geom_idx[..., 0]
                   + Xnx * geom_idx[..., 1]
                   + Xnx * Ynx * geom_idx[..., 2])           # (B, P)

        bev = torch.zeros(B, Xnx * Ynx * Znx, C,
                          dtype=feats.dtype, device=feats.device)
        for b in range(B):
            valid = mask[b]
            if valid.sum() == 0:
                continue
            idx = lin_idx[b][valid]                           # (M,)
            f = feats_flat[b][valid]                          # (M, C)
            bev[b].scatter_add_(0, idx.unsqueeze(-1).expand(-1, C), f)

        bev = bev.view(B, Znx, Ynx, Xnx, C)
        bev = bev.permute(0, 4, 1, 2, 3)                     # (B, C, Z, Y, X)
        bev = bev.reshape(B, C * Znx, Ynx, Xnx)              # (B, C*Z, Y, X)
        return bev

    def forward(self, img_feats, rots, trans, intrins, post_rots, post_trans):
        """
        Args:
            img_feats:  (B, N, C_in, fH, fW)  backbone features per camera
            rots:       (B, N, 3, 3)
            trans:      (B, N, 3)
            intrins:    (B, N, 3, 3)
            post_rots:  (B, N, 3, 3)
            post_trans: (B, N, 3)

        Returns:
            bev: (B, C_out, Y, X)
        """
        B, N, C_in, fH, fW = img_feats.shape

        # Get 3D geometry for every point in every frustum
        geom = self.get_geometry(rots, trans, intrins, post_rots, post_trans)
        # geom: (B, N, D, fH, fW, 3)

        # Predict depth distribution and context features
        x = img_feats.view(B * N, C_in, fH, fW)
        depth_logits, context = self.depth_net(x)              # (B*N, D, fH, fW), (B*N, C, fH, fW)

        depth = depth_logits.softmax(dim=1)                    # (B*N, D, fH, fW)

        # Lift: weight context by depth probability
        # context: (B*N, C, fH, fW) -> (B*N, 1, C, fH, fW)
        # depth:   (B*N, D, fH, fW) -> (B*N, D, 1, fH, fW)
        context = context.unsqueeze(1)                         # (B*N, 1, C, fH, fW)
        depth = depth.unsqueeze(2)                             # (B*N, D, 1, fH, fW)
        voxel_feats = (context * depth)                        # (B*N, D, C, fH, fW)
        voxel_feats = voxel_feats.permute(0, 1, 3, 4, 2)      # (B*N, D, fH, fW, C)
        voxel_feats = voxel_feats.view(B, N, self.D, fH, fW, self.C)

        # Splat: scatter into BEV
        bev = self.voxel_pooling(geom, voxel_feats)           # (B, C, Y, X)
        return bev
