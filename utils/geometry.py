"""
Camera geometry utilities for Lift-Splat-Shoot.
All coordinates follow the nuScenes convention:
  - Camera frame: x-right, y-down, z-forward
  - Ego frame:    x-forward, y-left, z-up
"""

import torch
import torch.nn.functional as F


def create_frustum(d_bound, fH, fW):
    """
    Build a (D, fH, fW, 3) grid of (u, v, d) sample points in image space.
    These are the candidate 3D points before unprojection.

    Args:
        d_bound: [d_min, d_max, d_step]
        fH, fW:  feature map height/width (after backbone downsampling)

    Returns:
        frustum: (D, fH, fW, 3) tensor [u, v, depth]
    """
    d_min, d_max, d_step = d_bound
    ds = torch.arange(d_min, d_max, d_step, dtype=torch.float)
    D = ds.shape[0]

    xs = torch.linspace(0, fW - 1, fW, dtype=torch.float)
    ys = torch.linspace(0, fH - 1, fH, dtype=torch.float)

    # ys: (fH, fW), xs: (fH, fW), ds: (D, fH, fW) after expand
    ys, xs = torch.meshgrid(ys, xs, indexing="ij")           # (fH, fW)
    ds_grid = ds[:, None, None].expand(D, fH, fW)
    xs_grid = xs[None].expand(D, fH, fW)
    ys_grid = ys[None].expand(D, fH, fW)

    frustum = torch.stack([xs_grid, ys_grid, ds_grid], dim=-1)  # (D, fH, fW, 3)
    return frustum


def img2ego(frustum, rots, trans, intrins, post_rots, post_trans):
    """
    Unproject image-space frustum points to ego-vehicle 3D coordinates.

    Args:
        frustum:   (D, fH, fW, 3)         [u, v, d] in augmented image space
        rots:      (B, N, 3, 3)            cam-to-ego rotation
        trans:     (B, N, 3)               cam-to-ego translation
        intrins:   (B, N, 3, 3)            camera intrinsic matrix
        post_rots: (B, N, 3, 3)            image-space augmentation rotation
        post_trans:(B, N, 3)               image-space augmentation translation

    Returns:
        geom: (B, N, D, fH, fW, 3) 3D points in ego frame
    """
    B, N = rots.shape[:2]
    D, fH, fW, _ = frustum.shape

    # Undo image augmentation to get points in original image space
    # p_orig = post_rot^{-1} @ (p_aug - post_trans)
    points = frustum.view(1, 1, D, fH, fW, 3, 1)          # (1,1,D,fH,fW,3,1)
    points = points - post_trans.view(B, N, 1, 1, 1, 3, 1)
    points = torch.inverse(post_rots).view(B, N, 1, 1, 1, 3, 3) @ points
    points = points.squeeze(-1)                             # (B,N,D,fH,fW,3)

    # points[..., 2] holds depth d; convert (u,v) pixel to normalized camera coords
    # x_cam = (u - cx)/fx * d,  y_cam = (v - cy)/fy * d,  z_cam = d
    depth = points[..., 2:3]                                # (B,N,D,fH,fW,1)
    uv1 = torch.cat([points[..., :2], torch.ones_like(depth)], dim=-1)

    # Unproject: K^{-1} @ [u*d, v*d, d]^T
    # Faster: compute K^{-1} @ uv then multiply by d
    K_inv = torch.inverse(intrins)                          # (B,N,3,3)
    cam_pts = (K_inv.view(B, N, 1, 1, 1, 3, 3)
               @ (uv1 * depth).unsqueeze(-1)).squeeze(-1)   # (B,N,D,fH,fW,3)

    # Transform from camera frame to ego frame
    ego_pts = (rots.view(B, N, 1, 1, 1, 3, 3)
               @ cam_pts.unsqueeze(-1)).squeeze(-1)
    ego_pts = ego_pts + trans.view(B, N, 1, 1, 1, 3)       # (B,N,D,fH,fW,3)

    return ego_pts


def gen_dx_bx(xbound, ybound, zbound):
    """
    Compute voxel size (dx), voxel origin (bx), and grid shape (nx)
    from axis-aligned bounds [min, max, step].
    """
    dx = torch.tensor([b[2] for b in [xbound, ybound, zbound]])
    bx = torch.tensor([b[0] + b[2] / 2 for b in [xbound, ybound, zbound]])
    nx = torch.tensor([(b[1] - b[0]) / b[2] for b in [xbound, ybound, zbound]],
                      dtype=torch.long)
    return dx, bx, nx
