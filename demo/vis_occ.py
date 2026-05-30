"""
Occupancy visualization utilities.

Renders the (Z, Y, X) semantic occupancy grid as:
  1. Top-down BEV occupancy map (max-pooled over Z)
  2. Side-view elevation slice
  3. 3D voxel export (for Open3D / Blender)
"""

import numpy as np
import cv2

from models.occ_head import OCC_CLASSES

# Per-class BGR colours
OCC_COLORS_BGR = [
    (20,  20,  20),    # 0  free       — near-black
    (50, 150, 255),    # 1  car        — orange
    (50, 200, 255),    # 2  truck      — yellow
    (200, 50, 200),    # 3  construction — purple
    (255, 200,  50),   # 4  bus        — cyan
    (100, 255, 100),   # 5  trailer    — green
    (160, 160, 160),   # 6  barrier    — grey
    (50, 255, 255),    # 7  motorcycle — bright yellow
    (200, 255,  50),   # 8  bicycle    — teal
    (50,  50, 255),    # 9  pedestrian — red
    (50, 160, 255),    # 10 traffic_cone — amber
    (100, 100, 100),   # 11 unknown    — dark grey
]


def occ_to_bev_image(sem_occ_np, canvas_px=512):
    """
    Collapse Z-axis (max-pool by priority) → BEV colour image.

    Args:
        sem_occ_np: (Z, Y, X) numpy int array (class labels)
        canvas_px:  output image size

    Returns:
        (canvas_px, canvas_px, 3) BGR image
    """
    Z, Y, X = sem_occ_np.shape

    # Priority: occupied classes win over free space
    # Take the highest-priority (highest class index) over Z
    bev = np.zeros((Y, X), dtype=np.int64)
    for z in range(Z):
        bev = np.where(sem_occ_np[z] > bev, sem_occ_np[z], bev)

    canvas = np.zeros((Y, X, 3), dtype=np.uint8)
    for cls_idx, color in enumerate(OCC_COLORS_BGR):
        canvas[bev == cls_idx] = color

    canvas = cv2.resize(canvas, (canvas_px, canvas_px),
                        interpolation=cv2.INTER_NEAREST)
    canvas = np.flipud(canvas)  # ego is at centre, Y increases upward

    # Draw ego marker
    cx, cy = canvas_px // 2, canvas_px // 2
    cv2.drawMarker(canvas, (cx, cy), (0, 255, 0),
                   cv2.MARKER_CROSS, 20, 2)

    # Legend
    for i, cls in enumerate(OCC_CLASSES):
        y0 = 8 + i * 18
        cv2.rectangle(canvas, (6, y0), (18, y0 + 12),
                      OCC_COLORS_BGR[i], -1)
        cv2.putText(canvas, cls, (22, y0 + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    OCC_COLORS_BGR[i], 1, cv2.LINE_AA)
    return canvas


def occ_to_elevation_slice(sem_occ_np, y_idx=None):
    """
    Side-view slice at a given Y index (default: centre row = ego lane).

    Returns:
        (Z, X, 3) BGR image
    """
    Z, Y, X = sem_occ_np.shape
    y_idx = y_idx if y_idx is not None else Y // 2
    slice_ = sem_occ_np[:, y_idx, :]   # (Z, X)

    img = np.zeros((Z, X, 3), dtype=np.uint8)
    for cls_idx, color in enumerate(OCC_COLORS_BGR):
        img[slice_ == cls_idx] = color

    # Flip Z so up=top
    return np.flipud(img)


def occ_prob_heatmap(occ_prob_np, canvas_px=512):
    """
    Visualize raw occupancy probability (max over Z) as a heatmap.

    Args:
        occ_prob_np: (Z, Y, X) float array, values in [0, 1]
    """
    prob_bev = occ_prob_np.max(axis=0)   # (Y, X)
    img = (prob_bev * 255).clip(0, 255).astype(np.uint8)
    img = cv2.resize(img, (canvas_px, canvas_px), interpolation=cv2.INTER_LINEAR)
    img = np.flipud(img)
    return cv2.applyColorMap(img, cv2.COLORMAP_MAGMA)


def make_occ_debug_frame(sem_occ_np, occ_prob_np, cam_imgs_bgr,
                         canvas_px=512):
    """
    Compose a full debug frame: cameras + BEV occ + elevation + prob map.

    Args:
        sem_occ_np:   (Z, Y, X) semantic occupancy
        occ_prob_np:  (Z, Y, X) occupancy probability
        cam_imgs_bgr: list of 6 BGR camera images (each already resized)

    Returns:
        (H, W, 3) BGR frame ready for VideoWriter
    """
    # Camera grid: 3 top + 3 bottom
    cam_row1 = np.concatenate(cam_imgs_bgr[:3], axis=1)
    cam_row2 = np.concatenate(cam_imgs_bgr[3:], axis=1)
    cam_grid = np.concatenate([cam_row1, cam_row2], axis=0)
    cam_grid = cv2.resize(cam_grid, (canvas_px * 2, canvas_px))

    # BEV semantic occupancy
    bev_sem  = occ_to_bev_image(sem_occ_np, canvas_px)

    # Elevation slice (side view)
    elev     = occ_to_elevation_slice(sem_occ_np)
    Z, X_    = elev.shape[:2]
    elev_big = cv2.resize(elev, (canvas_px, canvas_px // 4),
                          interpolation=cv2.INTER_NEAREST)

    # Probability heatmap
    prob_map = occ_prob_heatmap(occ_prob_np, canvas_px)

    # Right panel: sem occ | prob map stacked vertically
    right_top    = np.concatenate([bev_sem, prob_map], axis=1)  # (px, 2*px)
    right_bottom = np.concatenate([
        elev_big,
        np.zeros((canvas_px // 4, canvas_px, 3), dtype=np.uint8)
    ], axis=1)  # pad to 2*px wide
    right = np.concatenate([right_top, right_bottom], axis=0)

    # Make heights match
    if cam_grid.shape[0] != right.shape[0]:
        right = cv2.resize(right, (right.shape[1], cam_grid.shape[0]))

    return np.concatenate([cam_grid, right], axis=1)
