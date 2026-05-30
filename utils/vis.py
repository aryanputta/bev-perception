"""BEV visualization utilities."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrow
import cv2


NUSCENES_COLORS = {
    "car":                  (0.2, 0.6, 1.0),
    "truck":                (0.9, 0.5, 0.1),
    "construction_vehicle": (0.8, 0.2, 0.2),
    "bus":                  (0.7, 0.3, 0.9),
    "trailer":              (0.4, 0.8, 0.4),
    "barrier":              (0.5, 0.5, 0.5),
    "motorcycle":           (1.0, 0.8, 0.0),
    "bicycle":              (0.0, 0.9, 0.7),
    "pedestrian":           (1.0, 0.4, 0.4),
    "traffic_cone":         (1.0, 0.6, 0.0),
}

NUSCENES_CLASSES = list(NUSCENES_COLORS.keys())


def render_bev_heatmap(heatmap, xbound, ybound, ax=None, title="BEV Heatmap"):
    """Render a (C, H, W) BEV heatmap as a top-down image."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    heat = heatmap.max(0) if heatmap.ndim == 3 else heatmap
    ax.imshow(heat, origin="lower",
              extent=[xbound[0], xbound[1], ybound[0], ybound[1]],
              cmap="plasma", vmin=0, vmax=1)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    ax.axhline(0, color="white", lw=0.5, ls="--")
    ax.axvline(0, color="white", lw=0.5, ls="--")
    return ax


def draw_boxes_bev(boxes, scores, labels, xbound, ybound, ax, score_thresh=0.3):
    """
    Overlay 3D bounding boxes on a BEV plot.

    Args:
        boxes:  (N, 7) [x, y, z, w, l, h, yaw] in ego frame
        scores: (N,)
        labels: (N,) integer class indices
        ax:     matplotlib Axes
    """
    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        if score < score_thresh:
            continue
        x, y, z, w, l, h, yaw = box
        cls = NUSCENES_CLASSES[int(label)] if int(label) < len(NUSCENES_CLASSES) else "unknown"
        color = NUSCENES_COLORS.get(cls, (1, 1, 1))

        # Rotate corners
        cos_a, sin_a = np.cos(yaw), np.sin(yaw)
        corners = np.array([
            [ l/2,  w/2],
            [-l/2,  w/2],
            [-l/2, -w/2],
            [ l/2, -w/2],
        ])
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        corners = (R @ corners.T).T + np.array([x, y])

        poly = plt.Polygon(corners, fill=False, edgecolor=color, linewidth=1.5)
        ax.add_patch(poly)

        # Heading arrow
        dx = cos_a * l / 2
        dy = sin_a * l / 2
        ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5))


def save_debug_figure(imgs, bev_feat, pred_boxes, pred_scores, pred_labels,
                      gt_boxes, gt_labels, grid_conf, save_path, score_thresh=0.3):
    """
    Save a debug figure: 6 camera views + BEV prediction.
    """
    xbound = grid_conf["xbound"]
    ybound = grid_conf["ybound"]

    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.2)

    cam_names = ["FRONT_LEFT", "FRONT", "FRONT_RIGHT",
                 "BACK_LEFT",  "BACK",  "BACK_RIGHT"]
    cam_positions = [(0,0), (0,1), (0,2), (1,0), (1,1), (1,2)]

    for idx, (row, col) in enumerate(cam_positions):
        ax = fig.add_subplot(gs[row, col])
        if idx < imgs.shape[0]:
            img = imgs[idx].permute(1, 2, 0).cpu().numpy()
            img = (img * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406]))
            img = np.clip(img, 0, 1)
            ax.imshow(img)
        ax.set_title(cam_names[idx], fontsize=9)
        ax.axis("off")

    # BEV panel
    ax_bev = fig.add_subplot(gs[:, 3])
    render_bev_heatmap(bev_feat.cpu().numpy(), xbound, ybound,
                       ax=ax_bev, title="BEV Predictions")
    draw_boxes_bev(pred_boxes, pred_scores, pred_labels,
                   xbound, ybound, ax_bev, score_thresh)

    # GT boxes in dashed white
    if gt_boxes is not None and len(gt_boxes):
        draw_boxes_bev(gt_boxes, np.ones(len(gt_boxes)), gt_labels,
                       xbound, ybound, ax_bev, score_thresh=0.0)

    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
