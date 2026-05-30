"""
DriveVLM-mini Demo — full pipeline video with VLM reasoning overlay.

Layout:
  ┌────────────────────────────────────────────────────────────┐
  │  FRONT-L    │    FRONT    │  FRONT-R   │                   │
  │─────────────┼─────────────┼────────────│   BEV +           │
  │  BACK-L     │    BACK     │  BACK-R    │   OCCUPANCY +      │
  │─────────────┴─────────────┴────────────│   TRAJECTORY      │
  │                                        │                   │
  │  VLM REASONING PANEL                   │                   │
  │  Caption: "..."                        │                   │
  │  Q1: What is the most dangerous...     │                   │
  │  A1: ...                               │                   │
  └────────────────────────────────────────────────────────────┘

Usage:
    # With trained checkpoint + VLM (uses ~6GB VRAM)
    python demo/demo_drivevlm.py \
        --checkpoint outputs/bev_mini/best.pth \
        --scene_idx 0 \
        --use_vlm \
        --output drivevlm_demo.mp4

    # Without VLM (perception only, fast)
    python demo/demo_drivevlm.py \
        --checkpoint outputs/bev_mini/best.pth \
        --output perception_demo.mp4
"""

import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from pyquaternion import Quaternion

from models.bevnet_occ import BEVNetOcc
from models.tracker import BEVTracker
from models.head import decode_detections, NUSCENES_CLASSES
from models.occ_head import NUM_OCC_CLASSES
from demo.demo_video import (
    make_bev_canvas, load_raw_camera_imgs, load_sample, CAMERAS,
    PALETTE, GRID_CONF, IMG_H, IMG_W,
)
from demo.vis_occ import occ_to_bev_image, OCC_COLORS_BGR

OCC_CONF = {"num_z": 16, "voxel_channels": 64, "with_flow": True}

_MEAN = np.array([0.485, 0.456, 0.406])
_STD  = np.array([0.229, 0.224, 0.225])


# ── VLM text panel renderer ───────────────────────────────────────────────────

def render_text_panel(caption: str, qas: list, width: int, height: int,
                      bg=(15, 15, 15)) -> np.ndarray:
    """
    Render VLM Q&A text onto a dark panel.
    """
    panel = np.full((height, width, 3), bg, dtype=np.uint8)

    y = 30
    lh = 22   # line height

    def put(text, x, yy, color=(220, 220, 220), scale=0.45, bold=False):
        thickness = 2 if bold else 1
        cv2.putText(panel, text, (x, yy), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)

    put("[ VLM SCENE UNDERSTANDING ]", 10, y, (100, 255, 100), 0.5, True)
    y += lh + 5

    # Caption
    put("CAPTION:", 10, y, (255, 200, 50), 0.42, True)
    y += lh
    for line in _wrap_text(caption, width - 20, scale=0.38):
        put(line, 14, y, (200, 200, 200), 0.38)
        y += 18

    y += 8
    put("─" * (width // 7), 10, y, (60, 60, 60), 0.38)
    y += 14

    # Q&A pairs
    q_colors = [(100, 200, 255), (255, 150, 100), (150, 255, 150),
                (255, 100, 200), (200, 200, 100)]
    for i, (q, a) in enumerate(qas):
        if y > height - 40:
            break
        qc = q_colors[i % len(q_colors)]
        put(f"Q{i+1}: {q[:70]}", 10, y, qc, 0.38, True)
        y += 18
        for line in _wrap_text(a, width - 20, scale=0.36):
            if y > height - 20:
                break
            put(line, 18, y, (190, 190, 190), 0.36)
            y += 16
        y += 6

    return panel


def _wrap_text(text, max_px, scale=0.4, char_px=7):
    """Very rough word-wrap for a given pixel width."""
    max_chars = int(max_px / (char_px * scale / 0.4))
    words = text.split()
    lines = []
    current = ""
    for w in words:
        if len(current) + len(w) + 1 <= max_chars:
            current = current + " " + w if current else w
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines or [text[:max_chars]]


# ── Trajectory drawing ────────────────────────────────────────────────────────

def draw_trajectory_bev(canvas, waypoints, xbound, ybound, bev_px,
                         color=(0, 255, 150)):
    """Overlay planned trajectory on BEV canvas."""
    if waypoints is None or len(waypoints) == 0:
        return canvas

    scale_x = bev_px / (xbound[1] - xbound[0])
    scale_y = bev_px / (ybound[1] - ybound[0])

    def to_px(x, y):
        px = int((x - xbound[0]) * scale_x)
        py = int(bev_px - (y - ybound[0]) * scale_y)
        return px, py

    pts = [to_px(wp[0], wp[1]) for wp in waypoints]
    ego = to_px(0, 0)

    # Draw from ego to first waypoint
    all_pts = [ego] + pts
    for i in range(len(all_pts) - 1):
        cv2.line(canvas, all_pts[i], all_pts[i + 1], color, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, 5, color, -1)

    return canvas


# ── Scene renderer ────────────────────────────────────────────────────────────

@torch.no_grad()
def render_scene_drivevlm(nusc, scene, model, tracker, device, args):
    """Render one scene with occupancy + trajectory + optional VLM overlay."""
    tracker.reset()
    xbound = GRID_CONF["xbound"]
    ybound = GRID_CONF["ybound"]
    bev_px = 480

    tokens = []
    tok = scene["first_sample_token"]
    while tok:
        s = nusc.get("sample", tok)
        tokens.append(tok)
        tok = s["next"]

    # VLM answers are computed once per scene (expensive)
    vlm_caption = ""
    vlm_qas     = []

    frames = []
    for frame_i, tok in enumerate(tokens):
        sample = nusc.get("sample", tok)

        # Load tensors
        imgs_t, rots, trans, intrins, pr, pt = load_sample(nusc, sample, device)
        cam_imgs_bgr = load_raw_camera_imgs(nusc, sample)
        cam_pils     = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                        for img in cam_imgs_bgr]

        # Model inference
        preds = model(imgs_t, rots, trans, intrins, pr, pt)

        # Detections
        det_preds = preds.get("det", preds)
        dets = decode_detections({"heatmap": det_preds["heatmap"],
                                   "offset":  det_preds["offset"],
                                   "height":  det_preds["height"],
                                   "size":    det_preds["size"],
                                   "rot":     det_preds["rot"]},
                                  GRID_CONF, k=300,
                                  score_thresh=args.score_thresh)[0]

        # Tracking
        tracks = tracker.update(dets["boxes"], dets["scores"],
                                 dets["labels"].astype(int))

        # BEV canvas (detections + tracking)
        bev_canvas = make_bev_canvas(tracks, xbound, ybound, bev_px)

        # Occupancy overlay (blend on top of BEV)
        if "occ" in preds:
            sem_occ = preds["occ"]["sem_occ"][0].argmax(0).cpu().numpy()
            occ_img = occ_to_bev_image(
                sem_occ.reshape(16, sem_occ.shape[-2], sem_occ.shape[-1])
                if sem_occ.ndim == 2 else sem_occ,
                bev_px
            )
            bev_canvas = cv2.addWeighted(bev_canvas, 0.6, occ_img, 0.4, 0)

        # Trajectory overlay
        waypoints = None
        if "waypoints" in preds:
            waypoints = preds["waypoints"][0].cpu().numpy()
            draw_trajectory_bev(bev_canvas, waypoints, xbound, ybound, bev_px)

        # VLM (run only on first frame + every 5 frames to save time)
        if args.use_vlm and (frame_i == 0 or frame_i % 5 == 0):
            try:
                from models.vlm_interface import DriveVLMInterface, STANDARD_QUESTIONS
                if not hasattr(render_scene_drivevlm, "_vlm"):
                    render_scene_drivevlm._vlm = DriveVLMInterface(
                        model_id="qwen2vl-2b", use_4bit=True
                    )
                    render_scene_drivevlm._vlm.load()
                vlm = render_scene_drivevlm._vlm
                vlm_caption = vlm.caption(cam_pils)
                answers = vlm.ask(cam_pils, STANDARD_QUESTIONS[:3])
                vlm_qas = list(zip(STANDARD_QUESTIONS[:3], answers))
            except Exception as e:
                vlm_caption = f"VLM error: {e}"
                vlm_qas = []

        # ── Compose frame ──────────────────────────────────────────────
        # Camera grid (3 top + 3 bottom)
        cam_row1 = np.concatenate(cam_imgs_bgr[:3], axis=1)
        cam_row2 = np.concatenate(cam_imgs_bgr[3:], axis=1)
        cam_grid = np.concatenate([cam_row1, cam_row2], axis=0)
        cam_w    = bev_px * 2
        cam_h    = int(cam_grid.shape[0] * cam_w / cam_grid.shape[1])
        cam_grid = cv2.resize(cam_grid, (cam_w, cam_h))

        # VLM panel (same width as cam_grid, below it)
        text_h  = 220
        text_panel = render_text_panel(vlm_caption, vlm_qas, cam_w, text_h)

        # Left column: cameras + text panel
        left = np.concatenate([cam_grid, text_panel], axis=0)

        # Right column: BEV (match height of left)
        bev_h = left.shape[0]
        bev_canvas = cv2.resize(bev_canvas, (bev_px, bev_h))

        # Final frame
        frame = np.concatenate([left, bev_canvas], axis=1)

        # Metadata overlay
        cv2.putText(frame, f"{scene['name']}  frame {frame_i+1}/{len(tokens)}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        if waypoints is not None:
            cv2.putText(frame, f"Plan: {len(waypoints)} waypoints",
                        (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 150), 1, cv2.LINE_AA)

        frames.append(frame)

    return frames


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  VLM: {args.use_vlm}")

    # Load model (BEVNetOcc for occupancy support)
    model = BEVNetOcc(
        grid_conf=GRID_CONF, occ_conf=OCC_CONF,
        image_size=(IMG_H, IMG_W), with_velocity=False,
    ).to(device)

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        # Load only matching keys (base model weights, ignore occ head if absent)
        state = model.state_dict()
        pretrained = {k: v for k, v in ckpt["model"].items() if k in state}
        state.update(pretrained)
        model.load_state_dict(state)
        print(f"Loaded {len(pretrained)}/{len(state)} keys from {ckpt_path}")
    model.eval()

    tracker = BEVTracker(max_age=3, min_hits=2, dist_threshold=4.0)

    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    splits = create_splits_scenes()
    split_key = "mini_val" if "mini" in args.version else "val"
    val_scenes = [s for s in nusc.scene
                  if s["name"] in splits[split_key]]

    scenes_to_render = val_scenes if args.all_scenes else [val_scenes[args.scene_idx]]

    all_frames = []
    for sc in scenes_to_render:
        print(f"Rendering: {sc['name']}")
        frames = render_scene_drivevlm(nusc, sc, model, tracker, device, args)
        all_frames.extend(frames)

    if not all_frames:
        print("No frames."); return

    H, W = all_frames[0].shape[:2]
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (W, H))
    for f in all_frames:
        writer.write(f)
    writer.release()
    print(f"Saved: {args.output}  ({len(all_frames)} frames, {W}×{H})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",    default="data/nuscenes")
    p.add_argument("--version",      default="v1.0-mini")
    p.add_argument("--checkpoint",   default="outputs/bev_mini/best.pth")
    p.add_argument("--output",       default="drivevlm_demo.mp4")
    p.add_argument("--scene_idx",    type=int, default=0)
    p.add_argument("--all_scenes",   action="store_true")
    p.add_argument("--fps",          type=int, default=2)
    p.add_argument("--score_thresh", type=float, default=0.15)
    p.add_argument("--use_vlm",      action="store_true",
                   help="Load Qwen2-VL-2B for language reasoning (needs ~4GB VRAM)")
    main(p.parse_args())
