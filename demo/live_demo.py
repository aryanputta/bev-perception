"""
Live OpenCV demo — real-time BEV perception viewer.

Runs the trained BEVNet model on nuScenes val samples and displays a live
OpenCV window. No real cameras needed — nuScenes acts as the video feed.

Layout:
  ┌──────────────────────────────────────────────────────────┐
  │  FRONT-L  │   FRONT   │  FRONT-R  │                      │
  │───────────┼───────────┼───────────│  BEV + DETECTIONS    │
  │  BACK-L   │   BACK    │  BACK-R   │  + TRACKS + TRAJECTORY│
  │───────────┴───────────┴───────────│                      │
  │  FPS: 12.3  GPU: 4.1GB  Scene: 0  │  Press Q/S/SPACE     │
  └──────────────────────────────────────────────────────────┘

Controls:
  Q / ESC  — quit
  SPACE    — pause / resume
  S        — save snapshot to outputs/snapshots/
  N        — next scene
  ←/→      — step backward / forward (when paused)

Usage:
    # Live on nuScenes val (default)
    python demo/live_demo.py --checkpoint outputs/bev_mini/best.pth

    # Specific scene
    python demo/live_demo.py --checkpoint outputs/bev_mini/best.pth --scene_idx 2

    # All scenes, loop forever
    python demo/live_demo.py --checkpoint outputs/bev_mini/best.pth --all_scenes --loop
"""

import sys
import time
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import torch
from PIL import Image

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

from models.bevnet import BEVNet
from models.tracker import BEVTracker
from models.head import decode_detections, NUSCENES_CLASSES
from demo.demo_video import (
    make_bev_canvas, load_raw_camera_imgs, load_sample,
    CAMERAS, GRID_CONF, IMG_H, IMG_W,
)

# ── Palette & constants ───────────────────────────────────────────────────────

CLASS_COLORS_BGR = {
    "car":                (255, 100,  50),
    "truck":              (200,  50, 200),
    "bus":                (100, 200, 255),
    "trailer":            (150, 150, 255),
    "construction_vehicle":(50, 200, 100),
    "pedestrian":         ( 50, 255,  50),
    "motorcycle":         (255, 255,   0),
    "bicycle":            (  0, 255, 255),
    "traffic_cone":       (  0, 128, 255),
    "barrier":            (128, 128, 128),
}

FONT       = cv2.FONT_HERSHEY_SIMPLEX
CAM_LAYOUT = [(0,0), (0,1), (0,2), (1,0), (1,1), (1,2)]
CAM_LABELS = ["FRONT-L", "FRONT", "FRONT-R", "BACK-L", "BACK", "BACK-R"]

# Fixed frame dimensions — everything derived from these
CELL_W, CELL_H = 320, 180        # each camera thumbnail
GRID_W = CELL_W * 3              # 960
GRID_H = CELL_H * 2              # 360
BAR_H  = 38                      # each status bar row
BEV_W  = 480                     # BEV panel width
BEV_MAP_H = GRID_H               # BEV map matches grid height exactly
LEGEND_H  = BAR_H * 2           # two rows of class legend
FRAME_H = GRID_H + LEGEND_H     # 360 + 76 = 436
FRAME_W = GRID_W + BEV_W        # 960 + 480 = 1440

SEP_COLOR   = (60, 60, 60)       # dark grey separator lines
LABEL_BG    = (0, 0, 0)
TEXT_DIM    = (140, 140, 140)
TEXT_BRIGHT = (220, 220, 220)


# ── GPU memory helper ─────────────────────────────────────────────────────────

def gpu_mem_str():
    if torch.cuda.is_available():
        used = torch.cuda.memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"GPU {used:.1f}/{total:.1f}GB"
    return "CPU"


# ── Frame builder ─────────────────────────────────────────────────────────────

@torch.no_grad()
def build_frame(nusc, sample, model, tracker, device, args, scene_name, frame_i, n_frames):
    t_infer_start = time.perf_counter()

    imgs_t, rots, trans, intrins, pr, pt = load_sample(nusc, sample, device)
    cam_imgs = load_raw_camera_imgs(nusc, sample)

    preds = model(imgs_t, rots, trans, intrins, pr, pt)
    dets  = decode_detections(preds, GRID_CONF, k=300, score_thresh=args.score_thresh)[0]
    infer_ms = (time.perf_counter() - t_infer_start) * 1000

    tracks = tracker.update(dets["boxes"], dets["scores"], dets["labels"].astype(int))
    bev_canvas = make_bev_canvas(tracks, GRID_CONF["xbound"], GRID_CONF["ybound"], BEV_W)

    # ── Camera grid (GRID_W × GRID_H = 960 × 360) ────────────────────────────
    grid = np.zeros((GRID_H, GRID_W, 3), dtype=np.uint8)
    for idx, (img, label) in enumerate(zip(cam_imgs, CAM_LABELS)):
        r, c = CAM_LAYOUT[idx]
        y0, y1 = r * CELL_H, (r + 1) * CELL_H
        x0, x1 = c * CELL_W, (c + 1) * CELL_W
        thumb = cv2.resize(img, (CELL_W, CELL_H))
        grid[y0:y1, x0:x1] = thumb

        # Label: dark background box + white text, bottom-left of cell
        lbl_w = len(label) * 9 + 8
        cv2.rectangle(thumb, (0, CELL_H - 22), (lbl_w, CELL_H), (0, 0, 0), -1)
        cv2.putText(thumb, label, (4, CELL_H - 6), FONT, 0.45,
                    (220, 220, 220), 1, cv2.LINE_AA)
        grid[y0:y1, x0:x1] = thumb

    # Separator lines between cells
    for col in [CELL_W, CELL_W * 2]:
        cv2.line(grid, (col, 0), (col, GRID_H), SEP_COLOR, 1)
    cv2.line(grid, (0, CELL_H), (GRID_W, CELL_H), SEP_COLOR, 1)

    # ── BEV panel (BEV_W × FRAME_H = 480 × 436) ──────────────────────────────
    bev_panel = np.full((FRAME_H, BEV_W, 3), 18, dtype=np.uint8)

    # BEV map fills the top GRID_H rows
    bev_map = cv2.resize(bev_canvas, (BEV_W, BEV_MAP_H))
    bev_panel[:BEV_MAP_H] = bev_map

    # Class legend: two rows × 5 columns below the map
    counts = {}
    if len(dets["labels"]):
        for i, cls in enumerate(NUSCENES_CLASSES):
            c = int((dets["labels"] == i).sum())
            if c > 0:
                counts[cls] = c

    legend_items = list(counts.items())
    cols_per_row = 5
    cell_lw = BEV_W // cols_per_row  # 96px each
    for row in range(2):
        for col in range(cols_per_row):
            item_i = row * cols_per_row + col
            if item_i >= len(legend_items):
                break
            cls_name, cnt = legend_items[item_i]
            color = CLASS_COLORS_BGR.get(cls_name, (180, 180, 180))
            lx = col * cell_lw + 6
            ly = BEV_MAP_H + row * BAR_H + 14
            # Colored dot
            cv2.circle(bev_panel, (lx + 4, ly - 3), 4, color, -1)
            # Label
            short = cls_name[:5] if cls_name != "construction_vehicle" else "cnstr"
            cv2.putText(bev_panel, f"{short}:{cnt}", (lx + 12, ly),
                        FONT, 0.38, TEXT_BRIGHT, 1, cv2.LINE_AA)

    # BEV title
    cv2.putText(bev_panel, "BEV  Top-Down", (10, 18),
                FONT, 0.5, TEXT_DIM, 1, cv2.LINE_AA)
    cv2.line(bev_panel, (0, BEV_MAP_H), (BEV_W, BEV_MAP_H), SEP_COLOR, 1)

    # ── Status bars (full width, below grid, left side only) ──────────────────
    # Bar 1: metrics
    bar1 = np.full((BAR_H, GRID_W, 3), 22, dtype=np.uint8)
    cv2.line(bar1, (0, 0), (GRID_W, 0), SEP_COLOR, 1)
    # FPS written separately after frame assembly (leave 80px gap at left)
    metrics = (f"infer {infer_ms:.0f}ms   "
               f"dets {len(dets['boxes'])}   tracks {len(tracks)}   {gpu_mem_str()}")
    cv2.putText(bar1, metrics, (95, 25), FONT, 0.48, TEXT_BRIGHT, 1, cv2.LINE_AA)

    # Bar 2: scene + controls
    bar2 = np.full((BAR_H, GRID_W, 3), 15, dtype=np.uint8)
    cv2.line(bar2, (0, 0), (GRID_W, 0), SEP_COLOR, 1)
    scene_txt = f"{scene_name}   frame {frame_i + 1} / {n_frames}"
    cv2.putText(bar2, scene_txt, (10, 25), FONT, 0.45, TEXT_DIM, 1, cv2.LINE_AA)
    hint = "Q=quit   Space=pause   S=snap   N=next"
    cv2.putText(bar2, hint, (GRID_W - 330, 25), FONT, 0.38, (90, 90, 90), 1, cv2.LINE_AA)

    # ── Assemble final frame ──────────────────────────────────────────────────
    left = np.concatenate([grid, bar1, bar2], axis=0)   # FRAME_H × GRID_W
    frame = np.concatenate([left, bev_panel], axis=1)   # FRAME_H × FRAME_W
    return frame, infer_ms


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  Score threshold: {args.score_thresh}")

    # Load model
    model = BEVNet(
        grid_conf=GRID_CONF,
        image_size=(IMG_H, IMG_W),
        num_classes=len(NUSCENES_CLASSES),
        with_velocity=False,
    ).to(device)

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded: {ckpt_path}  (epoch {ckpt.get('epoch', '?')}, "
              f"val_loss={ckpt.get('val_loss', '?'):.4f})")
    else:
        print(f"Warning: {ckpt_path} not found — running with random weights")

    model.eval()
    tracker = BEVTracker(max_age=3, min_hits=1, dist_threshold=4.0)

    # Load nuScenes
    nusc    = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    splits  = create_splits_scenes()
    split_k = "mini_val" if "mini" in args.version else "val"
    val_scenes = [s for s in nusc.scene
                  if s["name"] in splits.get(split_k, [])]

    if not val_scenes:
        print(f"No val scenes found for version={args.version}")
        return

    # Snapshot dir
    snap_dir = Path(args.snapshot_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)

    # OpenCV window — fixed to exact frame dimensions
    win = "DriveVLM-mini  Live BEV"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, FRAME_W, FRAME_H)

    scene_idx = args.scene_idx
    paused    = False
    frame_i   = 0
    fps_buf   = []

    while True:
        # Cycle through scenes
        sc = val_scenes[scene_idx % len(val_scenes)]
        tracker.reset()

        # Collect all sample tokens for this scene
        tokens = []
        tok = sc["first_sample_token"]
        while tok:
            s = nusc.get("sample", tok)
            tokens.append(tok)
            tok = s["next"]

        frame_i = 0
        while frame_i < len(tokens):
            tok    = tokens[frame_i]
            sample = nusc.get("sample", tok)

            t0 = time.perf_counter()
            try:
                frame, infer_ms = build_frame(
                    nusc, sample, model, tracker, device, args,
                    sc["name"], frame_i, len(tokens)
                )
            except Exception as e:
                print(f"Frame error: {e}")
                frame_i += 1
                continue

            elapsed = time.perf_counter() - t0
            fps_buf.append(1.0 / (elapsed + 1e-8))
            if len(fps_buf) > 10:
                fps_buf.pop(0)
            fps = np.mean(fps_buf)

            # Write FPS into bar1 area (row GRID_H, left side)
            cv2.putText(frame, f"FPS {fps:.1f}", (10, GRID_H + 25),
                        FONT, 0.48, (80, 220, 80), 1, cv2.LINE_AA)

            cv2.imshow(win, frame)

            # Wait and handle keys
            delay = max(1, int(1000 / args.target_fps) - int(infer_ms))
            key   = cv2.waitKey(delay if not paused else 0) & 0xFF

            if key == ord("q") or key == 27:   # Q or ESC
                cv2.destroyAllWindows()
                return

            elif key == ord(" "):              # SPACE — toggle pause
                paused = not paused
                print("Paused" if paused else "Resumed")

            elif key == ord("s"):              # S — snapshot
                snap_name = snap_dir / f"{sc['name']}_frame{frame_i:03d}.png"
                cv2.imwrite(str(snap_name), frame)
                print(f"Snapshot saved: {snap_name}")

            elif key == ord("n"):              # N — next scene
                scene_idx = (scene_idx + 1) % len(val_scenes)
                break

            elif key == 81 or key == ord("a"): # left arrow — step back
                frame_i = max(0, frame_i - 1)
                paused  = True
                continue

            elif key == 83 or key == ord("d"): # right arrow — step forward
                pass   # will increment below

            if not paused:
                frame_i += 1
            # if paused, same frame re-renders on next waitKey(0)

        # Scene finished
        if not args.loop:
            scene_idx += 1
            if scene_idx >= len(val_scenes) and not args.all_scenes:
                break
            if scene_idx >= len(val_scenes):
                scene_idx = 0
        else:
            scene_idx = (scene_idx + 1) % len(val_scenes)

    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",    default="data/nuscenes")
    p.add_argument("--version",      default="v1.0-mini")
    p.add_argument("--checkpoint",   default="outputs/bev_mini/best.pth")
    p.add_argument("--scene_idx",    type=int,   default=0)
    p.add_argument("--all_scenes",   action="store_true")
    p.add_argument("--loop",         action="store_true",
                   help="Loop through scenes indefinitely")
    p.add_argument("--score_thresh", type=float, default=0.10)
    p.add_argument("--target_fps",   type=int,   default=5,
                   help="Target playback FPS (nuScenes is 2Hz annotation)")
    p.add_argument("--snapshot_dir", default="outputs/snapshots")
    main(p.parse_args())
