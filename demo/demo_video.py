"""
BEV Tracking Demo — generates an MP4 video for a nuScenes scene.

Layout per frame:
  ┌──────────┬──────────┬──────────┐
  │ FRONT_L  │  FRONT   │ FRONT_R  │
  ├──────────┼──────────┼──────────┤
  │  BACK_L  │   BACK   │  BACK_R  │
  └──────────┴──────────┴──────────┘
                  +
  ┌──────────────────────────────────┐
  │        BEV + tracking            │
  └──────────────────────────────────┘

Usage:
    python demo/demo_video.py \
        --data_root data/nuscenes \
        --checkpoint outputs/bev_mini/best.pth \
        --scene_idx 0 \
        --output demo_scene0.mp4

    # Run on all scenes:
    python demo/demo_video.py --all_scenes --output demo_all.mp4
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

from models.bevnet import BEVNet
from models.head import decode_detections, NUM_CLASSES, NUSCENES_CLASSES
from models.tracker import BEVTracker

# ── Colours ──────────────────────────────────────────────────────────────────
PALETTE = [
    (255, 100,  50),   # car          — orange
    (255, 200,  50),   # truck        — yellow
    (200,  50, 200),   # construction — purple
    ( 50, 200, 255),   # bus          — cyan
    (100, 255, 100),   # trailer      — green
    (160, 160, 160),   # barrier      — grey
    (255, 255,  50),   # motorcycle   — bright yellow
    ( 50, 255, 200),   # bicycle      — teal
    (255,  50,  50),   # pedestrian   — red
    (255, 160,  50),   # traffic_cone — amber
]

CAMERAS = [
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",  "CAM_BACK",  "CAM_BACK_RIGHT",
]

GRID_CONF = {
    "xbound": [-51.2, 51.2, 0.8],
    "ybound": [-51.2, 51.2, 0.8],
    "zbound": [-10.0, 10.0, 20.0],
    "dbound": [4.0, 45.0, 1.0],
}

_MEAN = np.array([0.485, 0.456, 0.406])
_STD  = np.array([0.229, 0.224, 0.225])

IMG_H, IMG_W = 256, 704


# ── Drawing helpers ───────────────────────────────────────────────────────────

def draw_bev_box(canvas, box, color, track_id=None, xbound=(-51.2, 51.2),
                 ybound=(-51.2, 51.2), bev_px=640):
    """Draw a rotated BEV box onto a square canvas (bev_px × bev_px)."""
    x, y, z, w, l, h, yaw = box[:7]
    scale_x = bev_px / (xbound[1] - xbound[0])
    scale_y = bev_px / (ybound[1] - ybound[0])

    # Convert ego coords to pixel coords (y flipped — ego-x is up in image)
    def to_px(ex, ey):
        px = int((ex - xbound[0]) * scale_x)
        py = int(bev_px - (ey - ybound[0]) * scale_y)
        return px, py

    cos_a, sin_a = np.cos(yaw), np.sin(yaw)
    corners = np.array([[ l/2,  w/2],
                        [-l/2,  w/2],
                        [-l/2, -w/2],
                        [ l/2, -w/2]])
    R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    corners = (R @ corners.T).T + np.array([x, y])
    pts = np.array([to_px(cx, cy) for cx, cy in corners], dtype=np.int32)

    cv2.polylines(canvas, [pts], True, color, 2, cv2.LINE_AA)

    # Heading arrow
    front = to_px(x + cos_a * l / 2, y + sin_a * l / 2)
    ctr   = to_px(x, y)
    cv2.arrowedLine(canvas, ctr, front, color, 2, tipLength=0.3)

    if track_id is not None:
        cv2.putText(canvas, str(track_id), to_px(x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def make_bev_canvas(tracks, xbound, ybound, bev_px=640):
    """Black BEV canvas with grid + ego marker + tracked boxes."""
    canvas = np.zeros((bev_px, bev_px, 3), dtype=np.uint8)

    # Grid lines every 10m
    scale_x = bev_px / (xbound[1] - xbound[0])
    scale_y = bev_px / (ybound[1] - ybound[0])
    for v in range(int(xbound[0]), int(xbound[1]) + 1, 10):
        px = int((v - xbound[0]) * scale_x)
        cv2.line(canvas, (px, 0), (px, bev_px), (30, 30, 30), 1)
    for v in range(int(ybound[0]), int(ybound[1]) + 1, 10):
        py = int(bev_px - (v - ybound[0]) * scale_y)
        cv2.line(canvas, (0, py), (bev_px, py), (30, 30, 30), 1)

    # Ego vehicle
    ctr = (bev_px // 2, bev_px // 2)
    cv2.drawMarker(canvas, ctr, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    cv2.circle(canvas, ctr, 6, (0, 255, 0), -1)

    # Range rings
    for r_m in [10, 25, 50]:
        r_px = int(r_m * scale_x)
        cv2.circle(canvas, ctr, r_px, (40, 40, 40), 1)

    for t in tracks:
        if not t["confirmed"]:
            continue
        color = PALETTE[t["label"] % len(PALETTE)]
        draw_bev_box(canvas, t["box"], color, t["id"],
                     xbound=xbound, ybound=ybound, bev_px=bev_px)

    # Legend
    for i, cls in enumerate(NUSCENES_CLASSES):
        c = PALETTE[i]
        y0 = 10 + i * 18
        cv2.rectangle(canvas, (8, y0), (20, y0 + 12), c, -1)
        cv2.putText(canvas, cls, (25, y0 + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1, cv2.LINE_AA)

    return canvas


def annotate_camera_img(img_bgr, tracks_2d):
    """Draw 2D track boxes on a camera image (tracks_2d: list of (bbox_xyxy, label, id))."""
    for bbox, label, tid in tracks_2d:
        if bbox is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = PALETTE[label % len(PALETTE)]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img_bgr, f"{NUSCENES_CLASSES[label]} #{tid}",
                    (x1, max(y1 - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return img_bgr


# ── Data loading ──────────────────────────────────────────────────────────────

IMG_TRANSFORM = T.Compose([
    T.Resize((IMG_H, IMG_W)),
    T.ToTensor(),
    T.Normalize(mean=_MEAN.tolist(), std=_STD.tolist()),
])


def load_sample(nusc, sample, device):
    """Load one nuScenes sample into model-ready tensors."""
    imgs, rots, trans, intrins, post_rots, post_trans = [], [], [], [], [], []

    for cam in CAMERAS:
        sd_token = sample["data"][cam]
        sd = nusc.get("sample_data", sd_token)
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])

        img_path = Path(nusc.dataroot) / sd["filename"]
        img = Image.open(img_path).convert("RGB")
        orig_W, orig_H = img.size
        img_t = IMG_TRANSFORM(img)
        imgs.append(img_t)

        K = np.array(cs["camera_intrinsic"], dtype=np.float32)
        K[0] *= IMG_W / orig_W
        K[1] *= IMG_H / orig_H
        intrins.append(torch.from_numpy(K))

        rot = Quaternion(cs["rotation"]).rotation_matrix.astype(np.float32)
        t   = np.array(cs["translation"], dtype=np.float32)
        rots.append(torch.from_numpy(rot))
        trans.append(torch.from_numpy(t))

        post_rots.append(torch.eye(3))
        post_trans.append(torch.zeros(3))

    def stack(lst): return torch.stack(lst).unsqueeze(0).to(device)

    return (stack(imgs), stack(rots), stack(trans),
            stack(intrins), stack(post_rots), stack(post_trans))


def load_raw_camera_imgs(nusc, sample):
    """Return list of 6 BGR OpenCV images for display."""
    out = []
    for cam in CAMERAS:
        sd = nusc.get("sample_data", sample["data"][cam])
        path = str(Path(nusc.dataroot) / sd["filename"])
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((900, 1600, 3), dtype=np.uint8)
        out.append(cv2.resize(img, (IMG_W, IMG_H)))
    return out


# ── Main demo ─────────────────────────────────────────────────────────────────

def render_scene(nusc, scene, model, tracker, device, args):
    """Render one scene to a list of BGR frames."""
    tracker.reset()

    xbound = GRID_CONF["xbound"]
    ybound = GRID_CONF["ybound"]

    # Collect ordered sample tokens
    tokens = []
    tok = scene["first_sample_token"]
    while tok:
        s = nusc.get("sample", tok)
        tokens.append(tok)
        tok = s["next"]

    frames = []
    for tok in tokens:
        sample = nusc.get("sample", tok)

        # ── Model inference ───────────────────────────────────────────
        imgs_t, rots, trans, intrins, pr, pt = load_sample(nusc, sample, device)
        with torch.no_grad():
            preds = model(imgs_t, rots, trans, intrins, pr, pt)
        dets = decode_detections(preds, GRID_CONF,
                                 k=300, score_thresh=args.score_thresh)[0]

        boxes  = dets["boxes"]    # (N, 7)
        scores = dets["scores"]
        labels = dets["labels"].astype(int)

        # ── Track ─────────────────────────────────────────────────────
        tracks = tracker.update(boxes, scores, labels)

        # ── BEV canvas ────────────────────────────────────────────────
        bev_px = 640
        bev_canvas = make_bev_canvas(tracks, xbound, ybound, bev_px)

        # ── Camera images ─────────────────────────────────────────────
        cam_imgs = load_raw_camera_imgs(nusc, sample)
        # (no 2D projection here — full 3D→2D projection is optional extra)
        cam_grid = np.concatenate([
            np.concatenate(cam_imgs[:3], axis=1),
            np.concatenate(cam_imgs[3:], axis=1),
        ], axis=0)  # (2*IMG_H, 3*IMG_W, 3)

        # Resize cam grid to match BEV width
        target_w = bev_px
        cam_h = int(cam_grid.shape[0] * target_w / cam_grid.shape[1])
        cam_grid = cv2.resize(cam_grid, (target_w, cam_h))

        # Annotate: class count overlay
        num_confirmed = sum(1 for t in tracks if t["confirmed"])
        cv2.putText(cam_grid, f"Tracks: {num_confirmed}  Dets: {len(boxes)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)

        scene_name = scene["name"]
        cv2.putText(bev_canvas, scene_name, (10, bev_px - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        # Stack: cameras on top, BEV below (both same width)
        frame = np.concatenate([cam_grid, bev_canvas], axis=0)
        frames.append(frame)

    return frames


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────
    model = BEVNet(
        grid_conf=GRID_CONF,
        image_size=(IMG_H, IMG_W),
        bev_channels=64,
        backbone="efficientnet",
        num_classes=NUM_CLASSES,
        with_velocity=False,
    ).to(device)

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        epoch = ckpt.get("epoch", "?")
        val   = ckpt.get("val_loss", float("nan"))
        print(f"Loaded checkpoint (epoch={epoch}, val_loss={val:.4f})")
    else:
        print("WARNING: No checkpoint found — running with random weights")
    model.eval()

    tracker = BEVTracker(max_age=3, min_hits=2, dist_threshold=4.0)

    # ── Load nuScenes ─────────────────────────────────────────────────
    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    splits = create_splits_scenes()
    split_key = "mini_val" if "mini" in args.version else "val"
    val_scenes = {s["name"]: s for s in nusc.scene
                  if s["name"] in splits[split_key]}

    if args.all_scenes:
        scene_list = list(val_scenes.values())
    else:
        scene_list = [list(val_scenes.values())[args.scene_idx]]

    print(f"Rendering {len(scene_list)} scene(s)...")

    # ── Collect all frames ────────────────────────────────────────────
    all_frames = []
    for sc in scene_list:
        print(f"  Scene: {sc['name']}")
        frames = render_scene(nusc, sc, model, tracker, device, args)
        all_frames.extend(frames)
        print(f"    → {len(frames)} frames")

    if not all_frames:
        print("No frames rendered.")
        return

    # ── Write video ───────────────────────────────────────────────────
    H, W = all_frames[0].shape[:2]
    out_path = str(args.output)
    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (W, H),
    )
    for f in all_frames:
        writer.write(f)
    writer.release()
    print(f"\nSaved: {out_path}  ({len(all_frames)} frames @ {args.fps} fps)")
    print(f"Resolution: {W}×{H}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",    default="data/nuscenes")
    p.add_argument("--version",      default="v1.0-mini")
    p.add_argument("--checkpoint",   default="outputs/bev_mini/best.pth")
    p.add_argument("--output",       default="demo_scene.mp4")
    p.add_argument("--scene_idx",    type=int,   default=0)
    p.add_argument("--all_scenes",   action="store_true")
    p.add_argument("--fps",          type=int,   default=2,
                   help="nuScenes annotates at 2Hz so 2fps = real-time")
    p.add_argument("--score_thresh", type=float, default=0.15)
    main(p.parse_args())
