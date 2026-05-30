"""
Visualize BEV predictions on a single nuScenes sample.

Usage:
    python scripts/visualize.py \
        --data_root data/nuscenes \
        --checkpoint outputs/bev_mini/best.pth \
        --sample_idx 0 \
        --output vis_sample.png
"""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from models.bevnet import BEVNet
from models.head import decode_detections, NUM_CLASSES
from data.nuscenes_dataset import NuScenesDataset
from utils.vis import save_debug_figure

GRID_CONF = {
    "xbound": [-51.2, 51.2, 0.8],
    "ybound": [-51.2, 51.2, 0.8],
    "zbound": [-10.0, 10.0, 20.0],
    "dbound": [4.0,  45.0,  1.0],
}


@torch.no_grad()
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = tuple(args.image_size)

    model = BEVNet(
        grid_conf=GRID_CONF,
        image_size=image_size,
        bev_channels=64,
        backbone="efficientnet",
        num_classes=NUM_CLASSES,
        with_velocity=False,
    ).to(device)

    if args.checkpoint and Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint — running with random weights (for shape/pipeline test)")

    model.eval()

    ds = NuScenesDataset(
        data_root=args.data_root,
        version=args.version,
        split="val",
        image_size=image_size,
        augment=False,
        grid_conf=GRID_CONF,
    )

    batch = ds[args.sample_idx]
    # Add batch dim
    imgs       = batch["imgs"].unsqueeze(0).to(device)
    rots       = batch["rots"].unsqueeze(0).to(device)
    trans      = batch["trans"].unsqueeze(0).to(device)
    intrins    = batch["intrins"].unsqueeze(0).to(device)
    post_rots  = batch["post_rots"].unsqueeze(0).to(device)
    post_trans = batch["post_trans"].unsqueeze(0).to(device)

    preds = model(imgs, rots, trans, intrins, post_rots, post_trans)
    dets  = decode_detections(preds, GRID_CONF, k=200, score_thresh=args.score_thresh)[0]

    # BEV heatmap (max over classes)
    bev_heatmap = preds["heatmap"][0].cpu().numpy()   # (C, Y, X)

    gt_boxes  = batch["gt_boxes"].numpy()
    gt_labels = batch["gt_labels"].numpy()

    save_debug_figure(
        imgs=batch["imgs"],
        bev_feat=torch.from_numpy(bev_heatmap),
        pred_boxes=dets["boxes"],
        pred_scores=dets["scores"],
        pred_labels=dets["labels"],
        gt_boxes=gt_boxes,
        gt_labels=gt_labels,
        grid_conf=GRID_CONF,
        save_path=args.output,
        score_thresh=args.score_thresh,
    )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",    default="data/nuscenes")
    p.add_argument("--version",      default="v1.0-mini")
    p.add_argument("--checkpoint",   default="")
    p.add_argument("--sample_idx",   type=int, default=0)
    p.add_argument("--output",       default="vis_sample.png")
    p.add_argument("--image_size",   nargs=2, type=int, default=[256, 704])
    p.add_argument("--score_thresh", type=float, default=0.1)
    main(p.parse_args())
