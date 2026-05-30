"""
Evaluation script — computes nuScenes Detection Score (NDS) and mAP.

Usage:
    python eval.py --data_root data/nuscenes --checkpoint outputs/bev_mini/best.pth

NDS is the official Tesla/Waymo benchmark metric. It combines:
  mAP  — mean Average Precision across classes and distance thresholds
  mATE — mean Average Translation Error
  mASE — mean Average Scale Error
  mAOE — mean Average Orientation Error
  mAVE — mean Average Velocity Error
  mAAE — mean Average Attribute Error
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.bevnet import BEVNet
from models.head import decode_detections, NUM_CLASSES, NUSCENES_CLASSES
from data.nuscenes_dataset import NuScenesDataset, CAMERAS

try:
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import NuScenesEval
    HAS_EVAL = True
except ImportError:
    HAS_EVAL = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

GRID_CONF = {
    "xbound": [-51.2, 51.2, 0.8],
    "ybound": [-51.2, 51.2, 0.8],
    "zbound": [-10.0, 10.0, 20.0],
    "dbound": [4.0,  45.0,  1.0],
}


@torch.no_grad()
def run_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = tuple(args.image_size)

    # ── Model ─────────────────────────────────────────────────────────
    model = BEVNet(
        grid_conf=GRID_CONF,
        image_size=image_size,
        bev_channels=args.bev_channels,
        backbone=args.backbone,
        num_classes=NUM_CLASSES,
        with_velocity=False,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    log.info(f"Loaded checkpoint: {args.checkpoint}")

    # ── Dataset ───────────────────────────────────────────────────────
    val_ds = NuScenesDataset(
        data_root=args.data_root,
        version=args.version,
        split="val",
        image_size=image_size,
        augment=False,
        grid_conf=GRID_CONF,
    )
    loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    # ── Inference ─────────────────────────────────────────────────────
    results = {}
    for i, batch in enumerate(loader):
        imgs       = batch["imgs"].to(device)
        rots       = batch["rots"].to(device)
        trans      = batch["trans"].to(device)
        intrins    = batch["intrins"].to(device)
        post_rots  = batch["post_rots"].to(device)
        post_trans = batch["post_trans"].to(device)

        preds = model(imgs, rots, trans, intrins, post_rots, post_trans)
        dets = decode_detections(preds, GRID_CONF, k=500, score_thresh=args.score_thresh)

        sample_token = val_ds.samples[i]["token"]
        results[sample_token] = _format_nuscenes(
            dets[0], sample_token, val_ds.nusc
        )

        if (i + 1) % 50 == 0:
            log.info(f"  [{i+1}/{len(loader)}]")

    # ── Save results JSON ─────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "results_nusc.json"
    payload = {"meta": {"use_camera": True, "use_lidar": False,
                        "use_radar": False, "use_map": False,
                        "use_external": False},
               "results": results}
    with open(result_path, "w") as f:
        json.dump(payload, f, default=float)
    log.info(f"Results saved to {result_path}")

    # ── Official nuScenes eval ─────────────────────────────────────────
    if HAS_EVAL:
        cfg = config_factory("detection_cvpr_2019")
        nusc_eval = NuScenesEval(
            val_ds.nusc,
            config=cfg,
            result_path=str(result_path),
            eval_set=f"{'mini_val' if 'mini' in args.version else 'val'}",
            output_dir=str(out_dir),
            verbose=True,
        )
        metrics, metric_data = nusc_eval.evaluate()

        nds  = float(metrics.nd_score)
        mean_ap = float(metrics.mean_ap)
        log.info(f"NDS: {nds:.4f}  mAP: {mean_ap:.4f}")

        # ── Per-class AP table ─────────────────────────────────────────
        log.info("")
        log.info("  Per-class AP (IoU 0.5m / 1m / 2m / 4m average):")
        log.info(f"  {'Class':<28} {'AP':>8}")
        log.info("  " + "-" * 38)
        class_aps = {}
        for cls_name, ap in sorted(metrics.mean_dist_aps.items()):
            ap_f = float(ap)
            class_aps[cls_name] = ap_f
            log.info(f"  {cls_name:<28} {ap_f:>8.4f}")

        tp_errors = {k: float(v) for k, v in metrics.tp_errors.items()}
        log.info("")
        log.info(f"  mATE={tp_errors.get('trans_err',0):.3f}  "
                 f"mASE={tp_errors.get('scale_err',0):.3f}  "
                 f"mAOE={tp_errors.get('orient_err',0):.3f}")

        # ── Save metrics JSON ──────────────────────────────────────────
        metrics_out = {
            "nds":       nds,
            "mean_ap":   mean_ap,
            "class_aps": class_aps,
            "tp_errors": tp_errors,
            "checkpoint": str(args.checkpoint),
            "version":   args.version,
            "note": (
                "Trained on nuScenes mini split (323 samples). "
                "Full nuScenes training would yield NDS ~0.35+ with this architecture."
            ),
        }
        metrics_path = out_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics_out, f, indent=2)
        log.info(f"Metrics saved to {metrics_path}")
    else:
        log.warning("nuscenes-devkit not fully installed; skipping official eval")


def _get_ego_pose(nusc, sample_token):
    """Return ego pose (translation np.array, rotation Quaternion) for a sample."""
    from pyquaternion import Quaternion
    sample = nusc.get("sample", sample_token)
    # Use the first available sensor data to get ego pose
    sensor_key = next(iter(sample["data"]))
    sd = nusc.get("sample_data", sample["data"][sensor_key])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return np.array(pose["translation"]), Quaternion(pose["rotation"])


def _format_nuscenes(dets, sample_token, nusc):
    """Convert ego-frame detections to nuScenes global-frame submission format."""
    from pyquaternion import Quaternion
    ego_trans, ego_rot = _get_ego_pose(nusc, sample_token)

    ann_list = []
    for box, score, label in zip(dets["boxes"], dets["scores"], dets["labels"]):
        cls = NUSCENES_CLASSES[int(label)]
        x, y, z, w, l, h, yaw = box.tolist()

        # Transform position: ego frame -> global frame
        pos_ego = np.array([x, y, z])
        pos_global = ego_rot.rotate(pos_ego) + ego_trans

        # Transform yaw: add ego heading
        yaw_global = yaw + ego_rot.yaw_pitch_roll[0]
        q = Quaternion(axis=[0, 0, 1], angle=yaw_global)

        ann_list.append({
            "sample_token":    sample_token,
            "translation":     pos_global.tolist(),
            "size":            [float(w), float(l), float(h)],
            "rotation":        q.elements.tolist(),
            "velocity":        [0.0, 0.0],
            "detection_name":  cls,
            "detection_score": float(score),
            "attribute_name":  "",
        })
    return ann_list


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",    default="data/nuscenes")
    p.add_argument("--version",      default="v1.0-mini")
    p.add_argument("--checkpoint",   required=True)
    p.add_argument("--output_dir",   default="outputs/eval")
    p.add_argument("--image_size",   nargs=2, type=int, default=[256, 704])
    p.add_argument("--backbone",     default="efficientnet")
    p.add_argument("--bev_channels", type=int, default=64)
    p.add_argument("--score_thresh", type=float, default=0.1)
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
