"""
nuScenes dataset loader for BEV 3D object detection.

Requires:
    pip install nuscenes-devkit

Dataset download:
    https://www.nuscenes.org/download  (mini split for quick experiments)

Usage:
    ds = NuScenesDataset(data_root="data/nuscenes", version="v1.0-mini", split="train")
"""

import os
import json
import numpy as np
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    from nuscenes.utils.data_classes import Box
    from pyquaternion import Quaternion
    HAS_NUSCENES = True
except ImportError:
    HAS_NUSCENES = False


CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
    "CAM_BACK_LEFT",
]

NUSCENES_CLASS_NAMES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]

NUSCENES_DETECTION_MAP = {
    "vehicle.car":                   "car",
    "vehicle.truck":                 "truck",
    "vehicle.construction":          "construction_vehicle",
    "vehicle.bus.rigid":             "bus",
    "vehicle.bus.bendy":             "bus",
    "vehicle.trailer":               "trailer",
    "movable_object.barrier":        "barrier",
    "vehicle.motorcycle":            "motorcycle",
    "vehicle.bicycle":               "bicycle",
    "human.pedestrian.adult":        "pedestrian",
    "human.pedestrian.child":        "pedestrian",
    "human.pedestrian.wheelchair":   "pedestrian",
    "human.pedestrian.stroller":     "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian",
    "human.pedestrian.police_officer":    "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "movable_object.trafficcone":    "traffic_cone",
}

# Image normalisation (ImageNet statistics)
_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]


class NuScenesDataset(Dataset):
    """
    Args:
        data_root:   path to nuScenes directory (contains 'v1.0-*' subfolder)
        version:     "v1.0-mini" | "v1.0-trainval" | "v1.0-test"
        split:       "train" | "val"
        image_size:  (H, W) to resize images to
        augment:     apply random flips and colour jitter during training
        grid_conf:   grid configuration (must match model)
    """

    def __init__(
        self,
        data_root,
        version="v1.0-mini",
        split="train",
        image_size=(256, 704),
        augment=False,
        grid_conf=None,
    ):
        assert HAS_NUSCENES, "pip install nuscenes-devkit pyquaternion"
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.augment = augment
        self.grid_conf = grid_conf or {
            "xbound": [-51.2, 51.2, 0.8],
            "ybound": [-51.2, 51.2, 0.8],
            "zbound": [-10.0, 10.0, 20.0],
            "dbound": [4.0, 45.0, 1.0],
        }

        self.nusc = NuScenes(version=version, dataroot=str(data_root), verbose=False)

        # Collect sample tokens for the requested split
        splits = create_splits_scenes()
        split_scenes = set(splits["mini_train" if split == "train" else "mini_val"]
                           if "mini" in version
                           else splits[split])

        self.samples = [
            s for s in self.nusc.sample
            if self.nusc.get("scene", s["scene_token"])["name"] in split_scenes
        ]

        H, W = image_size
        self.img_transform = T.Compose([
            T.Resize((H, W)),
            T.ToTensor(),
            T.Normalize(mean=_MEAN, std=_STD),
        ])

    # ──────────────────────────────────────────────────────────────────
    # Camera calibration helpers
    # ──────────────────────────────────────────────────────────────────

    def _get_camera_info(self, sample):
        """Returns per-camera dicts with image path and calibration matrices."""
        cam_info = {}
        for cam in CAMERAS:
            cam_token = sample["data"][cam]
            cam_data  = self.nusc.get("sample_data", cam_token)
            cs_record = self.nusc.get("calibrated_sensor",
                                      cam_data["calibrated_sensor_token"])
            ego_pose  = self.nusc.get("ego_pose", cam_data["ego_pose_token"])

            # Camera intrinsics
            K = np.array(cs_record["camera_intrinsic"], dtype=np.float32)   # (3,3)

            # Camera-to-ego rotation and translation
            cam_rot   = Quaternion(cs_record["rotation"]).rotation_matrix    # (3,3)
            cam_trans = np.array(cs_record["translation"], dtype=np.float32) # (3,)

            cam_info[cam] = {
                "img_path": str(self.data_root / cam_data["filename"]),
                "intrinsic": K,
                "cam2ego_rot": cam_rot.astype(np.float32),
                "cam2ego_trans": cam_trans,
            }
        return cam_info

    # ──────────────────────────────────────────────────────────────────
    # Ground-truth annotation helpers
    # ──────────────────────────────────────────────────────────────────

    def _get_gt_boxes(self, sample):
        """
        Returns GT boxes in ego frame as (N, 7) [x,y,z, w,l,h, yaw]
        and labels (N,) integer class indices.
        """
        boxes = []
        labels = []

        # nuScenes annotation → box in global frame
        sample_data_token = sample["data"]["CAM_FRONT"]
        sd = self.nusc.get("sample_data", sample_data_token)
        ego_pose = self.nusc.get("ego_pose", sd["ego_pose_token"])
        ego_rot  = Quaternion(ego_pose["rotation"])
        ego_trans = np.array(ego_pose["translation"])

        for ann_token in sample["anns"]:
            ann = self.nusc.get("sample_annotation", ann_token)
            cat = ann["category_name"]
            cls = NUSCENES_DETECTION_MAP.get(cat)
            if cls is None:
                continue
            label = NUSCENES_CLASS_NAMES.index(cls)

            box = self.nusc.get_box(ann_token)
            # Transform from global frame to ego frame
            box.translate(-ego_trans)
            box.rotate(ego_rot.inverse)

            # Extract 7-DOF [x,y,z, w,l,h, yaw]
            x, y, z = box.center
            w, l, h = box.wlh
            yaw = box.orientation.yaw_pitch_roll[0]

            boxes.append([x, y, z, w, l, h, yaw])
            labels.append(label)

        if boxes:
            return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)
        return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    # ──────────────────────────────────────────────────────────────────
    # Image augmentation
    # ──────────────────────────────────────────────────────────────────

    def _get_aug_matrices(self, flip=False):
        """Return (post_rot, post_trans) 3x3/3 matrices for image-space augmentation."""
        H, W = self.image_size
        post_rot   = np.eye(3, dtype=np.float32)
        post_trans = np.zeros(3, dtype=np.float32)
        if flip:
            # Horizontal flip: u → W-1-u  →  post_rot[0,0]=-1, post_trans[0]=W-1
            post_rot[0, 0] = -1
            post_trans[0]  = W - 1
        return post_rot, post_trans

    # ──────────────────────────────────────────────────────────────────
    # Dataset interface
    # ──────────────────────────────────────────────────────────────────

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        cam_info = self._get_camera_info(sample)
        gt_boxes, gt_labels = self._get_gt_boxes(sample)

        do_flip = self.augment and np.random.rand() > 0.5

        imgs      = []
        rots      = []
        trans     = []
        intrins   = []
        post_rots = []
        post_trans = []

        H, W = self.image_size

        for cam in CAMERAS:
            info = cam_info[cam]

            img = Image.open(info["img_path"]).convert("RGB")
            if do_flip:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img = self.img_transform(img)
            imgs.append(img)

            rots.append(torch.from_numpy(info["cam2ego_rot"]))
            trans.append(torch.from_numpy(info["cam2ego_trans"]))

            K = info["intrinsic"].copy()
            # Adjust intrinsics for resized image
            orig_W, orig_H = Image.open(info["img_path"]).size
            K[0] *= W / orig_W   # fx, cx
            K[1] *= H / orig_H   # fy, cy
            intrins.append(torch.from_numpy(K))

            pr, pt = self._get_aug_matrices(flip=do_flip)
            post_rots.append(torch.from_numpy(pr))
            post_trans.append(torch.from_numpy(pt))

        # Build heatmap targets (for training)
        heatmap_target, reg_masks, reg_targets = self._encode_gt(gt_boxes, gt_labels)

        return {
            "imgs":         torch.stack(imgs),           # (N, 3, H, W)
            "rots":         torch.stack(rots),            # (N, 3, 3)
            "trans":        torch.stack(trans),           # (N, 3)
            "intrins":      torch.stack(intrins),         # (N, 3, 3)
            "post_rots":    torch.stack(post_rots),       # (N, 3, 3)
            "post_trans":   torch.stack(post_trans),      # (N, 3)
            "gt_boxes":     torch.from_numpy(gt_boxes),   # (M, 7)
            "gt_labels":    torch.from_numpy(gt_labels),  # (M,)
            "heatmap_target": heatmap_target,             # (num_cls, Y, X)
            "reg_masks":    reg_masks,                    # (Y, X)
            "reg_targets":  reg_targets,                  # (Y, X, 8)
        }

    def _encode_gt(self, gt_boxes, gt_labels):
        """Encode GT boxes as CenterPoint Gaussian heatmaps + regression targets."""
        from models.head import draw_gaussian, gaussian_radius, NUSCENES_CLASSES, NUM_CLASSES

        xb, yb = self.grid_conf["xbound"], self.grid_conf["ybound"]
        Xn = int((xb[1] - xb[0]) / xb[2])
        Yn = int((yb[1] - yb[0]) / yb[2])
        dx, dy = xb[2], yb[2]

        heatmap = torch.zeros(NUM_CLASSES, Yn, Xn)
        reg_mask = torch.zeros(Yn, Xn)
        # reg targets: [offset_x, offset_y, height, log_w, log_l, log_h, sin_yaw, cos_yaw]
        reg_tgt  = torch.zeros(Yn, Xn, 8)

        for box, label in zip(gt_boxes, gt_labels):
            x, y, z, w, l, h, yaw = box
            xi = (x - xb[0]) / dx
            yi = (y - yb[0]) / dy

            if not (0 <= xi < Xn and 0 <= yi < Yn):
                continue

            xi_int, yi_int = int(xi), int(yi)
            r = gaussian_radius((max(1, int(l / dx)), max(1, int(w / dy))))
            draw_gaussian(heatmap[label], (xi_int, yi_int), r)

            reg_mask[yi_int, xi_int] = 1
            reg_tgt[yi_int, xi_int] = torch.tensor([
                xi - xi_int,        # sub-voxel offset x
                yi - yi_int,        # sub-voxel offset y
                z,                  # height
                np.log(max(w, 1e-3)),
                np.log(max(l, 1e-3)),
                np.log(max(h, 1e-3)),
                np.sin(yaw),
                np.cos(yaw),
            ])

        return heatmap, reg_mask, reg_tgt
