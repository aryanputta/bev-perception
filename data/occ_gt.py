"""
Ground-truth occupancy voxel generator for nuScenes.

For each sample:
  1. Create a (Z, Y, X) voxel grid initialized to 0 (free space)
  2. For each annotated 3D box, fill all voxels inside it with the class label
  3. Optionally compute per-voxel velocity from the box's velocity annotation

Grid convention:
  X = ego-forward,  Y = ego-left,  Z = ego-up
  Class 0 = free space
  Classes 1-10 = nuScenes detection classes
"""

import numpy as np
import torch
from pyquaternion import Quaternion


# nuScenes category → occupancy class index (0=free, 1-10 = objects)
NUSC_TO_OCC = {
    "vehicle.car":                        1,
    "vehicle.truck":                      2,
    "vehicle.construction":               3,
    "vehicle.bus.rigid":                  4,
    "vehicle.bus.bendy":                  4,
    "vehicle.trailer":                    5,
    "movable_object.barrier":             6,
    "vehicle.motorcycle":                 7,
    "vehicle.bicycle":                    8,
    "human.pedestrian.adult":             9,
    "human.pedestrian.child":             9,
    "human.pedestrian.wheelchair":        9,
    "human.pedestrian.stroller":          9,
    "human.pedestrian.personal_mobility": 9,
    "human.pedestrian.police_officer":    9,
    "human.pedestrian.construction_worker": 9,
    "movable_object.trafficcone":         10,
}


def make_occ_grid(boxes_ego, labels, velocities,
                  xbound, ybound, zbound,
                  with_flow=True):
    """
    Rasterize 3D bounding boxes into a dense occupancy + flow voxel grid.

    Args:
        boxes_ego:   (N, 7) [x, y, z, w, l, h, yaw] in ego frame
        labels:      (N,)   integer class labels (1-10, not 0)
        velocities:  (N, 2) [vx, vy] in ego frame
        xbound:      [x_min, x_max, x_step]
        ybound:      [y_min, y_max, y_step]
        zbound:      [z_min, z_max, z_step]
        with_flow:   also compute flow grid

    Returns:
        sem_gt:   (Z, Y, X)    int64 class labels
        flow_gt:  (2, Z, Y, X) float32 vx/vy  (zeros if with_flow=False)
    """
    Xn = int((xbound[1] - xbound[0]) / xbound[2])
    Yn = int((ybound[1] - ybound[0]) / ybound[2])
    Zn = int((zbound[1] - zbound[0]) / zbound[2])

    sem_gt  = np.zeros((Zn, Yn, Xn), dtype=np.int64)    # 0 = free
    flow_gt = np.zeros((2, Zn, Yn, Xn), dtype=np.float32)

    for i, (box, label, vel) in enumerate(zip(boxes_ego, labels, velocities)):
        x, y, z, w, l, h, yaw = box
        vx, vy = vel

        # Compute AABB of the rotated box for efficient iteration
        cos_a, sin_a = np.cos(yaw), np.sin(yaw)
        # Half-extents in local frame
        hl, hw, hh = l / 2, w / 2, h / 2
        # Corners in ego frame (X-forward, Y-left, Z-up)
        corners = np.array([
            [ hl,  hw], [ hl, -hw],
            [-hl,  hw], [-hl, -hw],
        ])
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        corners_ego = (R @ corners.T).T + np.array([x, y])

        x_min = corners_ego[:, 0].min() - 0.1
        x_max = corners_ego[:, 0].max() + 0.1
        y_min = corners_ego[:, 1].min() - 0.1
        y_max = corners_ego[:, 1].max() + 0.1
        z_min = z - hh - 0.1
        z_max = z + hh + 0.1

        # Voxel index range
        xi0 = max(0, int((x_min - xbound[0]) / xbound[2]))
        xi1 = min(Xn, int((x_max - xbound[0]) / xbound[2]) + 1)
        yi0 = max(0, int((y_min - ybound[0]) / ybound[2]))
        yi1 = min(Yn, int((y_max - ybound[0]) / ybound[2]) + 1)
        zi0 = max(0, int((z_min - zbound[0]) / zbound[2]))
        zi1 = min(Zn, int((z_max - zbound[0]) / zbound[2]) + 1)

        if xi0 >= xi1 or yi0 >= yi1 or zi0 >= zi1:
            continue

        # For each candidate voxel check if its center is inside the box
        xs = xbound[0] + (np.arange(xi0, xi1) + 0.5) * xbound[2]
        ys = ybound[0] + (np.arange(yi0, yi1) + 0.5) * ybound[2]
        zs = zbound[0] + (np.arange(zi0, zi1) + 0.5) * zbound[2]

        # Rotate voxel centers to box local frame
        gx, gy = np.meshgrid(xs - x, ys - y, indexing="ij")   # (xi1-xi0, yi1-yi0)
        local_x =  cos_a * gx + sin_a * gy
        local_y = -sin_a * gx + cos_a * gy

        inside_xy = (np.abs(local_x) <= hl) & (np.abs(local_y) <= hw)

        for zi, zv in enumerate(zs):
            if abs(zv - z) > hh:
                continue
            inside = inside_xy                               # (dX, dY)
            xi_range = slice(xi0, xi1)
            yi_range = slice(yi0, yi1)
            zi_real  = zi0 + zi

            # Only overwrite free voxels (don't occlude with lower-priority boxes)
            mask = inside & (sem_gt[zi_real, yi0:yi1, xi0:xi1].T == 0)
            sem_gt[zi_real, yi0:yi1, xi0:xi1] = np.where(
                mask.T, label, sem_gt[zi_real, yi0:yi1, xi0:xi1]
            )
            if with_flow:
                flow_gt[0, zi_real, yi0:yi1, xi0:xi1] = np.where(
                    mask.T, vx, flow_gt[0, zi_real, yi0:yi1, xi0:xi1]
                )
                flow_gt[1, zi_real, yi0:yi1, xi0:xi1] = np.where(
                    mask.T, vy, flow_gt[1, zi_real, yi0:yi1, xi0:xi1]
                )

    return sem_gt, flow_gt


def get_occ_gt_from_sample(nusc, sample, xbound, ybound, zbound,
                            with_flow=True):
    """
    Extract occupancy GT directly from a nuScenes sample dict.

    Returns:
        sem_gt:  torch.LongTensor  (Z, Y, X)
        flow_gt: torch.FloatTensor (2, Z, Y, X)
    """
    # Get ego pose for this sample (use LIDAR_TOP as reference)
    sd_tok   = sample["data"]["LIDAR_TOP"]
    sd       = nusc.get("sample_data", sd_tok)
    ego_pose = nusc.get("ego_pose", sd["ego_pose_token"])
    ego_rot   = Quaternion(ego_pose["rotation"]).inverse
    ego_trans = np.array(ego_pose["translation"])

    boxes_list, labels_list, vels_list = [], [], []

    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        cat = ann["category_name"]
        cls = NUSC_TO_OCC.get(cat)
        if cls is None:
            continue

        # Box in global frame
        box = nusc.get_box(ann_token)

        # Transform global → ego
        box.translate(-ego_trans)
        box.rotate(ego_rot)

        x, y, z = box.center
        w, l, h = box.wlh
        yaw = box.orientation.yaw_pitch_roll[0]

        # Velocity (m/s in ego frame) from nuScenes annotation
        velo_global = np.array(ann.get("velocity", [0.0, 0.0, 0.0])[:2])
        velo_ego = ego_rot.rotate(np.array([*velo_global, 0.0]))[:2]

        boxes_list.append([x, y, z, w, l, h, yaw])
        labels_list.append(cls)
        vels_list.append(velo_ego.tolist())

    if boxes_list:
        boxes  = np.array(boxes_list,  dtype=np.float32)
        labels = np.array(labels_list, dtype=np.int64)
        vels   = np.array(vels_list,   dtype=np.float32)
    else:
        boxes  = np.zeros((0, 7),  dtype=np.float32)
        labels = np.zeros((0,),    dtype=np.int64)
        vels   = np.zeros((0, 2),  dtype=np.float32)

    sem_gt, flow_gt = make_occ_grid(
        boxes, labels, vels, xbound, ybound, zbound, with_flow
    )
    return torch.from_numpy(sem_gt), torch.from_numpy(flow_gt)
