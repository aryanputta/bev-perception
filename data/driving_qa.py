"""
Driving QA dataset — generates VLM fine-tuning pairs from nuScenes annotations.

For each nuScenes sample, auto-generates question-answer pairs using:
  - GT 3D bounding boxes (what objects are present)
  - Ego velocity (is the vehicle moving?)
  - Scene metadata (location, weather from log)
  - Future waypoints (what should happen next)

Output format: HuggingFace Dataset compatible for SFT with TRL/PEFT.

Usage:
    ds = DrivingQADataset(nusc, split="train")
    item = ds[0]
    # item["messages"]: list of {role, content} for chat fine-tuning
    # item["images"]:   list of PIL Images (6 cameras)
"""

import json
import random
import numpy as np
from pathlib import Path
from PIL import Image
from typing import List, Dict, Optional

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

from models.occ_head import OCC_CLASSES
from models.vlm_interface import SYSTEM_PROMPT

CAMERAS = [
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",  "CAM_BACK",  "CAM_BACK_RIGHT",
]

NUSC_TO_LABEL = {
    "vehicle.car":          "car",
    "vehicle.truck":        "truck",
    "vehicle.construction": "construction vehicle",
    "vehicle.bus.rigid":    "bus",
    "vehicle.bus.bendy":    "bus",
    "vehicle.trailer":      "trailer",
    "movable_object.barrier": "barrier",
    "vehicle.motorcycle":   "motorcycle",
    "vehicle.bicycle":      "bicycle",
    "human.pedestrian.adult":  "pedestrian",
    "human.pedestrian.child":  "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "movable_object.trafficcone": "traffic cone",
}


def _direction(x, y):
    """Convert ego-frame (x=forward, y=left) position to English direction."""
    angle = np.degrees(np.arctan2(y, x))
    dist  = np.sqrt(x**2 + y**2)
    if dist < 1.0:
        return "very close"
    dirs = ["ahead", "ahead-left", "left", "behind-left",
            "behind", "behind-right", "right", "ahead-right"]
    idx = int((angle + 202.5) / 45) % 8
    d_str = f"{dist:.0f}m {dirs[idx]}"
    return d_str


def generate_qa_pairs(nusc, sample) -> List[Dict]:
    """
    Generate multiple QA pairs for one nuScenes sample.

    Returns list of {question, answer} dicts.
    """
    from pyquaternion import Quaternion

    # Get ego pose
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    ego_pose  = nusc.get("ego_pose", sd["ego_pose_token"])
    ego_rot   = Quaternion(ego_pose["rotation"]).inverse
    ego_trans = np.array(ego_pose["translation"])

    # Parse annotations
    objects = []
    for ann_token in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        label = NUSC_TO_LABEL.get(ann["category_name"])
        if label is None:
            continue
        box = nusc.get_box(ann_token)
        box.translate(-ego_trans)
        box.rotate(ego_rot)
        x, y, z = box.center
        objects.append({"label": label, "x": x, "y": y, "z": z,
                        "dist": np.sqrt(x**2 + y**2)})

    objects.sort(key=lambda o: o["dist"])

    qa_pairs = []

    # ── Q1: What objects are visible? ─────────────────────────────────
    if objects:
        obj_strs = [f"{o['label']} {_direction(o['x'], o['y'])}"
                    for o in objects[:8]]
        answer = "I can see: " + ", ".join(obj_strs) + "."
    else:
        answer = "The road appears clear with no annotated obstacles nearby."
    qa_pairs.append({
        "question": "What objects are visible around the vehicle?",
        "answer":   answer,
    })

    # ── Q2: What is the most dangerous object? ────────────────────────
    dynamic = [o for o in objects if o["label"] in
               ("pedestrian", "cyclist", "motorcycle", "bicycle")]
    close   = [o for o in objects if o["dist"] < 10]
    dangerous = (dynamic or close or objects)[:1]

    if dangerous:
        o = dangerous[0]
        answer = (f"The most critical object is a {o['label']} "
                  f"{_direction(o['x'], o['y'])} ({o['dist']:.1f}m away). "
                  f"{'Pedestrians require extra caution.' if o['label'] == 'pedestrian' else ''}")
    else:
        answer = "No immediate hazards detected. The scene appears safe."
    qa_pairs.append({
        "question": "What is the most dangerous object or situation in this scene?",
        "answer":   answer,
    })

    # ── Q3: Is the road ahead clear? ─────────────────────────────────
    ahead = [o for o in objects if o["x"] > 0 and o["dist"] < 30
             and abs(o["y"]) < 4]  # roughly in ego lane
    if ahead:
        o = ahead[0]
        answer = (f"No, there is a {o['label']} {o['dist']:.1f}m ahead. "
                  f"The vehicle should slow down or change lanes if safe.")
    else:
        answer = "Yes, the road ahead appears clear within 30m."
    qa_pairs.append({
        "question": "Is the road ahead clear for the vehicle to continue?",
        "answer":   answer,
    })

    # ── Q4: Recommended action ────────────────────────────────────────
    if ahead and ahead[0]["dist"] < 10:
        action = "brake immediately"
    elif ahead and ahead[0]["dist"] < 20:
        action = "slow down and prepare to stop"
    elif dynamic and min(o["dist"] for o in dynamic) < 15:
        action = "slow down — dynamic obstacle nearby"
    else:
        action = "continue at current speed while monitoring surroundings"
    answer = f"Recommended action: {action}."
    qa_pairs.append({
        "question": "What driving action should the vehicle take next?",
        "answer":   answer,
    })

    # ── Q5: Object count by class ─────────────────────────────────────
    from collections import Counter
    counts = Counter(o["label"] for o in objects)
    if counts:
        count_str = ", ".join(f"{v} {k}{'s' if v>1 else ''}"
                              for k, v in counts.most_common())
        answer = f"Object breakdown: {count_str}."
    else:
        answer = "No objects detected in the annotated range."
    qa_pairs.append({
        "question": "How many objects of each type are visible?",
        "answer":   answer,
    })

    return qa_pairs


class DrivingQADataset:
    """
    VLM fine-tuning dataset built from nuScenes annotations.

    Each item is a dict compatible with TRL's SFTTrainer:
        {
          "messages": [{"role": "system", "content": ...},
                       {"role": "user",   "content": [image_tokens + question]},
                       {"role": "assistant", "content": answer}],
          "images":   [PIL_img, PIL_img, ...]   # 6 cameras
        }
    """

    def __init__(self, nusc: NuScenes, split: str = "train",
                 image_size=(256, 704), pairs_per_sample: int = 2):
        self.nusc = nusc
        self.image_size = image_size
        self.pairs_per_sample = pairs_per_sample

        splits = create_splits_scenes()
        version = nusc.version
        split_key = f"mini_{split}" if "mini" in version else split
        split_scenes = set(splits.get(split_key, []))

        self.samples = [
            s for s in nusc.sample
            if nusc.get("scene", s["scene_token"])["name"] in split_scenes
        ]

        # Pre-generate all QA pairs
        self.items = []
        for sample in self.samples:
            qa = generate_qa_pairs(nusc, sample)
            random.shuffle(qa)
            for pair in qa[:pairs_per_sample]:
                self.items.append({"sample": sample, "qa": pair})

    def _load_cameras(self, sample) -> List[Image.Image]:
        H, W = self.image_size
        imgs = []
        for cam in CAMERAS:
            sd = self.nusc.get("sample_data", sample["data"][cam])
            path = Path(self.nusc.dataroot) / sd["filename"]
            img = Image.open(path).convert("RGB").resize((W, H))
            imgs.append(img)
        return imgs

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item   = self.items[idx]
        sample = item["sample"]
        qa     = item["qa"]
        images = self._load_cameras(sample)

        # Build Qwen2-VL multi-image message format
        cam_labels = ["Front-Left", "Front", "Front-Right",
                      "Back-Left",  "Back",  "Back-Right"]
        user_content = []
        for label, img in zip(cam_labels, images):
            user_content.append({"type": "text",  "text": f"[{label}]"})
            user_content.append({"type": "image", "image": img})
        user_content.append({"type": "text", "text": qa["question"]})

        return {
            "messages": [
                {"role": "system",    "content": SYSTEM_PROMPT},
                {"role": "user",      "content": user_content},
                {"role": "assistant", "content": qa["answer"]},
            ],
            "images": images,
            "question": qa["question"],
            "answer":   qa["answer"],
        }

    def save_jsonl(self, path: str, n: int = None):
        """Save QA pairs as JSONL for offline inspection."""
        items = self.items[:n] if n else self.items
        with open(path, "w") as f:
            for item in items:
                f.write(json.dumps({
                    "question": item["qa"]["question"],
                    "answer":   item["qa"]["answer"],
                }) + "\n")
        print(f"Saved {len(items)} QA pairs to {path}")
