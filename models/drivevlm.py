"""
DriveVLM-mini — Full end-to-end driving system.

Pipeline:
  6 cameras
    ├─► EfficientNet backbone
    ├─► Lift-Splat-Shoot → BEV features
    │       ├─► CenterPoint head      → 3D detections
    │       ├─► Occupancy head        → semantic voxel grid + flow
    │       └─► [optional] Language conditioner ← VLM hidden states
    │                   └─► Trajectory planner  → 6 future waypoints
    └─► VLM (Qwen2-VL-2B, 4-bit)
            └─► Scene caption + Q&A answers

This is the architecture that bridges:
  - Perception (Tesla Autopilot)
  - Reasoning  (Tesla world model / FSD v12 language interface)
  - Planning   (trajectory from occupancy)
  - Inference  (VLM compressed KV cache — connects to kv-compress-safety project)

Usage:
    model = DriveVLMini(use_vlm=True, use_occ=True, use_planner=True)
    out   = model.forward_full(imgs, rots, trans, intrins, pr, pt, cam_pils)
    print(out["caption"])
    print(out["waypoints"])
"""

import torch
import torch.nn as nn
from PIL import Image
from typing import List, Optional, Dict

from models.backbone import EfficientNetBackbone
from models.lss import LiftSplat
from models.bev_encoder import BEVEncoder
from models.head import CenterPointHead, NUM_CLASSES
from models.occ_head import OccupancyHead, NUM_OCC_CLASSES
from models.trajectory_planner import TrajectoryPlanner
from models.language_conditioner import LanguageConditionedBEV


GRID_CONF = {
    "xbound": [-51.2, 51.2, 0.8],
    "ybound": [-51.2, 51.2, 0.8],
    "zbound": [-10.0, 10.0, 20.0],
    "dbound": [4.0, 45.0, 1.0],
}
OCC_CONF = {
    "num_z": 16,
    "voxel_channels": 64,
    "with_flow": True,
}


class DriveVLMini(nn.Module):
    """
    DriveVLM-mini: perception + language reasoning + planning in one model.

    Args:
        grid_conf:      BEV grid config
        image_size:     (H, W)
        bev_channels:   LSS output channels
        use_vlm:        load and use VLM for language conditioning + QA
        use_occ:        enable occupancy head
        use_planner:    enable trajectory planner
        vlm_model_id:   which VLM to load ("qwen2vl-2b", "qwen2vl-7b", ...)
        vlm_dim:        hidden dim of chosen VLM (Qwen2-VL-2B = 1536)
    """

    def __init__(
        self,
        grid_conf=None,
        image_size=(256, 704),
        bev_channels=64,
        use_vlm=True,
        use_occ=True,
        use_planner=True,
        vlm_model_id="qwen2vl-2b",
        vlm_dim=1536,
    ):
        super().__init__()
        self.grid_conf   = grid_conf or GRID_CONF
        self.use_vlm     = use_vlm
        self.use_occ     = use_occ
        self.use_planner = use_planner

        # ── Shared perception backbone ─────────────────────────────────
        self.backbone = EfficientNetBackbone(pretrained=True)
        img_ch = self.backbone.out_channels

        self.lss = LiftSplat(
            in_channels=img_ch,
            out_channels=bev_channels,
            grid_conf=self.grid_conf,
            image_size=image_size,
            downsample=16,
        )
        enc_ch = 256
        self.bev_encoder = BEVEncoder(bev_channels, enc_ch)

        # ── Detection head ─────────────────────────────────────────────
        self.det_head = CenterPointHead(enc_ch, NUM_CLASSES, with_velocity=True)

        # ── Occupancy head ─────────────────────────────────────────────
        if use_occ:
            self.occ_head = OccupancyHead(
                in_channels=enc_ch,
                num_occ_classes=NUM_OCC_CLASSES,
                num_z=OCC_CONF["num_z"],
                voxel_channels=OCC_CONF["voxel_channels"],
                with_flow=OCC_CONF["with_flow"],
            )

        # ── Language conditioner ───────────────────────────────────────
        if use_vlm:
            self.lang_cond = LanguageConditionedBEV(
                bev_channels=enc_ch,
                vlm_dim=vlm_dim,
                num_heads=8,
                num_queries=64,
            )

        # ── Trajectory planner ─────────────────────────────────────────
        if use_planner:
            lang_dim = 256 if use_vlm else 0
            self.planner = TrajectoryPlanner(
                bev_channels=enc_ch,
                lang_dim=lang_dim,
                num_waypoints=6,
            )
            if use_vlm:
                # Pool VLM tokens → single vector for planner conditioning
                self.vlm_goal_pool = nn.Sequential(
                    nn.Linear(enc_ch, enc_ch),
                    nn.Tanh(),
                )

        # ── VLM (loaded lazily) ────────────────────────────────────────
        self._vlm = None
        self._vlm_model_id = vlm_model_id

    @property
    def vlm(self):
        """Lazy-load VLM on first access."""
        if self._vlm is None and self.use_vlm:
            from models.vlm_interface import DriveVLMInterface
            self._vlm = DriveVLMInterface(
                model_id=self._vlm_model_id, device="cuda"
            )
        return self._vlm

    # ── Perception forward (BEV only, no VLM) ────────────────────────────────

    def forward(self, imgs, rots, trans, intrins, post_rots, post_trans,
                vlm_feat=None):
        """
        Pure perception forward — used during training.

        Args:
            vlm_feat: (B, L, D_vlm) optional pre-computed VLM features

        Returns:
            dict: det, occ, bev, waypoints (if planner enabled)
        """
        B, N, C, H, W = imgs.shape

        # Backbone
        x = self.backbone(imgs.view(B * N, C, H, W))
        img_feats = x.view(B, N, *x.shape[1:])

        # LSS
        bev_raw = self.lss(img_feats, rots, trans, intrins, post_rots, post_trans)
        bev     = self.bev_encoder(bev_raw)   # (B, 256, H_bev, W_bev)

        # Language conditioning (if VLM features provided)
        if self.use_vlm and vlm_feat is not None:
            bev = self.lang_cond(bev, vlm_feat)

        out = {"bev": bev}

        # Detection
        out["det"] = self.det_head(bev)

        # Occupancy
        if self.use_occ:
            out["occ"] = self.occ_head(bev)

        # Planning
        if self.use_planner:
            occ_grid = None
            if self.use_occ:
                occ_grid = out["occ"]["occ_prob"].max(dim=1).values  # (B, Y, X)

            lang_embed = None
            if self.use_vlm and vlm_feat is not None:
                # Pool language tokens → planning goal vector
                lang_embed = self.vlm_goal_pool(
                    vlm_feat.mean(dim=1)[:, :256]   # pool over sequence
                    if vlm_feat.size(-1) >= 256
                    else vlm_feat.mean(dim=1)
                )

            plan = self.planner(bev, lang_embed=lang_embed, occ_grid=occ_grid)
            out["waypoints"]   = plan["waypoints"]    # (B, 6, 2)
            out["uncertainty"] = plan["uncertainty"]  # (B, 6)

        return out

    # ── Full inference with VLM (demo / eval) ─────────────────────────────────

    @torch.no_grad()
    def forward_full(
        self,
        imgs: torch.Tensor,
        rots: torch.Tensor,
        trans: torch.Tensor,
        intrins: torch.Tensor,
        post_rots: torch.Tensor,
        post_trans: torch.Tensor,
        cam_pils: List[Image.Image],
        questions: Optional[List[str]] = None,
    ) -> Dict:
        """
        Full inference: perception + VLM reasoning + planning.

        Args:
            imgs, rots, ...: standard BEV model inputs
            cam_pils: list of 6 PIL Images for VLM
            questions: optional list of questions to answer

        Returns:
            dict with all outputs including 'caption' and 'answers'
        """
        # VLM reasoning
        vlm_feat = None
        caption  = ""
        answers  = []

        if self.use_vlm and cam_pils:
            self.vlm.load()
            caption  = self.vlm.caption(cam_pils)
            if questions:
                answers = self.vlm.ask(cam_pils, questions)
            vlm_feat = self.vlm.encode_scene(cam_pils)   # (1, L, D)

        # Perception + planning
        out = self.forward(imgs, rots, trans, intrins, post_rots, post_trans,
                           vlm_feat=vlm_feat)
        out["caption"] = caption
        out["answers"] = answers
        out["vlm_feat"] = vlm_feat

        return out


# ── LoRA fine-tuning helper ───────────────────────────────────────────────────

def get_trainable_params(model: DriveVLMini, train_vlm: bool = False):
    """
    Return parameter groups:
      - BEV model (always trained)
      - Language conditioner (always trained)
      - VLM (frozen by default, LoRA if train_vlm=True)
    """
    params = []

    # Perception backbone + heads
    for name, p in model.named_parameters():
        if "vlm" not in name.lower():
            params.append({"params": p, "lr": 2e-4})

    if train_vlm and model.use_vlm and model._vlm is not None:
        try:
            from peft import get_peft_model, LoraConfig, TaskType
            lora_cfg = LoraConfig(
                r=8, lora_alpha=16,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                lora_dropout=0.05,
                task_type=TaskType.CAUSAL_LM,
            )
            model._vlm.model = get_peft_model(model._vlm.model, lora_cfg)
            params.append({
                "params": [p for p in model._vlm.model.parameters()
                           if p.requires_grad],
                "lr": 5e-5,
            })
            print("LoRA applied to VLM")
        except ImportError:
            print("peft not available — VLM frozen")

    return params
