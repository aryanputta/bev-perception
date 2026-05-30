"""
Training script for BEVNet.

Usage:
    python train.py --data_root data/nuscenes --version v1.0-mini --epochs 24

Memory tips for RTX 2080 (8GB):
    - default image_size (256, 704) with batch=1 fits comfortably
    - use --grad_accum 4 to simulate batch=4
    - use --image_size 128 352 to halve memory at the cost of accuracy
"""

import os
import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.cuda.amp as amp
from torch.utils.tensorboard import SummaryWriter

from models.bevnet import BEVNet
from models.head import focal_loss, reg_l1_loss, NUM_CLASSES
from data.nuscenes_dataset import NuScenesDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Optional WandB — graceful fallback if not installed
try:
    import wandb
    _WANDB_OK = True
except ImportError:
    _WANDB_OK = False


# ──────────────────────────────────────────────
# Grid / model config
# ──────────────────────────────────────────────

GRID_CONF = {
    "xbound": [-51.2, 51.2, 0.8],   # 128 bins × 0.8m
    "ybound": [-51.2, 51.2, 0.8],   # 128 bins × 0.8m
    "zbound": [-10.0, 10.0, 20.0],  # 1 bin (flat BEV)
    "dbound": [4.0,  45.0,  1.0],   # 41 depth bins, 1m resolution
}


# ──────────────────────────────────────────────
# Loss
# ──────────────────────────────────────────────

def compute_loss(preds, batch):
    """Combined focal + regression loss."""
    device = preds["heatmap"].device

    heatmap_tgt = batch["heatmap_target"].to(device)      # (B, C, Y, X)
    reg_mask    = batch["reg_masks"].to(device)           # (B, Y, X)
    reg_tgt     = batch["reg_targets"].to(device)         # (B, Y, X, 8)

    # Heatmap focal loss
    loss_hm = focal_loss(preds["heatmap"], heatmap_tgt)

    # Regression losses at GT centres only
    mask = reg_mask.unsqueeze(1)                          # (B, 1, Y, X)

    # offset (2), height (1)
    offset_pred = preds["offset"]                         # (B, 2, Y, X)
    height_pred = preds["height"]                         # (B, 1, Y, X)
    size_pred   = preds["size"]                           # (B, 3, Y, X)
    rot_pred    = preds["rot"]                            # (B, 2, Y, X)

    reg_tgt_t = reg_tgt.permute(0, 3, 1, 2)              # (B, 8, Y, X)

    loss_off = reg_l1_loss(offset_pred, reg_tgt_t[:, :2], mask)
    loss_h   = reg_l1_loss(height_pred, reg_tgt_t[:, 2:3], mask)
    loss_sz  = reg_l1_loss(size_pred,   reg_tgt_t[:, 3:6], mask)
    loss_rot = reg_l1_loss(rot_pred,    reg_tgt_t[:, 6:8], mask)

    total = loss_hm + loss_off + loss_h + loss_sz + loss_rot

    return total, {
        "heatmap": loss_hm.item(),
        "offset":  loss_off.item(),
        "height":  loss_h.item(),
        "size":    loss_sz.item(),
        "rot":     loss_rot.item(),
    }


# ──────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── Experiment tracking ────────────────────────────────────────────
    use_wandb = args.wandb and _WANDB_OK
    if args.wandb and not _WANDB_OK:
        log.warning("WandB not installed — pip install wandb. Falling back to TensorBoard.")
    if use_wandb:
        wandb.init(project="drivevlm-mini", name=args.run_name, config=vars(args))
        log.info(f"WandB run: {wandb.run.url}")

    tb_dir = Path(args.output_dir) / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)
    tb = SummaryWriter(str(tb_dir))
    log.info(f"TensorBoard: tensorboard --logdir {tb_dir}")

    image_size = tuple(args.image_size)

    # ── Dataset ───────────────────────────────────────────────────────
    train_ds = NuScenesDataset(
        data_root=args.data_root,
        version=args.version,
        split="train",
        image_size=image_size,
        augment=True,
        grid_conf=GRID_CONF,
    )
    val_ds = NuScenesDataset(
        data_root=args.data_root,
        version=args.version,
        split="val",
        image_size=image_size,
        augment=False,
        grid_conf=GRID_CONF,
    )
    log.info(f"Train: {len(train_ds)} samples  Val: {len(val_ds)} samples")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    # ── Model ─────────────────────────────────────────────────────────
    model = BEVNet(
        grid_conf=GRID_CONF,
        image_size=image_size,
        bev_channels=args.bev_channels,
        backbone=args.backbone,
        num_classes=NUM_CLASSES,
        with_velocity=False,    # disable velocity for simplicity; enable for NDS
        temporal=args.temporal,
    ).to(device)
    if args.temporal:
        log.info("Temporal fusion ENABLED (TemporalBEVEncoder + ConvGRU)")

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(f"Model params: {total_params:.1f}M")

    # ── Optimiser & scheduler ─────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    # OneCycleLR gives fast warmup + cosine decay, works well with small data
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        steps_per_epoch=len(train_loader) // args.grad_accum,
        epochs=args.epochs,
        pct_start=0.05,
    )
    scaler = amp.GradScaler(enabled=args.fp16)

    # ── Checkpoint resume ─────────────────────────────────────────────
    ckpt_dir = Path(args.output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        log.info(f"Resumed from {args.resume} at epoch {start_epoch}")

    # ── Training ──────────────────────────────────────────────────────
    best_val_loss = float("inf")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        model.reset_memory()   # clear temporal GRU state between epochs
        optimizer.zero_grad()
        running = {}
        step = 0

        for i, batch in enumerate(train_loader):
            imgs       = batch["imgs"].to(device)
            rots       = batch["rots"].to(device)
            trans      = batch["trans"].to(device)
            intrins    = batch["intrins"].to(device)
            post_rots  = batch["post_rots"].to(device)
            post_trans = batch["post_trans"].to(device)

            with amp.autocast(enabled=args.fp16):
                preds = model(imgs, rots, trans, intrins, post_rots, post_trans)
                loss, components = compute_loss(preds, batch)
                loss = loss / args.grad_accum

            scaler.scale(loss).backward()

            if (i + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 35.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                step += 1

                for k, v in components.items():
                    running[k] = running.get(k, 0) + v

                if step % args.log_every == 0:
                    avg = {k: v / args.log_every for k, v in running.items()}
                    lr = scheduler.get_last_lr()[0]
                    log.info(
                        f"Epoch {epoch} step {step}  lr={lr:.2e}  "
                        + "  ".join(f"{k}={v:.4f}" for k, v in avg.items())
                    )
                    global_step = epoch * len(train_loader) + i
                    tb.add_scalar("train/lr", lr, global_step)
                    for k, v in avg.items():
                        tb.add_scalar(f"train/{k}_loss", v, global_step)
                    if use_wandb:
                        wandb.log({"train/lr": lr, "epoch": epoch,
                                   **{f"train/{k}_loss": v for k, v in avg.items()}},
                                  step=global_step)
                    running = {}

        # ── Validation ────────────────────────────────────────────────
        val_loss = validate(model, val_loader, device, args)
        log.info(f"Epoch {epoch}  val_loss={val_loss:.4f}")

        tb.add_scalar("val/loss", val_loss, epoch)
        if use_wandb:
            wandb.log({"val/loss": val_loss, "epoch": epoch})

        ckpt = {
            "epoch":     epoch,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss":  val_loss,
        }
        torch.save(ckpt, ckpt_dir / "last.pth")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt, ckpt_dir / "best.pth")
            log.info(f"  -> New best val_loss={best_val_loss:.4f}")

    tb.close()
    if use_wandb:
        wandb.finish()


@torch.no_grad()
def validate(model, loader, device, args):
    model.eval()
    total_loss = 0.0
    for batch in loader:
        imgs       = batch["imgs"].to(device)
        rots       = batch["rots"].to(device)
        trans      = batch["trans"].to(device)
        intrins    = batch["intrins"].to(device)
        post_rots  = batch["post_rots"].to(device)
        post_trans = batch["post_trans"].to(device)

        preds = model(imgs, rots, trans, intrins, post_rots, post_trans)
        loss, _ = compute_loss(preds, batch)
        total_loss += loss.item()

    model.train()
    return total_loss / len(loader)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train BEVNet on nuScenes")
    p.add_argument("--data_root",   default="data/nuscenes")
    p.add_argument("--version",     default="v1.0-mini")
    p.add_argument("--output_dir",  default="outputs/bev_mini")
    p.add_argument("--resume",      default="")

    p.add_argument("--image_size",  nargs=2, type=int, default=[256, 704],
                   metavar=("H", "W"))
    p.add_argument("--backbone",    default="efficientnet",
                   choices=["efficientnet", "resnet50"])
    p.add_argument("--bev_channels", type=int, default=64)

    p.add_argument("--epochs",      type=int,   default=24)
    p.add_argument("--batch_size",  type=int,   default=1)
    p.add_argument("--grad_accum",  type=int,   default=4,
                   help="Gradient accumulation steps (effective batch = batch_size × grad_accum)")
    p.add_argument("--lr",          type=float, default=2e-4)
    p.add_argument("--workers",     type=int,   default=4)
    p.add_argument("--fp16",        action="store_true", default=True)
    p.add_argument("--log_every",   type=int,   default=50)
    p.add_argument("--wandb",       action="store_true", default=False,
                   help="Enable WandB experiment tracking (pip install wandb first)")
    p.add_argument("--run_name",    default=None,
                   help="WandB run name (default: auto)")
    p.add_argument("--temporal",    action="store_true", default=False,
                   help="Use TemporalBEVEncoder (ConvGRU memory, BEVDet4D-style)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
