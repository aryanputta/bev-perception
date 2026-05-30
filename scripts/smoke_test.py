"""
Smoke test — runs the full forward pass with random tensors (no dataset needed).
Use this to verify the model runs on your GPU before downloading nuScenes.

Usage:
    python scripts/smoke_test.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from models.bevnet import BEVNet
from models.head import decode_detections, NUM_CLASSES

GRID_CONF = {
    "xbound": [-51.2, 51.2, 0.8],
    "ybound": [-51.2, 51.2, 0.8],
    "zbound": [-10.0, 10.0, 20.0],
    "dbound": [4.0,  45.0,  1.0],
}

B = 1   # batch size
N = 6   # number of cameras
H, W = 256, 704


def make_dummy_batch(device):
    """Create dummy camera inputs with realistic shapes."""
    imgs       = torch.randn(B, N, 3, H, W, device=device)
    rots       = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1)
    trans      = torch.zeros(B, N, 3, device=device)
    intrins    = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1).clone()
    # Set realistic focal lengths / principal point for 1600×900 → 256×704
    intrins[:, :, 0, 0] = 1257 * (W / 1600)   # fx
    intrins[:, :, 1, 1] = 1257 * (H / 900)    # fy
    intrins[:, :, 0, 2] = 827  * (W / 1600)   # cx
    intrins[:, :, 1, 2] = 450  * (H / 900)    # cy
    post_rots  = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1)
    post_trans = torch.zeros(B, N, 3, device=device)
    return imgs, rots, trans, intrins, post_rots, post_trans


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    model = BEVNet(
        grid_conf=GRID_CONF,
        image_size=(H, W),
        bev_channels=64,
        backbone="efficientnet",
        num_classes=NUM_CLASSES,
        with_velocity=False,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {total_params:.1f}M")

    imgs, rots, trans, intrins, post_rots, post_trans = make_dummy_batch(device)

    # ── Forward pass ──────────────────────────────────────────────────
    with torch.no_grad():
        preds = model(imgs, rots, trans, intrins, post_rots, post_trans)

    print("\n── Output shapes ──────────────────────────────────────────")
    for k, v in preds.items():
        print(f"  {k:12s}: {tuple(v.shape)}")

    # ── Decode boxes ──────────────────────────────────────────────────
    dets = decode_detections(preds, GRID_CONF, k=200, score_thresh=0.05)
    print(f"\nDetected {len(dets[0]['boxes'])} objects (score > 0.05) in dummy run")

    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved  = torch.cuda.memory_reserved() / 1e9
        print(f"\nGPU memory: {allocated:.2f} GB allocated / {reserved:.2f} GB reserved")

    print("\nSmoke test PASSED ✓")


if __name__ == "__main__":
    main()
