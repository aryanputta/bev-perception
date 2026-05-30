"""
TorchScript export — converts BEVNet to a portable C++ deployable .pt file.

The exported model can be loaded by:
  - ros2_ws/src/bev_perception/src/bev_perception_node.cpp  (C++ ROS2)
  - cpp/trt_runtime.cpp  (as an intermediate before ONNX conversion)
  - Any C++ libtorch consumer without Python dependency

Two export methods:
  1. torch.jit.trace   — fastest, requires static shapes (preferred for inference)
  2. torch.jit.script  — handles dynamic control flow (fallback)

Usage:
    python scripts/export_torchscript.py \
        --checkpoint outputs/bev_mini/best.pth \
        --output outputs/export/bevnet_traced.pt

    # Verify the export loads in C++:
    python scripts/export_torchscript.py --verify outputs/export/bevnet_traced.pt
"""

import sys
import argparse
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from models.bevnet import BEVNet
from models.head import NUM_CLASSES

GRID_CONF = {
    "xbound": [-51.2, 51.2, 0.8],
    "ybound": [-51.2, 51.2, 0.8],
    "zbound": [-10.0, 10.0, 20.0],
    "dbound": [4.0, 45.0, 1.0],
}

B, N, H, W = 1, 6, 256, 704


def make_dummy_inputs(device):
    imgs       = torch.randn(B, N, 3, H, W, device=device)
    rots       = torch.eye(3, device=device)[None, None].expand(B, N, -1, -1)
    trans      = torch.zeros(B, N, 3, device=device)
    intrins    = torch.eye(3, device=device)[None, None].expand(B, N, -1, -1).clone()
    intrins[:, :, 0, 0] = 700.0; intrins[:, :, 1, 1] = 700.0
    intrins[:, :, 0, 2] = 352.0; intrins[:, :, 1, 2] = 128.0
    post_rots  = torch.eye(3, device=device)[None, None].expand(B, N, -1, -1)
    post_trans = torch.zeros(B, N, 3, device=device)
    return imgs, rots, trans, intrins, post_rots, post_trans


class TracedBEVNet(torch.nn.Module):
    """
    Thin wrapper around BEVNet that returns a flat dict of tensors.
    torch.jit.trace needs consistent output types.
    """
    def __init__(self, bevnet: BEVNet):
        super().__init__()
        self.bevnet = bevnet

    def forward(self, imgs, rots, trans, intrins, post_rots, post_trans):
        out = self.bevnet(imgs, rots, trans, intrins, post_rots, post_trans)
        # Return fixed-key dict so C++ side can do out["heatmap"], etc.
        return {
            "heatmap": out["heatmap"],
            "offset":  out["offset"],
            "height":  out["height"],
            "size":    out["size"],
            "rot":     out["rot"],
        }


def export_trace(model, inputs, out_path: str, device):
    print(f"\n[1] Tracing model with torch.jit.trace...")
    model.eval()
    wrapper = TracedBEVNet(model)

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, inputs, strict=False)

    # Verify outputs match
    with torch.no_grad():
        out_orig   = wrapper(*inputs)
        out_traced = traced(*inputs)

    for k in out_orig:
        diff = (out_orig[k] - out_traced[k]).abs().max().item()
        print(f"   {k}: max diff = {diff:.2e}  {'OK' if diff < 1e-4 else 'MISMATCH'}")

    traced.save(out_path)
    size_mb = Path(out_path).stat().st_size / 1e6
    print(f"   Saved: {out_path}  ({size_mb:.1f} MB)")
    return traced


def benchmark_traced(traced, inputs, device, n_runs=50):
    print(f"\n[2] Benchmarking traced model ({n_runs} runs)...")
    with torch.no_grad():
        for _ in range(5):
            traced(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_runs):
            traced(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / n_runs * 1000

    print(f"   Traced model: {ms:.1f} ms/frame  ({1000/ms:.1f} FPS)")
    return ms


def verify_load(pt_path: str, device):
    """Verify the saved .pt can be loaded and run — mimics what C++ does."""
    print(f"\n[3] Verifying load from disk: {pt_path}")
    loaded = torch.jit.load(pt_path, map_location=device)
    loaded.eval()

    inputs = make_dummy_inputs(device)
    with torch.no_grad():
        out = loaded(*inputs)

    print("   Output keys:", list(out.keys()))
    for k, v in out.items():
        print(f"   {k}: {tuple(v.shape)}  range=[{v.min():.3f}, {v.max():.3f}]")
    print("   Load verification: OK")


def print_summary(out_path, ms):
    print("\n" + "=" * 60)
    print("  TORCHSCRIPT EXPORT SUMMARY")
    print("=" * 60)
    print(f"  Output:      {out_path}")
    print(f"  Latency:     {ms:.1f} ms  ({1000/ms:.1f} FPS)")
    print(f"  Tesla HW4:   ~10 ms target ({ms/10:.1f}x gap)")
    print()
    print("  Load in C++ (ROS2 node / trt_runtime.cpp):")
    print("    torch::jit::Module m = torch::jit::load(path);")
    print("    m.eval();")
    print("    auto out = m.forward(inputs).toGenericDict();")
    print()
    print("  Convert to ONNX next:")
    print("    python scripts/export_tensorrt.py --checkpoint outputs/bev_mini/best.pth")
    print("=" * 60)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.verify:
        verify_load(args.verify, device)
        return

    # Load model
    model = BEVNet(GRID_CONF, image_size=(H, W), num_classes=NUM_CLASSES,
                   with_velocity=False).to(device)

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded weights from {ckpt_path}  (epoch {ckpt.get('epoch', '?')})")
    else:
        print(f"Warning: {ckpt_path} not found — exporting untrained model")

    model.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / "bevnet_traced.pt")

    inputs = make_dummy_inputs(device)
    traced = export_trace(model, inputs, out_path, device)
    ms     = benchmark_traced(traced, inputs, device)
    verify_load(out_path, device)
    print_summary(out_path, ms)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  default="outputs/bev_mini/best.pth")
    p.add_argument("--output_dir",  default="outputs/export")
    p.add_argument("--verify",      default="",
                   help="Path to existing .pt file to verify (skips export)")
    main(p.parse_args())
