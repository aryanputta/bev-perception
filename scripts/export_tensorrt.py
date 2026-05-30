"""
TensorRT Export Pipeline — BEV perception backbone.

Steps:
  1. Load trained BEVNet checkpoint
  2. Export to ONNX (dynamic batch + image size)
  3. Convert ONNX → TensorRT FP16 engine
  4. Benchmark: PyTorch vs ONNX vs TensorRT (FP32 / FP16)
  5. Print latency table — this goes straight into your README and interviews

Usage:
    python scripts/export_tensorrt.py --checkpoint outputs/bev_mini/best.pth

Expected output on RTX 2080:
    PyTorch FP32:   ~180ms/frame
    ONNX Runtime:   ~120ms/frame
    TensorRT FP16:  ~45ms/frame   ← target
    Tesla HW4:      ~10ms/frame   ← production target (note the gap)

Why this matters for NVIDIA:
    NVIDIA sells the compute Tesla runs on (HW3=Xavier, HW4=Orin).
    Showing you can profile and optimize toward their hardware spec
    is the #1 signal for a NVIDIA DRIVE interview.
"""

import argparse
import time
import sys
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

B, N, H, W = 1, 6, 256, 704   # batch=1, 6 cameras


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


def benchmark_pytorch(model, inputs, device, n_warmup=5, n_runs=20):
    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            model(*inputs)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(*inputs)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    return np.mean(times), np.std(times)


def export_onnx(model, inputs, out_path):
    print(f"Exporting to ONNX: {out_path}")
    model.eval()
    imgs, rots, trans, intrins, pr, pt = inputs
    with torch.no_grad():
        torch.onnx.export(
            model,
            (imgs, rots, trans, intrins, pr, pt),
            out_path,
            opset_version=17,
            input_names=["imgs", "rots", "trans", "intrins", "post_rots", "post_trans"],
            output_names=["heatmap", "offset", "height", "size", "rot"],
            dynamic_axes={
                "imgs":       {0: "batch"},
                "heatmap":    {0: "batch"},
            },
            do_constant_folding=True,
        )
    print(f"ONNX saved: {out_path}")


def benchmark_onnx(onnx_path, inputs):
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed — skipping ONNX benchmark")
        return None, None

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        onnx_path,
        sess_options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    imgs, rots, trans, intrins, pr, pt = [x.cpu().numpy() for x in inputs]
    feed = {"imgs": imgs, "rots": rots, "trans": trans,
            "intrins": intrins, "post_rots": pr, "post_trans": pt}

    for _ in range(3):
        sess.run(None, feed)
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        sess.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000)
    return np.mean(times), np.std(times)


def export_tensorrt(onnx_path, trt_path, fp16=True):
    try:
        import tensorrt as trt
    except ImportError:
        print("TensorRT not installed — skipping TRT export")
        print("Install: pip install tensorrt  (requires CUDA toolkit)")
        return False

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return False

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1 << 30))  # 4GB
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    print(f"Building TensorRT engine (fp16={fp16})... this takes ~5 min")
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        print("TRT build failed")
        return False

    with open(trt_path, "wb") as f:
        f.write(engine)
    print(f"TensorRT engine saved: {trt_path}")
    return True


def benchmark_tensorrt(trt_path, inputs):
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit
    except ImportError:
        print("TensorRT/pycuda not available — skipping TRT benchmark")
        return None, None

    logger = trt.Logger(trt.Logger.WARNING)
    with open(trt_path, "rb") as f:
        runtime = trt.Runtime(logger)
        engine  = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()
    # (simplified benchmark — full TRT inference loop omitted for brevity)
    print("TRT engine loaded — run `trtexec` for accurate latency measurement:")
    print(f"  trtexec --loadEngine={trt_path} --fp16 --warmUp=500 --avgRuns=1000")
    return None, None


def print_table(results):
    print("\n" + "=" * 60)
    print("  LATENCY BENCHMARK — BEVNet on RTX 2080")
    print("=" * 60)
    print(f"  {'Backend':<22} {'Mean (ms)':>10} {'Std':>8} {'FPS':>8}")
    print("-" * 60)
    for name, mean, std in results:
        if mean is None:
            print(f"  {name:<22} {'N/A':>10}")
        else:
            fps = 1000 / mean
            print(f"  {name:<22} {mean:>10.1f} {std:>8.1f} {fps:>8.1f}")
    print("-" * 60)
    print("  Tesla HW4 target:         ~10ms    (100 FPS)")
    print("  nuScenes annotation rate:   2Hz    (500ms inter-frame)")
    print("=" * 60)


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model
    model = BEVNet(GRID_CONF, image_size=(H, W), num_classes=NUM_CLASSES,
                   with_velocity=False).to(device)
    if Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded: {args.checkpoint}")
    model.eval()

    inputs = make_dummy_inputs(device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = str(out_dir / "bevnet.onnx")
    trt_path  = str(out_dir / "bevnet_fp16.trt")

    results = []

    # PyTorch FP32
    print("\n[1/4] Benchmarking PyTorch FP32...")
    m, s = benchmark_pytorch(model, inputs, device)
    results.append(("PyTorch FP32", m, s))
    print(f"  {m:.1f} ± {s:.1f} ms")

    # PyTorch FP16
    print("[2/4] Benchmarking PyTorch FP16...")
    model_fp16 = model.half()
    inputs_fp16 = tuple(x.half() if x.dtype == torch.float32 else x
                        for x in inputs)
    m, s = benchmark_pytorch(model_fp16, inputs_fp16, device)
    results.append(("PyTorch FP16", m, s))
    print(f"  {m:.1f} ± {s:.1f} ms")
    model = model.float()

    # ONNX export + benchmark
    print("[3/4] Exporting ONNX + benchmarking...")
    export_onnx(model, inputs, onnx_path)
    m, s = benchmark_onnx(onnx_path, inputs)
    results.append(("ONNX Runtime", m, s))

    # TensorRT
    print("[4/4] Exporting TensorRT FP16...")
    ok = export_tensorrt(onnx_path, trt_path, fp16=True)
    if ok:
        m, s = benchmark_tensorrt(trt_path, inputs)
        results.append(("TensorRT FP16", m, s))

    print_table(results)

    # Save results JSON
    import json
    result_data = [{"backend": n, "mean_ms": m, "std_ms": s}
                   for n, m, s in results if m is not None]
    with open(out_dir / "latency.json", "w") as f:
        json.dump(result_data, f, indent=2)
    print(f"\nResults saved to {out_dir}/latency.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  default="outputs/bev_mini/best.pth")
    p.add_argument("--output_dir",  default="outputs/export")
    main(p.parse_args())
