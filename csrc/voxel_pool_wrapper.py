"""
Python wrapper for the custom CUDA voxel pooling kernel.

Falls back to PyTorch scatter_add_ if the CUDA extension is not compiled.

Usage:
    from csrc.voxel_pool_wrapper import voxel_pool

    # Instead of:
    bev = torch.zeros(B, C, Y, X).scatter_add_(...)
    # Use:
    bev = voxel_pool(features, ranks, B, C, Y, X)
"""

import torch
from torch import Tensor

_cuda_ext = None
_cuda_available = False


def _try_load_cuda_ext():
    global _cuda_ext, _cuda_available
    if _cuda_ext is not None:
        return _cuda_available
    try:
        import voxel_pool_cuda as _ext
        _cuda_ext = _ext
        _cuda_available = True
        print("[voxel_pool] Using custom CUDA kernel (fast path)")
    except ImportError:
        _cuda_available = False
        print("[voxel_pool] CUDA extension not compiled — using scatter_add_ (slow path)")
        print("             To compile: cd csrc && python setup.py build_ext --inplace")
    return _cuda_available


class VoxelPoolFunction(torch.autograd.Function):
    """Autograd-compatible voxel pooling using the CUDA kernel."""

    @staticmethod
    def forward(ctx, features: Tensor, ranks: Tensor, bev_size: int) -> Tensor:
        ctx.save_for_backward(ranks)
        ctx.N = features.shape[0]
        if _cuda_available and features.is_cuda:
            out = _cuda_ext.voxel_pool_forward(features.contiguous(),
                                                ranks.contiguous(), bev_size)
        else:
            C = features.shape[1]
            out = torch.zeros(bev_size, C, dtype=features.dtype,
                              device=features.device)
            valid = ranks >= 0
            idx = ranks[valid].long().unsqueeze(1).expand(-1, C)
            out.scatter_add_(0, idx, features[valid])
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (ranks,) = ctx.saved_tensors
        N = ctx.N
        if _cuda_available and grad_out.is_cuda:
            grad_feat = _cuda_ext.voxel_pool_backward(
                grad_out.contiguous(), ranks.contiguous(), N)
        else:
            C = grad_out.shape[1]
            grad_feat = torch.zeros(N, C, dtype=grad_out.dtype,
                                    device=grad_out.device)
            valid = ranks >= 0
            grad_feat[valid] = grad_out[ranks[valid]]
        return grad_feat, None, None


def voxel_pool(features: Tensor, ranks: Tensor,
               B: int, C: int, Y: int, X: int) -> Tensor:
    """
    Accumulate frustum features into a BEV grid.

    Args:
        features: (N, C) frustum point features
        ranks:    (N,) flat BEV voxel index, -1 for out-of-bounds points
        B, C, Y, X: output BEV shape

    Returns:
        Tensor (B, C, Y, X) accumulated BEV features
    """
    _try_load_cuda_ext()
    bev_flat = VoxelPoolFunction.apply(features, ranks, B * Y * X)
    return bev_flat.view(B, Y, X, C).permute(0, 3, 1, 2).contiguous()


def benchmark(N=200_000, C=112, B=1, Y=128, X=128, n_runs=100):
    """Compare Python scatter_add_ vs CUDA kernel."""
    import time
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = torch.randn(N, C, device=device)
    ranks    = torch.randint(0, B * Y * X, (N,), dtype=torch.int32, device=device)

    _try_load_cuda_ext()

    # Warm up
    for _ in range(5):
        voxel_pool(features, ranks, B, C, Y, X)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        voxel_pool(features, ranks, B, C, Y, X)
    torch.cuda.synchronize()
    fast = (time.perf_counter() - t0) / n_runs * 1000

    # Python baseline
    def python_pool():
        bev = torch.zeros(B * Y * X, C, device=device)
        bev.scatter_add_(0, ranks.long().unsqueeze(1).expand(-1, C), features)
        return bev.view(B, Y, X, C).permute(0, 3, 1, 2)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        python_pool()
    torch.cuda.synchronize()
    slow = (time.perf_counter() - t0) / n_runs * 1000

    print(f"Python scatter_add_: {slow:.2f} ms")
    print(f"CUDA kernel:         {fast:.2f} ms")
    print(f"Speedup:             {slow/fast:.1f}x")


if __name__ == "__main__":
    benchmark()
