"""
Build the custom CUDA voxel pooling extension.

Usage:
    cd csrc/
    python setup.py build_ext --inplace

Or with pip:
    pip install -e csrc/

Produces: voxel_pool_cuda.*.pyd (Windows) or .so (Linux/Mac)
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import torch

# Detect CUDA architectures automatically from installed GPUs
cuda_arches = []
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    arch = f"{props.major}{props.minor}"
    cuda_arches.append(f"sm_{arch}")

if not cuda_arches:
    # RTX 2080 is Turing (sm_75), safe default for modern NVIDIA cards
    cuda_arches = ["sm_75", "sm_80", "sm_86", "sm_89"]

nvcc_flags = [
    "-O3",
    "--use_fast_math",
    "-Xcompiler", "-ffast-math",
] + [f"-gencode=arch=compute_{a[3:]},code={a}" for a in cuda_arches]

setup(
    name="voxel_pool_cuda",
    version="1.0.0",
    author="DriveVLM-mini",
    ext_modules=[
        CUDAExtension(
            name="voxel_pool_cuda",
            sources=["voxel_pool.cu"],
            extra_compile_args={
                "cxx":  ["-O3"],
                "nvcc": nvcc_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
