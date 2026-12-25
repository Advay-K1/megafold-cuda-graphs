
import os
os.environ['TORCH_COMPILE_DEBUG_DIR'] = 'profiling/results/real/compile_debug/checknomsa_7xxb-assembly1'
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/tmp/mf_real_inductor_3857048'
os.environ['TORCH_COMPILE_DEBUG'] = '1'
os.environ['TRITON_CACHE_DIR'] = '/tmp/mf_real_triton_3857048'
os.environ['PYTORCH_NVML_BASED_CUDA_CHECK'] = '1'

import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
from math import inf
import torch._inductor.inductor_prims

import triton
import triton.language as tl

import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config
torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.accumulated_recompile_limit = 4096
torch._dynamo.config.assume_static_by_default = True
torch._dynamo.config.automatic_dynamic_shapes = False
torch._inductor.config.deterministic = False
torch._inductor.config.triton.store_cubin = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.test_configs.runtime_triton_dtype_assert = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.debug_partitioner = True
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = True
torch._functorch.config.selective_decompose = False



isolate_fails_code_str = None





if "__compile_source__" in globals():
    import inspect as __after_aot_inspect
    import linecache as __after_aot_linecache
    __after_aot_filename = __after_aot_inspect.currentframe().f_code.co_filename
    __after_aot_linecache.cache[__after_aot_filename] = (
        len(__compile_source__),
        None,
        __compile_source__.splitlines(True),
        __after_aot_filename,
    )
# torch version: 2.10.0+cu129
# torch cuda version: 12.9
# torch git version: 449b1768410104d3ed79d3bcfe4ba1d65c7f22c0


# CUDA Info: 
# nvcc: NVIDIA (R) Cuda compiler driver 
# Copyright (c) 2005-2025 NVIDIA Corporation 
# Built on Wed_Apr__9_19:27:48_PDT_2025 
# Cuda compilation tools, release 12.9, V12.9.41 
# Build cuda_12.9.r12.9/compiler.35813241_0 

# GPU Hardware Info: 
# NVIDIA GH200 120GB : 1 


@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _first_forward_kernel(
    X_ptr,  # pointer to input, shape (M, K)
    X_row_stride,  # stride of each row in input
    Mean_ptr,  # pointer to mean, shape (M,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (M,)
    RSTD_row_stride,  # stride of each row in rstd
    K,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    First kernel just calculates the mean and variance along the whole row and store back 
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < K

    X_ptr += row_idx * X_row_stride
    Mean_ptr += row_idx * Mean_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(X_row, axis=0) / K
    var = tl.sum((X_row - mean) * (X_row - mean), axis=0) / K
    # rstd = rsqrt(var + eps)
    rstd = 1 / tl.sqrt(var + eps)

    tl.store(Mean_ptr, mean)
    tl.store(RSTD_ptr, rstd)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_first_forward_kernel)
torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.constant_args={0: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 1: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 2: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 3: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 4: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 5: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 6: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 7: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 8: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 9: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 10: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 11: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}}

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    
    
    def forward(self, arg0_1):
        view = torch.ops.aten.view.default(arg0_1, [-1, 16]);  arg0_1 = None
        empty = torch.ops.aten.empty.memory_format([157464, 4], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False)
        empty_1 = torch.ops.aten.empty.memory_format([157464], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False)
        empty_2 = torch.ops.aten.empty.memory_format([157464], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False)
        triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 12, constant_args_idx = 11, grid = [(157464, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'X_ptr': view, 'Mean_ptr': empty_1, 'RSTD_ptr': empty_2}, tensors_to_clone = ['Mean_ptr', 'RSTD_ptr']);  empty_1 = empty_2 = None
        getitem = triton_kernel_wrapper_functional_proxy['Mean_ptr']
        getitem_1 = triton_kernel_wrapper_functional_proxy['RSTD_ptr'];  triton_kernel_wrapper_functional_proxy = None
        return (view, empty, getitem, getitem_1)
        
def load_args(reader):
    buf0 = reader.storage(None, 5038848, device=device(type='cuda', index=0), dtype_hint=torch.bfloat16)
    reader.tensor(buf0, (1, 108, 27, 54, 16), dtype=torch.bfloat16, is_leaf=True)  # arg0_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)