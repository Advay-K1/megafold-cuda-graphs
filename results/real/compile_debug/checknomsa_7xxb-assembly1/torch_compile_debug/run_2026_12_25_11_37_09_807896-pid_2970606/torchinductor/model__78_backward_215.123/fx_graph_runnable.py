
import os
os.environ['TORCH_COMPILE_DEBUG_DIR'] = 'profiling/results/real/compile_debug/checknomsa_7xxb-assembly1'
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/tmp/mf_real_inductor_3857048'
os.environ['TORCH_COMPILE_DEBUG'] = '1'
os.environ['TRITON_CACHE_DIR'] = '/tmp/mf_real_triton_3857048'
os.environ['PYTORCH_NVML_BASED_CUDA_CHECK'] = '1'
os.environ['_TORCHINDUCTOR_PYOBJECT_TENSOR_DATA_PTR'] = '281469493197856'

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
torch._inductor.config.inplace_buffers = True
torch._inductor.config.deterministic = False
torch._inductor.config.comprehensive_padding = True
torch._inductor.config.triton.store_cubin = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.test_configs.runtime_triton_dtype_assert = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.debug_partitioner = False
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = False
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

@triton.jit
def _second_forward_kernel(
    # Pointers to matrices
    a_ptr, b_ptr, linear_bias_ptr, c_ptr,
    # Matrix dimensions
    M, N, K,
    WEIGHT, BIAS,
    Mean_ptr, RSTD_ptr,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    Mean_row_stride, RSTD_row_stride,
    has_layernorm_bias: tl.constexpr, has_linear_bias: tl.constexpr, 
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """
    Second kernel: calculate matmul. Normalize each input block loaded  
    a: [M, K] 
    b: [K, N]
    c: [M, N]
    linear_bias: [N]
    """
    pid = tl.program_id(axis=0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    mean = tl.load(Mean_ptr + offs_m * Mean_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )
    rstd = tl.load(RSTD_ptr + offs_m * RSTD_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32) # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)): # , num_stages=1, loop_unroll_factor=1
        # Load the next block of A and B, generate a mask by checking the K dimension.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N), other=0.0) # [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        weight = tl.load(WEIGHT + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]

        if has_layernorm_bias:
            bias = tl.load(BIAS + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :] + bias[None, :] # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        else:
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :]

        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)] x [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(DTYPE) # [(BLOCK_SIZE_M, BLOCK_SIZE_N)]

    if has_linear_bias:
        linear_bias = tl.load(linear_bias_ptr + offs_n, mask=offs_n < N, other=0.0) # [(BLOCK_SIZE_N, )]
        c = c + linear_bias[None, :]

    c_ptrs = c_ptr + stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_second_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=4,
            num_stages=4,
        )
    ],
    key=[]
)
@triton.jit
def _second_forward_kernel(
    # Pointers to matrices
    a_ptr, b_ptr, linear_bias_ptr, c_ptr,
    # Matrix dimensions
    M, N, K,
    WEIGHT, BIAS,
    Mean_ptr, RSTD_ptr,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    Mean_row_stride, RSTD_row_stride,
    has_layernorm_bias: tl.constexpr, has_linear_bias: tl.constexpr, 
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """
    Second kernel: calculate matmul. Normalize each input block loaded  
    a: [M, K] 
    b: [K, N]
    c: [M, N]
    linear_bias: [N]
    """
    pid = tl.program_id(axis=0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    mean = tl.load(Mean_ptr + offs_m * Mean_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )
    rstd = tl.load(RSTD_ptr + offs_m * RSTD_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32) # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)): # , num_stages=1, loop_unroll_factor=1
        # Load the next block of A and B, generate a mask by checking the K dimension.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N), other=0.0) # [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        weight = tl.load(WEIGHT + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]

        if has_layernorm_bias:
            bias = tl.load(BIAS + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :] + bias[None, :] # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        else:
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :]

        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)] x [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(DTYPE) # [(BLOCK_SIZE_M, BLOCK_SIZE_N)]

    if has_linear_bias:
        linear_bias = tl.load(linear_bias_ptr + offs_n, mask=offs_n < N, other=0.0) # [(BLOCK_SIZE_N, )]
        c = c + linear_bias[None, :]

    c_ptrs = c_ptr + stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_second_forward_kernel)

@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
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
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)

@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
            num_stages=4,
        )
    ],
    key=[]
)
@triton.jit
def _second_forward_kernel(
    # Pointers to matrices
    a_ptr, b_ptr, linear_bias_ptr, c_ptr,
    # Matrix dimensions
    M, N, K,
    WEIGHT, BIAS,
    Mean_ptr, RSTD_ptr,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    Mean_row_stride, RSTD_row_stride,
    has_layernorm_bias: tl.constexpr, has_linear_bias: tl.constexpr, 
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """
    Second kernel: calculate matmul. Normalize each input block loaded  
    a: [M, K] 
    b: [K, N]
    c: [M, N]
    linear_bias: [N]
    """
    pid = tl.program_id(axis=0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    mean = tl.load(Mean_ptr + offs_m * Mean_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )
    rstd = tl.load(RSTD_ptr + offs_m * RSTD_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32) # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)): # , num_stages=1, loop_unroll_factor=1
        # Load the next block of A and B, generate a mask by checking the K dimension.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N), other=0.0) # [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        weight = tl.load(WEIGHT + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]

        if has_layernorm_bias:
            bias = tl.load(BIAS + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :] + bias[None, :] # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        else:
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :]

        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)] x [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(DTYPE) # [(BLOCK_SIZE_M, BLOCK_SIZE_N)]

    if has_linear_bias:
        linear_bias = tl.load(linear_bias_ptr + offs_n, mask=offs_n < N, other=0.0) # [(BLOCK_SIZE_N, )]
        c = c + linear_bias[None, :]

    c_ptrs = c_ptr + stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_second_forward_kernel)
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
            num_stages=4,
        )
    ],
    key=[]
)
@triton.jit
def _second_forward_kernel(
    # Pointers to matrices
    a_ptr, b_ptr, linear_bias_ptr, c_ptr,
    # Matrix dimensions
    M, N, K,
    WEIGHT, BIAS,
    Mean_ptr, RSTD_ptr,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    Mean_row_stride, RSTD_row_stride,
    has_layernorm_bias: tl.constexpr, has_linear_bias: tl.constexpr, 
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """
    Second kernel: calculate matmul. Normalize each input block loaded  
    a: [M, K] 
    b: [K, N]
    c: [M, N]
    linear_bias: [N]
    """
    pid = tl.program_id(axis=0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    mean = tl.load(Mean_ptr + offs_m * Mean_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )
    rstd = tl.load(RSTD_ptr + offs_m * RSTD_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32) # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)): # , num_stages=1, loop_unroll_factor=1
        # Load the next block of A and B, generate a mask by checking the K dimension.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N), other=0.0) # [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        weight = tl.load(WEIGHT + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]

        if has_layernorm_bias:
            bias = tl.load(BIAS + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :] + bias[None, :] # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        else:
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :]

        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)] x [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(DTYPE) # [(BLOCK_SIZE_M, BLOCK_SIZE_N)]

    if has_linear_bias:
        linear_bias = tl.load(linear_bias_ptr + offs_n, mask=offs_n < N, other=0.0) # [(BLOCK_SIZE_N, )]
        c = c + linear_bias[None, :]

    c_ptrs = c_ptr + stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_second_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
            num_stages=4,
        )
    ],
    key=[]
)
@triton.jit
def _second_forward_kernel(
    # Pointers to matrices
    a_ptr, b_ptr, linear_bias_ptr, c_ptr,
    # Matrix dimensions
    M, N, K,
    WEIGHT, BIAS,
    Mean_ptr, RSTD_ptr,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    Mean_row_stride, RSTD_row_stride,
    has_layernorm_bias: tl.constexpr, has_linear_bias: tl.constexpr, 
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """
    Second kernel: calculate matmul. Normalize each input block loaded  
    a: [M, K] 
    b: [K, N]
    c: [M, N]
    linear_bias: [N]
    """
    pid = tl.program_id(axis=0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    mean = tl.load(Mean_ptr + offs_m * Mean_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )
    rstd = tl.load(RSTD_ptr + offs_m * RSTD_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32) # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)): # , num_stages=1, loop_unroll_factor=1
        # Load the next block of A and B, generate a mask by checking the K dimension.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N), other=0.0) # [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        weight = tl.load(WEIGHT + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]

        if has_layernorm_bias:
            bias = tl.load(BIAS + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :] + bias[None, :] # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        else:
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :]

        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)] x [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(DTYPE) # [(BLOCK_SIZE_M, BLOCK_SIZE_N)]

    if has_linear_bias:
        linear_bias = tl.load(linear_bias_ptr + offs_n, mask=offs_n < N, other=0.0) # [(BLOCK_SIZE_N, )]
        c = c + linear_bias[None, :]

    c_ptrs = c_ptr + stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_second_forward_kernel)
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
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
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
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
            num_warps=8,
            num_stages=4,
        )
    ],
    key=[]
)
@triton.jit
def _second_forward_kernel(
    # Pointers to matrices
    a_ptr, b_ptr, linear_bias_ptr, c_ptr,
    # Matrix dimensions
    M, N, K,
    WEIGHT, BIAS,
    Mean_ptr, RSTD_ptr,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    Mean_row_stride, RSTD_row_stride,
    has_layernorm_bias: tl.constexpr, has_linear_bias: tl.constexpr, 
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """
    Second kernel: calculate matmul. Normalize each input block loaded  
    a: [M, K] 
    b: [K, N]
    c: [M, N]
    linear_bias: [N]
    """
    pid = tl.program_id(axis=0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    mean = tl.load(Mean_ptr + offs_m * Mean_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )
    rstd = tl.load(RSTD_ptr + offs_m * RSTD_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32) # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)): # , num_stages=1, loop_unroll_factor=1
        # Load the next block of A and B, generate a mask by checking the K dimension.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N), other=0.0) # [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        weight = tl.load(WEIGHT + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]

        if has_layernorm_bias:
            bias = tl.load(BIAS + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :] + bias[None, :] # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        else:
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :]

        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)] x [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(DTYPE) # [(BLOCK_SIZE_M, BLOCK_SIZE_N)]

    if has_linear_bias:
        linear_bias = tl.load(linear_bias_ptr + offs_n, mask=offs_n < N, other=0.0) # [(BLOCK_SIZE_N, )]
        c = c + linear_bias[None, :]

    c_ptrs = c_ptr + stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_second_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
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
            num_stages=4,
        )
    ],
    key=[]
)
@triton.jit
def _second_forward_kernel(
    # Pointers to matrices
    a_ptr, b_ptr, linear_bias_ptr, c_ptr,
    # Matrix dimensions
    M, N, K,
    WEIGHT, BIAS,
    Mean_ptr, RSTD_ptr,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    Mean_row_stride, RSTD_row_stride,
    has_layernorm_bias: tl.constexpr, has_linear_bias: tl.constexpr, 
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """
    Second kernel: calculate matmul. Normalize each input block loaded  
    a: [M, K] 
    b: [K, N]
    c: [M, N]
    linear_bias: [N]
    """
    pid = tl.program_id(axis=0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    mean = tl.load(Mean_ptr + offs_m * Mean_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )
    rstd = tl.load(RSTD_ptr + offs_m * RSTD_row_stride, mask= offs_m < M, other=0.0) # (BLOCK_SIZE_M, )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32) # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)): # , num_stages=1, loop_unroll_factor=1
        # Load the next block of A and B, generate a mask by checking the K dimension.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K), other=0.0) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_n[None, :] < N), other=0.0) # [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        weight = tl.load(WEIGHT + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]

        if has_layernorm_bias:
            bias = tl.load(BIAS + k * BLOCK_SIZE_K + offs_k, mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0) # [(BLOCK_SIZE_K, )]
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :] + bias[None, :] # [(BLOCK_SIZE_M, BLOCK_SIZE_K)]
        else:
            a = ((a - mean[:, None]) * rstd[:, None]) * weight[None, :]

        # We accumulate along the K dimension.
        accumulator = tl.dot(a, b, accumulator) # [(BLOCK_SIZE_M, BLOCK_SIZE_K)] x [(BLOCK_SIZE_K, BLOCK_SIZE_N)]

        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(DTYPE) # [(BLOCK_SIZE_M, BLOCK_SIZE_N)]

    if has_linear_bias:
        linear_bias = tl.load(linear_bias_ptr + offs_n, mask=offs_n < N, other=0.0) # [(BLOCK_SIZE_N, )]
        c = c + linear_bias[None, :]

    c_ptrs = c_ptr + stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_second_forward_kernel)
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
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_forward_kernel)
@triton.autotune(
    configs=[
        triton.Config(
            {},
            num_warps=8,
            num_stages=3,
        )
    ],
    key=[]
)
@triton.jit
def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)
    dy_ptr += row_idx * stride
    a_ptr = x_ptr + row_idx * stride * 2
    b_ptr = x_ptr + row_idx * stride * 2 + stride
    da_ptr = dx_ptr + row_idx * stride * 2
    db_ptr = dx_ptr + row_idx * stride * 2 + stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < D
    dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    sig_b = tl.sigmoid(b_row)
    silu_b = b_row * sig_b
    da_row = dy_row * silu_b
    db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
    tl.store(da_ptr + col_offsets, da_row, mask=mask)
    tl.store(db_ptr + col_offsets, db_row, mask=mask)

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.add_kernel(_swiglu_backward_kernel)
torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.constant_args={0: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 1: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 2: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 3: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 4: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 5: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 6: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 7: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 8: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 9: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 10: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 11: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 12: {'linear_bias_ptr': None, 'M': 157464, 'N': 4, 'K': 16, 'stride_am': 16, 'stride_ak': 1, 'stride_bk': 4, 'stride_bn': 1, 'stride_cm': 4, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.bfloat16, 'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'maxnreg': 168}, 13: {'stride_y': 256, 'D': 512, 'BLOCK_SIZE': 256}, 14: {'stride': 256, 'D': 256, 'BLOCK_SIZE': 256}, 15: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 16: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 17: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 18: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 19: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 20: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 21: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 22: {'linear_bias_ptr': None, 'M': 147456, 'N': 64, 'K': 128, 'stride_am': 128, 'stride_ak': 1, 'stride_bk': 64, 'stride_bn': 1, 'stride_cm': 64, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.bfloat16, 'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8, 'maxnreg': None}, 23: {'X_row_stride': 64, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 64, 'eps': 1e-05, 'BLOCK_SIZE': 64}, 24: {'X_row_stride': 64, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 64, 'eps': 1e-05, 'BLOCK_SIZE': 64}, 25: {'X_row_stride': 64, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 64, 'eps': 1e-05, 'BLOCK_SIZE': 64}, 26: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 27: {'X_row_stride': 64, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 64, 'eps': 1e-05, 'BLOCK_SIZE': 64}, 28: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 29: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 30: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 31: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 32: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 33: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 34: {'linear_bias_ptr': None, 'M': 147456, 'N': 128, 'K': 128, 'stride_am': 128, 'stride_ak': 1, 'stride_bk': 128, 'stride_bn': 1, 'stride_cm': 128, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.bfloat16, 'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8, 'maxnreg': None}, 35: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 36: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 37: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 38: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 39: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 40: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 41: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 42: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 43: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 44: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 45: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 46: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 47: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 48: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 49: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 50: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 51: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 52: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 53: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 54: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 55: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 56: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 57: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 58: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 59: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 60: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 61: {'linear_bias_ptr': None, 'M': 147456, 'N': 512, 'K': 128, 'stride_am': 128, 'stride_ak': 1, 'stride_bk': 512, 'stride_bn': 1, 'stride_cm': 512, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.float32, 'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 4, 'maxnreg': 255}, 62: {'stride_y': 256, 'D': 512, 'BLOCK_SIZE': 256}, 63: {'stride': 256, 'D': 256, 'BLOCK_SIZE': 256}, 64: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 65: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 66: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 67: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 68: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 69: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 70: {'linear_bias_ptr': None, 'M': 147456, 'N': 16, 'K': 128, 'stride_am': 128, 'stride_ak': 1, 'stride_bk': 16, 'stride_bn': 1, 'stride_cm': 16, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.float32, 'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 4, 'maxnreg': None}, 71: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 72: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 73: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 74: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 75: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 76: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 77: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 78: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 79: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 80: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 81: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 82: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 83: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 84: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 85: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 86: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 87: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 88: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 89: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 90: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 91: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 92: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 93: {'linear_bias_ptr': None, 'M': 147456, 'N': 128, 'K': 128, 'stride_am': 128, 'stride_ak': 1, 'stride_bk': 128, 'stride_bn': 1, 'stride_cm': 128, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.float32, 'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8, 'maxnreg': None}, 94: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 95: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 96: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 97: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 98: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 99: {'stride_y': 1536, 'D': 3072, 'BLOCK_SIZE': 2048}, 100: {'stride': 1536, 'D': 1536, 'BLOCK_SIZE': 2048}}

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    
    
    def forward(self, primals_4, primals_5, primals_7, primals_8, primals_9, primals_10, unsqueeze, getitem_1, rsqrt, view_10, view_12, view_14, le, le_1, le_2, permute_17, tangents_1):
        view_17 = torch.ops.aten.view.default(tangents_1, [629856, 16])
        permute_5 = torch.ops.aten.permute.default(view_17, [1, 0])
        mm_4 = torch.ops.aten.mm.default(permute_5, view_14);  permute_5 = view_14 = None
        permute_4 = torch.ops.aten.permute.default(primals_10, [1, 0]);  primals_10 = None
        permute_7 = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        mm_5 = torch.ops.aten.mm.default(view_17, permute_7);  view_17 = permute_7 = None
        view_18 = torch.ops.aten.view.default(mm_5, [4, 108, 27, 54, 16]);  mm_5 = None
        full_default = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(le, full_default, view_18);  le = view_18 = None
        view_19 = torch.ops.aten.view.default(where, [629856, 16]);  where = None
        permute_9 = torch.ops.aten.permute.default(view_19, [1, 0])
        mm_6 = torch.ops.aten.mm.default(permute_9, view_12);  permute_9 = view_12 = None
        permute_3 = torch.ops.aten.permute.default(primals_9, [1, 0]);  primals_9 = None
        permute_11 = torch.ops.aten.permute.default(permute_3, [1, 0]);  permute_3 = None
        mm_7 = torch.ops.aten.mm.default(view_19, permute_11);  view_19 = permute_11 = None
        view_20 = torch.ops.aten.view.default(mm_7, [4, 108, 27, 54, 16]);  mm_7 = None
        where_1 = torch.ops.aten.where.self(le_1, full_default, view_20);  le_1 = view_20 = None
        view_21 = torch.ops.aten.view.default(where_1, [629856, 16]);  where_1 = None
        permute_13 = torch.ops.aten.permute.default(view_21, [1, 0])
        mm_8 = torch.ops.aten.mm.default(permute_13, view_10);  permute_13 = view_10 = None
        permute_2 = torch.ops.aten.permute.default(primals_8, [1, 0]);  primals_8 = None
        permute_15 = torch.ops.aten.permute.default(permute_2, [1, 0]);  permute_2 = None
        mm_9 = torch.ops.aten.mm.default(view_21, permute_15);  view_21 = permute_15 = None
        view_22 = torch.ops.aten.view.default(mm_9, [4, 108, 27, 54, 16]);  mm_9 = None
        add_7 = torch.ops.aten.add.Tensor(tangents_1, view_22);  tangents_1 = view_22 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(add_7, [2], True)
        squeeze = torch.ops.aten.squeeze.dim(sum_1, 2);  sum_1 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(add_7, [0], True)
        sum_3 = torch.ops.aten.sum.dim_IntList(add_7, [3], True);  add_7 = None
        squeeze_1 = torch.ops.aten.squeeze.dim(sum_3, 3);  sum_3 = None
        slice_7 = torch.ops.aten.slice.Tensor(squeeze, 2, 0, 27)
        slice_8 = torch.ops.aten.slice.Tensor(squeeze, 2, 27, 54);  squeeze = None
        full_default_2 = torch.ops.aten.full.default([4, 109, 27, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        slice_scatter = torch.ops.aten.slice_scatter.default(full_default_2, slice_8, 1, 1, 9223372036854775807);  slice_8 = None
        slice_scatter_1 = torch.ops.aten.slice_scatter.default(full_default_2, slice_7, 1, 0, -1);  full_default_2 = slice_7 = None
        add_8 = torch.ops.aten.add.Tensor(slice_scatter, slice_scatter_1);  slice_scatter = slice_scatter_1 = None
        constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(add_8, [0, 0, 0, 0, -1, 0]);  add_8 = None
        cat_3 = torch.ops.aten.cat.default([squeeze_1, constant_pad_nd_6], 3);  squeeze_1 = constant_pad_nd_6 = None
        view_23 = torch.ops.aten.view.default(cat_3, [4, 2916, 32]);  cat_3 = None
        constant_pad_nd_7 = torch.ops.aten.constant_pad_nd.default(view_23, [0, 0, 0, -25]);  view_23 = None
        where_2 = torch.ops.aten.where.self(le_2, full_default, constant_pad_nd_7);  le_2 = full_default = constant_pad_nd_7 = None
        view_24 = torch.ops.aten.view.default(where_2, [11564, 32]);  where_2 = None
        mm_10 = torch.ops.aten.mm.default(permute_17, view_24);  permute_17 = None
        permute_18 = torch.ops.aten.permute.default(primals_7, [1, 0]);  primals_7 = None
        mm_11 = torch.ops.aten.mm.default(view_24, permute_18);  view_24 = permute_18 = None
        view_25 = torch.ops.aten.view.default(mm_11, [4, 2891, 128]);  mm_11 = None
        mul_4 = torch.ops.aten.mul.Tensor(view_25, primals_5);  primals_5 = None
        mul_5 = torch.ops.aten.mul.Tensor(mul_4, 128)
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_4, [2], True)
        sub = torch.ops.aten.sub.Tensor(primals_4, getitem_1);  primals_4 = getitem_1 = None
        mul_1 = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_6 = torch.ops.aten.mul.Tensor(mul_4, mul_1);  mul_4 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(mul_6, [2], True);  mul_6 = None
        mul_7 = torch.ops.aten.mul.Tensor(mul_1, sum_5);  sum_5 = None
        sub_2 = torch.ops.aten.sub.Tensor(mul_5, sum_4);  mul_5 = sum_4 = None
        sub_3 = torch.ops.aten.sub.Tensor(sub_2, mul_7);  sub_2 = mul_7 = None
        div = torch.ops.aten.div.Tensor(rsqrt, 128);  rsqrt = None
        mul_8 = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_9 = torch.ops.aten.mul.Tensor(view_25, mul_1);  mul_1 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(mul_9, [0, 1]);  mul_9 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(view_25, [0, 1]);  view_25 = None
        view_26 = torch.ops.aten.view.default(sum_2, [1, 157464, 16])
        full_default_5 = torch.ops.aten.full.default([1, 147456, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        expand_2 = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 16]);  unsqueeze = None
        scatter_add = torch.ops.aten.scatter_add.default(full_default_5, 1, expand_2, view_26);  full_default_5 = expand_2 = view_26 = None
        view_27 = torch.ops.aten.view.default(scatter_add, [1, 384, 384, 16]);  scatter_add = None
        return (None, view_27, sum_2, mul_8, sum_6, sum_7, mm_10, mm_8, mm_6, mm_4, None)
        
def load_args(reader):
    buf0 = reader.storage(None, 5920768, device=device(type='cuda', index=0))
    reader.tensor(buf0, (4, 2891, 128), is_leaf=True)  # primals_4
    buf1 = reader.storage(None, 512, device=device(type='cuda', index=0))
    reader.tensor(buf1, (128,), is_leaf=True)  # primals_5
    buf2 = reader.storage(None, 16384, device=device(type='cuda', index=0))
    reader.tensor(buf2, (128, 32), is_leaf=True)  # primals_7
    buf3 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf3, (16, 16), is_leaf=True)  # primals_8
    buf4 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf4, (16, 16), is_leaf=True)  # primals_9
    buf5 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf5, (16, 16), is_leaf=True)  # primals_10
    buf6 = reader.storage(None, 1259712, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf6, (1, 157464, 1), dtype=torch.int64, is_leaf=True)  # unsqueeze
    buf7 = reader.storage(None, 46508, device=device(type='cuda', index=0))
    reader.tensor(buf7, (4, 2891, 1), (2912, 1, 1), is_leaf=True)  # getitem_1
    buf8 = reader.storage(None, 46508, device=device(type='cuda', index=0))
    reader.tensor(buf8, (4, 2891, 1), (2912, 1, 1), is_leaf=True)  # rsqrt
    buf9 = reader.storage(None, 40310784, device=device(type='cuda', index=0))
    reader.tensor(buf9, (629856, 16), is_leaf=True)  # view_10
    buf10 = reader.storage(None, 40310784, device=device(type='cuda', index=0))
    reader.tensor(buf10, (629856, 16), is_leaf=True)  # view_12
    buf11 = reader.storage(None, 40310784, device=device(type='cuda', index=0))
    reader.tensor(buf11, (629856, 16), is_leaf=True)  # view_14
    buf12 = reader.storage(None, 10119072, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf12, (4, 108, 27, 54, 16), (2529792, 23424, 864, 16, 1), dtype=torch.bool, is_leaf=True)  # le
    buf13 = reader.storage(None, 10119072, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf13, (4, 108, 27, 54, 16), (2529792, 23424, 864, 16, 1), dtype=torch.bool, is_leaf=True)  # le_1
    buf14 = reader.storage(None, 370144, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf14, (4, 2891, 32), (92544, 32, 1), dtype=torch.bool, is_leaf=True)  # le_2
    buf15 = reader.storage(None, 5920768, device=device(type='cuda', index=0))
    reader.tensor(buf15, (128, 11564), (1, 128), is_leaf=True)  # permute_17
    buf16 = reader.storage(None, 40310784, device=device(type='cuda', index=0))
    reader.tensor(buf16, (4, 108, 27, 54, 16), is_leaf=True)  # tangents_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)