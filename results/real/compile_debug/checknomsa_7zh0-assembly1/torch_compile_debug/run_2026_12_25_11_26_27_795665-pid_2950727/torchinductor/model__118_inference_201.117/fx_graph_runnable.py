
import os
os.environ['TORCH_COMPILE_DEBUG_DIR'] = 'profiling/results/real/compile_debug/checknomsa_7zh0-assembly1'
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/tmp/mf_real_inductor_3857048'
os.environ['TORCH_COMPILE_DEBUG'] = '1'
os.environ['TRITON_CACHE_DIR'] = '/tmp/mf_real_triton_3857048'
os.environ['PYTORCH_NVML_BASED_CUDA_CHECK'] = '1'
os.environ['_TORCHINDUCTOR_PYOBJECT_TENSOR_DATA_PTR'] = '281469277191200'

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
torch._inductor.config.inplace_buffers = True
torch._inductor.config.deterministic = False
torch._inductor.config.comprehensive_padding = True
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
torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.constant_args={0: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 1: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 2: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 3: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 4: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 5: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 6: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 7: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 8: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 9: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 10: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 11: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 12: {'linear_bias_ptr': None, 'M': 163296, 'N': 4, 'K': 16, 'stride_am': 16, 'stride_ak': 1, 'stride_bk': 4, 'stride_bn': 1, 'stride_cm': 4, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.bfloat16, 'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 16, 'GROUP_SIZE_M': 8, 'maxnreg': 168}, 13: {'stride_y': 256, 'D': 512, 'BLOCK_SIZE': 256}, 14: {'stride': 256, 'D': 256, 'BLOCK_SIZE': 256}, 15: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}, 16: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 17: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 18: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 19: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 20: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 21: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 22: {'linear_bias_ptr': None, 'M': 147456, 'N': 64, 'K': 128, 'stride_am': 128, 'stride_ak': 1, 'stride_bk': 64, 'stride_bn': 1, 'stride_cm': 64, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.bfloat16, 'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8, 'maxnreg': None}, 23: {'X_row_stride': 64, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 64, 'eps': 1e-05, 'BLOCK_SIZE': 64}, 24: {'X_row_stride': 64, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 64, 'eps': 1e-05, 'BLOCK_SIZE': 64}, 25: {'X_row_stride': 64, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 64, 'eps': 1e-05, 'BLOCK_SIZE': 64}, 26: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 27: {'X_row_stride': 64, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 64, 'eps': 1e-05, 'BLOCK_SIZE': 64}, 28: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 29: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 30: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 31: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 32: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 33: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 34: {'linear_bias_ptr': None, 'M': 147456, 'N': 128, 'K': 128, 'stride_am': 128, 'stride_ak': 1, 'stride_bk': 128, 'stride_bn': 1, 'stride_cm': 128, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.bfloat16, 'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8, 'maxnreg': None}, 35: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 36: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 37: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 38: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 39: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 40: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 41: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 42: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 43: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 44: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 45: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 46: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 47: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 48: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 49: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 50: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 51: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 52: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 53: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 54: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 55: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 56: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 57: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 58: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 59: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 60: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 61: {'linear_bias_ptr': None, 'M': 147456, 'N': 512, 'K': 128, 'stride_am': 128, 'stride_ak': 1, 'stride_bk': 512, 'stride_bn': 1, 'stride_cm': 512, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.float32, 'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 4, 'maxnreg': 255}, 62: {'stride_y': 256, 'D': 512, 'BLOCK_SIZE': 256}, 63: {'stride': 256, 'D': 256, 'BLOCK_SIZE': 256}, 64: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 65: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 66: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 67: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 68: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 69: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 70: {'linear_bias_ptr': None, 'M': 147456, 'N': 16, 'K': 128, 'stride_am': 128, 'stride_ak': 1, 'stride_bk': 16, 'stride_bn': 1, 'stride_cm': 16, 'stride_cn': 1, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'has_layernorm_bias': True, 'has_linear_bias': False, 'DTYPE': triton.language.float32, 'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 4, 'maxnreg': None}, 71: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 72: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 73: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 74: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 75: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 76: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 77: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 78: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 79: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 80: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}, 81: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 82: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 83: {'stride_y': 1602, 'D': 3204, 'BLOCK_SIZE': 2048}, 84: {'stride': 1602, 'D': 1602, 'BLOCK_SIZE': 2048}, 85: {'X_row_stride': 128, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 128, 'eps': 1e-05, 'BLOCK_SIZE': 128}}

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    
    
    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1, arg492_1, arg493_1, arg494_1, arg495_1, arg496_1, arg497_1, arg498_1, arg499_1, arg500_1, arg501_1, arg502_1, arg503_1, arg504_1, arg505_1, arg506_1, arg507_1, arg508_1, arg509_1, arg510_1, arg511_1, arg512_1, arg513_1, arg514_1, arg515_1, arg516_1, arg517_1, arg518_1, arg519_1, arg520_1, arg521_1, arg522_1, arg523_1, arg524_1, arg525_1, arg526_1):
        slice_1 = torch.ops.aten.slice.Tensor(arg175_1, 1, 5, 13)
        slice_2 = torch.ops.aten.slice.Tensor(arg175_1, 1, 22, 33)
        slice_3 = torch.ops.aten.slice.Tensor(arg175_1, 1, 33, 40)
        slice_4 = torch.ops.aten.slice.Tensor(arg175_1, 1, 44, 53)
        slice_5 = torch.ops.aten.slice.Tensor(arg175_1, 1, 53, 64)
        slice_6 = torch.ops.aten.slice.Tensor(arg175_1, 1, 68, 79)
        slice_7 = torch.ops.aten.slice.Tensor(arg175_1, 1, 79, 90)
        slice_8 = torch.ops.aten.slice.Tensor(arg175_1, 1, 99, 110)
        slice_9 = torch.ops.aten.slice.Tensor(arg175_1, 1, 110, 121)
        slice_10 = torch.ops.aten.slice.Tensor(arg175_1, 1, 121, 128)
        slice_11 = torch.ops.aten.slice.Tensor(arg175_1, 1, 128, 139)
        slice_12 = torch.ops.aten.slice.Tensor(arg175_1, 1, 139, 147)
        slice_13 = torch.ops.aten.slice.Tensor(arg175_1, 1, 147, 155)
        slice_14 = torch.ops.aten.slice.Tensor(arg175_1, 1, 155, 163)
        slice_15 = torch.ops.aten.slice.Tensor(arg175_1, 1, 169, 177)
        slice_16 = torch.ops.aten.slice.Tensor(arg175_1, 1, 188, 195)
        slice_17 = torch.ops.aten.slice.Tensor(arg175_1, 1, 202, 213)
        slice_18 = torch.ops.aten.slice.Tensor(arg175_1, 1, 218, 229)
        slice_19 = torch.ops.aten.slice.Tensor(arg175_1, 1, 229, 237)
        slice_20 = torch.ops.aten.slice.Tensor(arg175_1, 1, 237, 248)
        slice_21 = torch.ops.aten.slice.Tensor(arg175_1, 1, 248, 255)
        slice_22 = torch.ops.aten.slice.Tensor(arg175_1, 1, 259, 266)
        slice_23 = torch.ops.aten.slice.Tensor(arg175_1, 1, 266, 273)
        slice_24 = torch.ops.aten.slice.Tensor(arg175_1, 1, 273, 284)
        slice_25 = torch.ops.aten.slice.Tensor(arg175_1, 1, 284, 292)
        slice_26 = torch.ops.aten.slice.Tensor(arg175_1, 1, 319, 327)
        slice_27 = torch.ops.aten.slice.Tensor(arg175_1, 1, 337, 349)
        slice_28 = torch.ops.aten.slice.Tensor(arg175_1, 1, 369, 380)
        slice_29 = torch.ops.aten.slice.Tensor(arg175_1, 1, 412, 420)
        slice_30 = torch.ops.aten.slice.Tensor(arg175_1, 1, 425, 434)
        slice_31 = torch.ops.aten.slice.Tensor(arg175_1, 1, 434, 445)
        slice_32 = torch.ops.aten.slice.Tensor(arg175_1, 1, 482, 491)
        slice_33 = torch.ops.aten.slice.Tensor(arg175_1, 1, 491, 500)
        slice_34 = torch.ops.aten.slice.Tensor(arg175_1, 1, 500, 509)
        slice_35 = torch.ops.aten.slice.Tensor(arg175_1, 1, 531, 542)
        slice_36 = torch.ops.aten.slice.Tensor(arg175_1, 1, 553, 564)
        slice_37 = torch.ops.aten.slice.Tensor(arg175_1, 1, 579, 590)
        slice_38 = torch.ops.aten.slice.Tensor(arg175_1, 1, 590, 602)
        slice_39 = torch.ops.aten.slice.Tensor(arg175_1, 1, 602, 610)
        slice_40 = torch.ops.aten.slice.Tensor(arg175_1, 1, 610, 618)
        slice_41 = torch.ops.aten.slice.Tensor(arg175_1, 1, 618, 627)
        slice_42 = torch.ops.aten.slice.Tensor(arg175_1, 1, 645, 653)
        slice_43 = torch.ops.aten.slice.Tensor(arg175_1, 1, 663, 674)
        slice_44 = torch.ops.aten.slice.Tensor(arg175_1, 1, 689, 700)
        slice_45 = torch.ops.aten.slice.Tensor(arg175_1, 1, 718, 726)
        slice_46 = torch.ops.aten.slice.Tensor(arg175_1, 1, 726, 733)
        slice_47 = torch.ops.aten.slice.Tensor(arg175_1, 1, 746, 757)
        slice_48 = torch.ops.aten.slice.Tensor(arg175_1, 1, 779, 790)
        slice_49 = torch.ops.aten.slice.Tensor(arg175_1, 1, 790, 802)
        slice_50 = torch.ops.aten.slice.Tensor(arg175_1, 1, 852, 859)
        slice_51 = torch.ops.aten.slice.Tensor(arg175_1, 1, 865, 874)
        slice_52 = torch.ops.aten.slice.Tensor(arg175_1, 1, 874, 885)
        slice_53 = torch.ops.aten.slice.Tensor(arg175_1, 1, 885, 893)
        slice_54 = torch.ops.aten.slice.Tensor(arg175_1, 1, 893, 901)
        slice_55 = torch.ops.aten.slice.Tensor(arg175_1, 1, 901, 908)
        slice_56 = torch.ops.aten.slice.Tensor(arg175_1, 1, 914, 921)
        slice_57 = torch.ops.aten.slice.Tensor(arg175_1, 1, 956, 964)
        slice_58 = torch.ops.aten.slice.Tensor(arg175_1, 1, 964, 972)
        slice_59 = torch.ops.aten.slice.Tensor(arg175_1, 1, 972, 980)
        slice_60 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1009, 1017)
        slice_61 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1025, 1033)
        slice_62 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1037, 1048)
        slice_63 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1048, 1056)
        slice_64 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1072, 1083)
        slice_65 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1090, 1098)
        slice_66 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1102, 1114)
        slice_67 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1124, 1132)
        slice_68 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1132, 1143)
        slice_69 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1143, 1155)
        slice_70 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1159, 1170)
        slice_71 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1178, 1185)
        slice_72 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1193, 1205)
        slice_73 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1205, 1213)
        slice_74 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1213, 1221)
        slice_75 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1233, 1241)
        slice_76 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1245, 1252)
        slice_77 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1256, 1263)
        slice_78 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1274, 1281)
        slice_79 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1281, 1288)
        slice_80 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1288, 1295)
        slice_81 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1300, 1311)
        slice_82 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1331, 1342)
        slice_83 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1349, 1356)
        slice_84 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1356, 1367)
        slice_85 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1367, 1374)
        slice_86 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1382, 1393)
        slice_87 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1393, 1404)
        slice_88 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1404, 1415)
        slice_89 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1415, 1423)
        slice_90 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1436, 1443)
        slice_91 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1443, 1454)
        slice_92 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1513, 1525)
        slice_93 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1525, 1532)
        slice_94 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1540, 1547)
        slice_95 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1554, 1563)
        slice_96 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1571, 1578)
        slice_97 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1606, 1617)
        slice_98 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1617, 1628)
        slice_99 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1636, 1643)
        slice_100 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1655, 1662)
        slice_101 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1687, 1698)
        slice_102 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1698, 1709)
        slice_103 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1716, 1724)
        slice_104 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1752, 1760)
        slice_105 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1784, 1796)
        slice_106 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1796, 1807)
        slice_107 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1874, 1882)
        slice_108 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1902, 1910)
        slice_109 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1923, 1934)
        slice_110 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1934, 1942)
        slice_111 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1942, 1953)
        slice_112 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1953, 1961)
        slice_113 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1961, 1969)
        slice_114 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1969, 1981)
        slice_115 = torch.ops.aten.slice.Tensor(arg175_1, 1, 1981, 1993)
        slice_116 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2007, 2014)
        slice_117 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2014, 2021)
        slice_118 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2028, 2037)
        slice_119 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2050, 2061)
        slice_120 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2075, 2083)
        slice_121 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2098, 2109)
        slice_122 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2131, 2139)
        slice_123 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2153, 2161)
        slice_124 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2178, 2186)
        slice_125 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2186, 2197)
        slice_126 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2197, 2208)
        slice_127 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2248, 2255)
        slice_128 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2262, 2270)
        slice_129 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2270, 2279)
        slice_130 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2279, 2288)
        slice_131 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2288, 2295)
        slice_132 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2322, 2333)
        slice_133 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2333, 2341)
        slice_134 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2341, 2349)
        slice_135 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2349, 2357)
        slice_136 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2357, 2364)
        slice_137 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2364, 2375)
        slice_138 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2406, 2417)
        slice_139 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2439, 2447)
        slice_140 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2455, 2463)
        slice_141 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2471, 2482)
        slice_142 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2501, 2512)
        slice_143 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2530, 2537)
        slice_144 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2537, 2544)
        slice_145 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2544, 2556)
        slice_146 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2569, 2577)
        slice_147 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2577, 2584)
        slice_148 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2592, 2603)
        slice_149 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2603, 2611)
        slice_150 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2647, 2655)
        slice_151 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2655, 2667)
        slice_152 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2675, 2683)
        slice_153 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2683, 2694)
        slice_154 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2694, 2705)
        slice_155 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2723, 2730)
        slice_156 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2730, 2737)
        slice_157 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2737, 2746)
        slice_158 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2746, 2754)
        slice_159 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2770, 2778)
        slice_160 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2778, 2786)
        slice_161 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2794, 2802)
        slice_162 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2802, 2810)
        slice_163 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2825, 2834)
        slice_164 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2834, 2845)
        slice_165 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2845, 2853)
        slice_166 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2857, 2868)
        slice_167 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2868, 2879)
        slice_168 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2879, 2887)
        slice_169 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2894, 2905)
        slice_170 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2937, 2944)
        slice_171 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2953, 2960)
        slice_172 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2971, 2979)
        slice_173 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2979, 2986)
        slice_174 = torch.ops.aten.slice.Tensor(arg175_1, 1, 2998, 3009)
        slice_175 = torch.ops.aten.slice.Tensor(arg175_1, 1, 3009, 3017);  arg175_1 = None
        index = torch.ops.aten.index.Tensor(arg0_1, [arg176_1]);  arg0_1 = None
        index_1 = torch.ops.aten.index.Tensor(arg351_1, [arg176_1]);  arg351_1 = None
        constant_pad_nd = torch.ops.aten.constant_pad_nd.default(index, [0, 0, 0, 4], 0.0);  index = None
        constant_pad_nd_1 = torch.ops.aten.constant_pad_nd.default(index_1, [0, 4], 0.0);  index_1 = None
        index_2 = torch.ops.aten.index.Tensor(arg1_1, [arg177_1]);  arg1_1 = None
        index_3 = torch.ops.aten.index.Tensor(arg352_1, [arg177_1]);  arg352_1 = None
        constant_pad_nd_2 = torch.ops.aten.constant_pad_nd.default(index_2, [0, 0, 0, 1], 0.0);  index_2 = None
        constant_pad_nd_3 = torch.ops.aten.constant_pad_nd.default(index_3, [0, 1], 0.0);  index_3 = None
        index_4 = torch.ops.aten.index.Tensor(arg2_1, [arg178_1]);  arg2_1 = None
        index_5 = torch.ops.aten.index.Tensor(arg353_1, [arg178_1]);  arg353_1 = None
        constant_pad_nd_4 = torch.ops.aten.constant_pad_nd.default(index_4, [0, 0, 0, 5], 0.0);  index_4 = None
        constant_pad_nd_5 = torch.ops.aten.constant_pad_nd.default(index_5, [0, 5], 0.0);  index_5 = None
        index_6 = torch.ops.aten.index.Tensor(arg3_1, [arg179_1]);  arg3_1 = None
        index_7 = torch.ops.aten.index.Tensor(arg354_1, [arg179_1]);  arg354_1 = None
        constant_pad_nd_6 = torch.ops.aten.constant_pad_nd.default(index_6, [0, 0, 0, 3], 0.0);  index_6 = None
        constant_pad_nd_7 = torch.ops.aten.constant_pad_nd.default(index_7, [0, 3], 0.0);  index_7 = None
        index_8 = torch.ops.aten.index.Tensor(arg4_1, [arg180_1]);  arg4_1 = None
        index_9 = torch.ops.aten.index.Tensor(arg355_1, [arg180_1]);  arg355_1 = None
        constant_pad_nd_8 = torch.ops.aten.constant_pad_nd.default(index_8, [0, 0, 0, 1], 0.0);  index_8 = None
        constant_pad_nd_9 = torch.ops.aten.constant_pad_nd.default(index_9, [0, 1], 0.0);  index_9 = None
        index_10 = torch.ops.aten.index.Tensor(arg5_1, [arg181_1]);  arg5_1 = None
        index_11 = torch.ops.aten.index.Tensor(arg356_1, [arg181_1]);  arg356_1 = None
        constant_pad_nd_10 = torch.ops.aten.constant_pad_nd.default(index_10, [0, 0, 0, 1], 0.0);  index_10 = None
        constant_pad_nd_11 = torch.ops.aten.constant_pad_nd.default(index_11, [0, 1], 0.0);  index_11 = None
        index_12 = torch.ops.aten.index.Tensor(arg6_1, [arg182_1]);  arg6_1 = None
        index_13 = torch.ops.aten.index.Tensor(arg357_1, [arg182_1]);  arg357_1 = None
        constant_pad_nd_12 = torch.ops.aten.constant_pad_nd.default(index_12, [0, 0, 0, 1], 0.0);  index_12 = None
        constant_pad_nd_13 = torch.ops.aten.constant_pad_nd.default(index_13, [0, 1], 0.0);  index_13 = None
        index_14 = torch.ops.aten.index.Tensor(arg7_1, [arg183_1]);  arg7_1 = None
        index_15 = torch.ops.aten.index.Tensor(arg358_1, [arg183_1]);  arg358_1 = None
        constant_pad_nd_14 = torch.ops.aten.constant_pad_nd.default(index_14, [0, 0, 0, 1], 0.0);  index_14 = None
        constant_pad_nd_15 = torch.ops.aten.constant_pad_nd.default(index_15, [0, 1], 0.0);  index_15 = None
        index_16 = torch.ops.aten.index.Tensor(arg8_1, [arg184_1]);  arg8_1 = None
        index_17 = torch.ops.aten.index.Tensor(arg359_1, [arg184_1]);  arg359_1 = None
        constant_pad_nd_16 = torch.ops.aten.constant_pad_nd.default(index_16, [0, 0, 0, 1], 0.0);  index_16 = None
        constant_pad_nd_17 = torch.ops.aten.constant_pad_nd.default(index_17, [0, 1], 0.0);  index_17 = None
        index_18 = torch.ops.aten.index.Tensor(arg9_1, [arg185_1]);  arg9_1 = None
        index_19 = torch.ops.aten.index.Tensor(arg360_1, [arg185_1]);  arg360_1 = None
        constant_pad_nd_18 = torch.ops.aten.constant_pad_nd.default(index_18, [0, 0, 0, 5], 0.0);  index_18 = None
        constant_pad_nd_19 = torch.ops.aten.constant_pad_nd.default(index_19, [0, 5], 0.0);  index_19 = None
        index_20 = torch.ops.aten.index.Tensor(arg10_1, [arg186_1]);  arg10_1 = None
        index_21 = torch.ops.aten.index.Tensor(arg361_1, [arg186_1]);  arg361_1 = None
        constant_pad_nd_20 = torch.ops.aten.constant_pad_nd.default(index_20, [0, 0, 0, 1], 0.0);  index_20 = None
        constant_pad_nd_21 = torch.ops.aten.constant_pad_nd.default(index_21, [0, 1], 0.0);  index_21 = None
        index_22 = torch.ops.aten.index.Tensor(arg11_1, [arg187_1]);  arg11_1 = None
        index_23 = torch.ops.aten.index.Tensor(arg362_1, [arg187_1]);  arg362_1 = None
        constant_pad_nd_22 = torch.ops.aten.constant_pad_nd.default(index_22, [0, 0, 0, 4], 0.0);  index_22 = None
        constant_pad_nd_23 = torch.ops.aten.constant_pad_nd.default(index_23, [0, 4], 0.0);  index_23 = None
        index_24 = torch.ops.aten.index.Tensor(arg12_1, [arg188_1]);  arg12_1 = None
        index_25 = torch.ops.aten.index.Tensor(arg363_1, [arg188_1]);  arg363_1 = None
        constant_pad_nd_24 = torch.ops.aten.constant_pad_nd.default(index_24, [0, 0, 0, 4], 0.0);  index_24 = None
        constant_pad_nd_25 = torch.ops.aten.constant_pad_nd.default(index_25, [0, 4], 0.0);  index_25 = None
        index_26 = torch.ops.aten.index.Tensor(arg13_1, [arg189_1]);  arg13_1 = None
        index_27 = torch.ops.aten.index.Tensor(arg364_1, [arg189_1]);  arg364_1 = None
        constant_pad_nd_26 = torch.ops.aten.constant_pad_nd.default(index_26, [0, 0, 0, 4], 0.0);  index_26 = None
        constant_pad_nd_27 = torch.ops.aten.constant_pad_nd.default(index_27, [0, 4], 0.0);  index_27 = None
        index_28 = torch.ops.aten.index.Tensor(arg14_1, [arg190_1]);  arg14_1 = None
        index_29 = torch.ops.aten.index.Tensor(arg365_1, [arg190_1]);  arg365_1 = None
        constant_pad_nd_28 = torch.ops.aten.constant_pad_nd.default(index_28, [0, 0, 0, 4], 0.0);  index_28 = None
        constant_pad_nd_29 = torch.ops.aten.constant_pad_nd.default(index_29, [0, 4], 0.0);  index_29 = None
        index_30 = torch.ops.aten.index.Tensor(arg15_1, [arg191_1]);  arg15_1 = None
        index_31 = torch.ops.aten.index.Tensor(arg366_1, [arg191_1]);  arg366_1 = None
        constant_pad_nd_30 = torch.ops.aten.constant_pad_nd.default(index_30, [0, 0, 0, 5], 0.0);  index_30 = None
        constant_pad_nd_31 = torch.ops.aten.constant_pad_nd.default(index_31, [0, 5], 0.0);  index_31 = None
        index_32 = torch.ops.aten.index.Tensor(arg16_1, [arg192_1]);  arg16_1 = None
        index_33 = torch.ops.aten.index.Tensor(arg367_1, [arg192_1]);  arg367_1 = None
        constant_pad_nd_32 = torch.ops.aten.constant_pad_nd.default(index_32, [0, 0, 0, 1], 0.0);  index_32 = None
        constant_pad_nd_33 = torch.ops.aten.constant_pad_nd.default(index_33, [0, 1], 0.0);  index_33 = None
        index_34 = torch.ops.aten.index.Tensor(arg17_1, [arg193_1]);  arg17_1 = None
        index_35 = torch.ops.aten.index.Tensor(arg368_1, [arg193_1]);  arg368_1 = None
        constant_pad_nd_34 = torch.ops.aten.constant_pad_nd.default(index_34, [0, 0, 0, 1], 0.0);  index_34 = None
        constant_pad_nd_35 = torch.ops.aten.constant_pad_nd.default(index_35, [0, 1], 0.0);  index_35 = None
        index_36 = torch.ops.aten.index.Tensor(arg18_1, [arg194_1]);  arg18_1 = None
        index_37 = torch.ops.aten.index.Tensor(arg369_1, [arg194_1]);  arg369_1 = None
        constant_pad_nd_36 = torch.ops.aten.constant_pad_nd.default(index_36, [0, 0, 0, 4], 0.0);  index_36 = None
        constant_pad_nd_37 = torch.ops.aten.constant_pad_nd.default(index_37, [0, 4], 0.0);  index_37 = None
        index_38 = torch.ops.aten.index.Tensor(arg19_1, [arg195_1]);  arg19_1 = None
        index_39 = torch.ops.aten.index.Tensor(arg370_1, [arg195_1]);  arg370_1 = None
        constant_pad_nd_38 = torch.ops.aten.constant_pad_nd.default(index_38, [0, 0, 0, 1], 0.0);  index_38 = None
        constant_pad_nd_39 = torch.ops.aten.constant_pad_nd.default(index_39, [0, 1], 0.0);  index_39 = None
        index_40 = torch.ops.aten.index.Tensor(arg20_1, [arg196_1]);  arg20_1 = None
        index_41 = torch.ops.aten.index.Tensor(arg371_1, [arg196_1]);  arg371_1 = None
        constant_pad_nd_40 = torch.ops.aten.constant_pad_nd.default(index_40, [0, 0, 0, 5], 0.0);  index_40 = None
        constant_pad_nd_41 = torch.ops.aten.constant_pad_nd.default(index_41, [0, 5], 0.0);  index_41 = None
        index_42 = torch.ops.aten.index.Tensor(arg21_1, [arg197_1]);  arg21_1 = None
        index_43 = torch.ops.aten.index.Tensor(arg372_1, [arg197_1]);  arg372_1 = None
        constant_pad_nd_42 = torch.ops.aten.constant_pad_nd.default(index_42, [0, 0, 0, 5], 0.0);  index_42 = None
        constant_pad_nd_43 = torch.ops.aten.constant_pad_nd.default(index_43, [0, 5], 0.0);  index_43 = None
        index_44 = torch.ops.aten.index.Tensor(arg22_1, [arg198_1]);  arg22_1 = None
        index_45 = torch.ops.aten.index.Tensor(arg373_1, [arg198_1]);  arg373_1 = None
        constant_pad_nd_44 = torch.ops.aten.constant_pad_nd.default(index_44, [0, 0, 0, 5], 0.0);  index_44 = None
        constant_pad_nd_45 = torch.ops.aten.constant_pad_nd.default(index_45, [0, 5], 0.0);  index_45 = None
        index_46 = torch.ops.aten.index.Tensor(arg23_1, [arg199_1]);  arg23_1 = None
        index_47 = torch.ops.aten.index.Tensor(arg374_1, [arg199_1]);  arg374_1 = None
        constant_pad_nd_46 = torch.ops.aten.constant_pad_nd.default(index_46, [0, 0, 0, 1], 0.0);  index_46 = None
        constant_pad_nd_47 = torch.ops.aten.constant_pad_nd.default(index_47, [0, 1], 0.0);  index_47 = None
        index_48 = torch.ops.aten.index.Tensor(arg24_1, [arg200_1]);  arg24_1 = None
        index_49 = torch.ops.aten.index.Tensor(arg375_1, [arg200_1]);  arg375_1 = None
        constant_pad_nd_48 = torch.ops.aten.constant_pad_nd.default(index_48, [0, 0, 0, 4], 0.0);  index_48 = None
        constant_pad_nd_49 = torch.ops.aten.constant_pad_nd.default(index_49, [0, 4], 0.0);  index_49 = None
        index_50 = torch.ops.aten.index.Tensor(arg25_1, [arg201_1]);  arg25_1 = None
        index_51 = torch.ops.aten.index.Tensor(arg376_1, [arg201_1]);  arg376_1 = None
        constant_pad_nd_50 = torch.ops.aten.constant_pad_nd.default(index_50, [0, 0, 0, 4], 0.0);  index_50 = None
        constant_pad_nd_51 = torch.ops.aten.constant_pad_nd.default(index_51, [0, 4], 0.0);  index_51 = None
        index_52 = torch.ops.aten.index.Tensor(arg26_1, [arg202_1]);  arg26_1 = None
        index_53 = torch.ops.aten.index.Tensor(arg377_1, [arg202_1]);  arg377_1 = None
        index_54 = torch.ops.aten.index.Tensor(arg27_1, [arg203_1]);  arg27_1 = None
        index_55 = torch.ops.aten.index.Tensor(arg378_1, [arg203_1]);  arg378_1 = None
        constant_pad_nd_52 = torch.ops.aten.constant_pad_nd.default(index_54, [0, 0, 0, 1], 0.0);  index_54 = None
        constant_pad_nd_53 = torch.ops.aten.constant_pad_nd.default(index_55, [0, 1], 0.0);  index_55 = None
        index_56 = torch.ops.aten.index.Tensor(arg28_1, [arg204_1]);  arg28_1 = None
        index_57 = torch.ops.aten.index.Tensor(arg379_1, [arg204_1]);  arg379_1 = None
        constant_pad_nd_54 = torch.ops.aten.constant_pad_nd.default(index_56, [0, 0, 0, 4], 0.0);  index_56 = None
        constant_pad_nd_55 = torch.ops.aten.constant_pad_nd.default(index_57, [0, 4], 0.0);  index_57 = None
        index_58 = torch.ops.aten.index.Tensor(arg29_1, [arg205_1]);  arg29_1 = None
        index_59 = torch.ops.aten.index.Tensor(arg380_1, [arg205_1]);  arg380_1 = None
        constant_pad_nd_56 = torch.ops.aten.constant_pad_nd.default(index_58, [0, 0, 0, 3], 0.0);  index_58 = None
        constant_pad_nd_57 = torch.ops.aten.constant_pad_nd.default(index_59, [0, 3], 0.0);  index_59 = None
        index_60 = torch.ops.aten.index.Tensor(arg30_1, [arg206_1]);  arg30_1 = None
        index_61 = torch.ops.aten.index.Tensor(arg381_1, [arg206_1]);  arg381_1 = None
        constant_pad_nd_58 = torch.ops.aten.constant_pad_nd.default(index_60, [0, 0, 0, 1], 0.0);  index_60 = None
        constant_pad_nd_59 = torch.ops.aten.constant_pad_nd.default(index_61, [0, 1], 0.0);  index_61 = None
        index_62 = torch.ops.aten.index.Tensor(arg31_1, [arg207_1]);  arg31_1 = None
        index_63 = torch.ops.aten.index.Tensor(arg382_1, [arg207_1]);  arg382_1 = None
        constant_pad_nd_60 = torch.ops.aten.constant_pad_nd.default(index_62, [0, 0, 0, 3], 0.0);  index_62 = None
        constant_pad_nd_61 = torch.ops.aten.constant_pad_nd.default(index_63, [0, 3], 0.0);  index_63 = None
        index_64 = torch.ops.aten.index.Tensor(arg32_1, [arg208_1]);  arg32_1 = None
        index_65 = torch.ops.aten.index.Tensor(arg383_1, [arg208_1]);  arg383_1 = None
        constant_pad_nd_62 = torch.ops.aten.constant_pad_nd.default(index_64, [0, 0, 0, 3], 0.0);  index_64 = None
        constant_pad_nd_63 = torch.ops.aten.constant_pad_nd.default(index_65, [0, 3], 0.0);  index_65 = None
        index_66 = torch.ops.aten.index.Tensor(arg33_1, [arg209_1]);  arg33_1 = None
        index_67 = torch.ops.aten.index.Tensor(arg384_1, [arg209_1]);  arg384_1 = None
        constant_pad_nd_64 = torch.ops.aten.constant_pad_nd.default(index_66, [0, 0, 0, 3], 0.0);  index_66 = None
        constant_pad_nd_65 = torch.ops.aten.constant_pad_nd.default(index_67, [0, 3], 0.0);  index_67 = None
        index_68 = torch.ops.aten.index.Tensor(arg34_1, [arg210_1]);  arg34_1 = None
        index_69 = torch.ops.aten.index.Tensor(arg385_1, [arg210_1]);  arg385_1 = None
        constant_pad_nd_66 = torch.ops.aten.constant_pad_nd.default(index_68, [0, 0, 0, 1], 0.0);  index_68 = None
        constant_pad_nd_67 = torch.ops.aten.constant_pad_nd.default(index_69, [0, 1], 0.0);  index_69 = None
        index_70 = torch.ops.aten.index.Tensor(arg35_1, [arg211_1]);  arg35_1 = None
        index_71 = torch.ops.aten.index.Tensor(arg386_1, [arg211_1]);  arg386_1 = None
        constant_pad_nd_68 = torch.ops.aten.constant_pad_nd.default(index_70, [0, 0, 0, 1], 0.0);  index_70 = None
        constant_pad_nd_69 = torch.ops.aten.constant_pad_nd.default(index_71, [0, 1], 0.0);  index_71 = None
        index_72 = torch.ops.aten.index.Tensor(arg36_1, [arg212_1]);  arg36_1 = None
        index_73 = torch.ops.aten.index.Tensor(arg387_1, [arg212_1]);  arg387_1 = None
        constant_pad_nd_70 = torch.ops.aten.constant_pad_nd.default(index_72, [0, 0, 0, 1], 0.0);  index_72 = None
        constant_pad_nd_71 = torch.ops.aten.constant_pad_nd.default(index_73, [0, 1], 0.0);  index_73 = None
        index_74 = torch.ops.aten.index.Tensor(arg37_1, [arg213_1]);  arg37_1 = None
        index_75 = torch.ops.aten.index.Tensor(arg388_1, [arg213_1]);  arg388_1 = None
        index_76 = torch.ops.aten.index.Tensor(arg38_1, [arg214_1]);  arg38_1 = None
        index_77 = torch.ops.aten.index.Tensor(arg389_1, [arg214_1]);  arg389_1 = None
        constant_pad_nd_72 = torch.ops.aten.constant_pad_nd.default(index_76, [0, 0, 0, 4], 0.0);  index_76 = None
        constant_pad_nd_73 = torch.ops.aten.constant_pad_nd.default(index_77, [0, 4], 0.0);  index_77 = None
        index_78 = torch.ops.aten.index.Tensor(arg39_1, [arg215_1]);  arg39_1 = None
        index_79 = torch.ops.aten.index.Tensor(arg390_1, [arg215_1]);  arg390_1 = None
        constant_pad_nd_74 = torch.ops.aten.constant_pad_nd.default(index_78, [0, 0, 0, 4], 0.0);  index_78 = None
        constant_pad_nd_75 = torch.ops.aten.constant_pad_nd.default(index_79, [0, 4], 0.0);  index_79 = None
        index_80 = torch.ops.aten.index.Tensor(arg40_1, [arg216_1]);  arg40_1 = None
        index_81 = torch.ops.aten.index.Tensor(arg391_1, [arg216_1]);  arg391_1 = None
        constant_pad_nd_76 = torch.ops.aten.constant_pad_nd.default(index_80, [0, 0, 0, 3], 0.0);  index_80 = None
        constant_pad_nd_77 = torch.ops.aten.constant_pad_nd.default(index_81, [0, 3], 0.0);  index_81 = None
        index_82 = torch.ops.aten.index.Tensor(arg41_1, [arg217_1]);  arg41_1 = None
        index_83 = torch.ops.aten.index.Tensor(arg392_1, [arg217_1]);  arg392_1 = None
        constant_pad_nd_78 = torch.ops.aten.constant_pad_nd.default(index_82, [0, 0, 0, 4], 0.0);  index_82 = None
        constant_pad_nd_79 = torch.ops.aten.constant_pad_nd.default(index_83, [0, 4], 0.0);  index_83 = None
        index_84 = torch.ops.aten.index.Tensor(arg42_1, [arg218_1]);  arg42_1 = None
        index_85 = torch.ops.aten.index.Tensor(arg393_1, [arg218_1]);  arg393_1 = None
        constant_pad_nd_80 = torch.ops.aten.constant_pad_nd.default(index_84, [0, 0, 0, 1], 0.0);  index_84 = None
        constant_pad_nd_81 = torch.ops.aten.constant_pad_nd.default(index_85, [0, 1], 0.0);  index_85 = None
        index_86 = torch.ops.aten.index.Tensor(arg43_1, [arg219_1]);  arg43_1 = None
        index_87 = torch.ops.aten.index.Tensor(arg394_1, [arg219_1]);  arg394_1 = None
        constant_pad_nd_82 = torch.ops.aten.constant_pad_nd.default(index_86, [0, 0, 0, 1], 0.0);  index_86 = None
        constant_pad_nd_83 = torch.ops.aten.constant_pad_nd.default(index_87, [0, 1], 0.0);  index_87 = None
        index_88 = torch.ops.aten.index.Tensor(arg44_1, [arg220_1]);  arg44_1 = None
        index_89 = torch.ops.aten.index.Tensor(arg395_1, [arg220_1]);  arg395_1 = None
        constant_pad_nd_84 = torch.ops.aten.constant_pad_nd.default(index_88, [0, 0, 0, 4], 0.0);  index_88 = None
        constant_pad_nd_85 = torch.ops.aten.constant_pad_nd.default(index_89, [0, 4], 0.0);  index_89 = None
        index_90 = torch.ops.aten.index.Tensor(arg45_1, [arg221_1]);  arg45_1 = None
        index_91 = torch.ops.aten.index.Tensor(arg396_1, [arg221_1]);  arg396_1 = None
        constant_pad_nd_86 = torch.ops.aten.constant_pad_nd.default(index_90, [0, 0, 0, 5], 0.0);  index_90 = None
        constant_pad_nd_87 = torch.ops.aten.constant_pad_nd.default(index_91, [0, 5], 0.0);  index_91 = None
        index_92 = torch.ops.aten.index.Tensor(arg46_1, [arg222_1]);  arg46_1 = None
        index_93 = torch.ops.aten.index.Tensor(arg397_1, [arg222_1]);  arg397_1 = None
        constant_pad_nd_88 = torch.ops.aten.constant_pad_nd.default(index_92, [0, 0, 0, 1], 0.0);  index_92 = None
        constant_pad_nd_89 = torch.ops.aten.constant_pad_nd.default(index_93, [0, 1], 0.0);  index_93 = None
        index_94 = torch.ops.aten.index.Tensor(arg47_1, [arg223_1]);  arg47_1 = None
        index_95 = torch.ops.aten.index.Tensor(arg398_1, [arg223_1]);  arg398_1 = None
        constant_pad_nd_90 = torch.ops.aten.constant_pad_nd.default(index_94, [0, 0, 0, 1], 0.0);  index_94 = None
        constant_pad_nd_91 = torch.ops.aten.constant_pad_nd.default(index_95, [0, 1], 0.0);  index_95 = None
        index_96 = torch.ops.aten.index.Tensor(arg48_1, [arg224_1]);  arg48_1 = None
        index_97 = torch.ops.aten.index.Tensor(arg399_1, [arg224_1]);  arg399_1 = None
        index_98 = torch.ops.aten.index.Tensor(arg49_1, [arg225_1]);  arg49_1 = None
        index_99 = torch.ops.aten.index.Tensor(arg400_1, [arg225_1]);  arg400_1 = None
        constant_pad_nd_92 = torch.ops.aten.constant_pad_nd.default(index_98, [0, 0, 0, 5], 0.0);  index_98 = None
        constant_pad_nd_93 = torch.ops.aten.constant_pad_nd.default(index_99, [0, 5], 0.0);  index_99 = None
        index_100 = torch.ops.aten.index.Tensor(arg50_1, [arg226_1]);  arg50_1 = None
        index_101 = torch.ops.aten.index.Tensor(arg401_1, [arg226_1]);  arg401_1 = None
        constant_pad_nd_94 = torch.ops.aten.constant_pad_nd.default(index_100, [0, 0, 0, 3], 0.0);  index_100 = None
        constant_pad_nd_95 = torch.ops.aten.constant_pad_nd.default(index_101, [0, 3], 0.0);  index_101 = None
        index_102 = torch.ops.aten.index.Tensor(arg51_1, [arg227_1]);  arg51_1 = None
        index_103 = torch.ops.aten.index.Tensor(arg402_1, [arg227_1]);  arg402_1 = None
        constant_pad_nd_96 = torch.ops.aten.constant_pad_nd.default(index_102, [0, 0, 0, 1], 0.0);  index_102 = None
        constant_pad_nd_97 = torch.ops.aten.constant_pad_nd.default(index_103, [0, 1], 0.0);  index_103 = None
        index_104 = torch.ops.aten.index.Tensor(arg52_1, [arg228_1]);  arg52_1 = None
        index_105 = torch.ops.aten.index.Tensor(arg403_1, [arg228_1]);  arg403_1 = None
        constant_pad_nd_98 = torch.ops.aten.constant_pad_nd.default(index_104, [0, 0, 0, 4], 0.0);  index_104 = None
        constant_pad_nd_99 = torch.ops.aten.constant_pad_nd.default(index_105, [0, 4], 0.0);  index_105 = None
        index_106 = torch.ops.aten.index.Tensor(arg53_1, [arg229_1]);  arg53_1 = None
        index_107 = torch.ops.aten.index.Tensor(arg404_1, [arg229_1]);  arg404_1 = None
        constant_pad_nd_100 = torch.ops.aten.constant_pad_nd.default(index_106, [0, 0, 0, 4], 0.0);  index_106 = None
        constant_pad_nd_101 = torch.ops.aten.constant_pad_nd.default(index_107, [0, 4], 0.0);  index_107 = None
        index_108 = torch.ops.aten.index.Tensor(arg54_1, [arg230_1]);  arg54_1 = None
        index_109 = torch.ops.aten.index.Tensor(arg405_1, [arg230_1]);  arg405_1 = None
        constant_pad_nd_102 = torch.ops.aten.constant_pad_nd.default(index_108, [0, 0, 0, 5], 0.0);  index_108 = None
        constant_pad_nd_103 = torch.ops.aten.constant_pad_nd.default(index_109, [0, 5], 0.0);  index_109 = None
        index_110 = torch.ops.aten.index.Tensor(arg55_1, [arg231_1]);  arg55_1 = None
        index_111 = torch.ops.aten.index.Tensor(arg406_1, [arg231_1]);  arg406_1 = None
        constant_pad_nd_104 = torch.ops.aten.constant_pad_nd.default(index_110, [0, 0, 0, 5], 0.0);  index_110 = None
        constant_pad_nd_105 = torch.ops.aten.constant_pad_nd.default(index_111, [0, 5], 0.0);  index_111 = None
        index_112 = torch.ops.aten.index.Tensor(arg56_1, [arg232_1]);  arg56_1 = None
        index_113 = torch.ops.aten.index.Tensor(arg407_1, [arg232_1]);  arg407_1 = None
        constant_pad_nd_106 = torch.ops.aten.constant_pad_nd.default(index_112, [0, 0, 0, 4], 0.0);  index_112 = None
        constant_pad_nd_107 = torch.ops.aten.constant_pad_nd.default(index_113, [0, 4], 0.0);  index_113 = None
        index_114 = torch.ops.aten.index.Tensor(arg57_1, [arg233_1]);  arg57_1 = None
        index_115 = torch.ops.aten.index.Tensor(arg408_1, [arg233_1]);  arg408_1 = None
        constant_pad_nd_108 = torch.ops.aten.constant_pad_nd.default(index_114, [0, 0, 0, 4], 0.0);  index_114 = None
        constant_pad_nd_109 = torch.ops.aten.constant_pad_nd.default(index_115, [0, 4], 0.0);  index_115 = None
        index_116 = torch.ops.aten.index.Tensor(arg58_1, [arg234_1]);  arg58_1 = None
        index_117 = torch.ops.aten.index.Tensor(arg409_1, [arg234_1]);  arg409_1 = None
        constant_pad_nd_110 = torch.ops.aten.constant_pad_nd.default(index_116, [0, 0, 0, 4], 0.0);  index_116 = None
        constant_pad_nd_111 = torch.ops.aten.constant_pad_nd.default(index_117, [0, 4], 0.0);  index_117 = None
        index_118 = torch.ops.aten.index.Tensor(arg59_1, [arg235_1]);  arg59_1 = None
        index_119 = torch.ops.aten.index.Tensor(arg410_1, [arg235_1]);  arg410_1 = None
        constant_pad_nd_112 = torch.ops.aten.constant_pad_nd.default(index_118, [0, 0, 0, 4], 0.0);  index_118 = None
        constant_pad_nd_113 = torch.ops.aten.constant_pad_nd.default(index_119, [0, 4], 0.0);  index_119 = None
        index_120 = torch.ops.aten.index.Tensor(arg60_1, [arg236_1]);  arg60_1 = None
        index_121 = torch.ops.aten.index.Tensor(arg411_1, [arg236_1]);  arg411_1 = None
        constant_pad_nd_114 = torch.ops.aten.constant_pad_nd.default(index_120, [0, 0, 0, 4], 0.0);  index_120 = None
        constant_pad_nd_115 = torch.ops.aten.constant_pad_nd.default(index_121, [0, 4], 0.0);  index_121 = None
        index_122 = torch.ops.aten.index.Tensor(arg61_1, [arg237_1]);  arg61_1 = None
        index_123 = torch.ops.aten.index.Tensor(arg412_1, [arg237_1]);  arg412_1 = None
        constant_pad_nd_116 = torch.ops.aten.constant_pad_nd.default(index_122, [0, 0, 0, 1], 0.0);  index_122 = None
        constant_pad_nd_117 = torch.ops.aten.constant_pad_nd.default(index_123, [0, 1], 0.0);  index_123 = None
        index_124 = torch.ops.aten.index.Tensor(arg62_1, [arg238_1]);  arg62_1 = None
        index_125 = torch.ops.aten.index.Tensor(arg413_1, [arg238_1]);  arg413_1 = None
        constant_pad_nd_118 = torch.ops.aten.constant_pad_nd.default(index_124, [0, 0, 0, 4], 0.0);  index_124 = None
        constant_pad_nd_119 = torch.ops.aten.constant_pad_nd.default(index_125, [0, 4], 0.0);  index_125 = None
        index_126 = torch.ops.aten.index.Tensor(arg63_1, [arg239_1]);  arg63_1 = None
        index_127 = torch.ops.aten.index.Tensor(arg414_1, [arg239_1]);  arg414_1 = None
        constant_pad_nd_120 = torch.ops.aten.constant_pad_nd.default(index_126, [0, 0, 0, 1], 0.0);  index_126 = None
        constant_pad_nd_121 = torch.ops.aten.constant_pad_nd.default(index_127, [0, 1], 0.0);  index_127 = None
        index_128 = torch.ops.aten.index.Tensor(arg64_1, [arg240_1]);  arg64_1 = None
        index_129 = torch.ops.aten.index.Tensor(arg415_1, [arg240_1]);  arg415_1 = None
        constant_pad_nd_122 = torch.ops.aten.constant_pad_nd.default(index_128, [0, 0, 0, 4], 0.0);  index_128 = None
        constant_pad_nd_123 = torch.ops.aten.constant_pad_nd.default(index_129, [0, 4], 0.0);  index_129 = None
        index_130 = torch.ops.aten.index.Tensor(arg65_1, [arg241_1]);  arg65_1 = None
        index_131 = torch.ops.aten.index.Tensor(arg416_1, [arg241_1]);  arg416_1 = None
        index_132 = torch.ops.aten.index.Tensor(arg66_1, [arg242_1]);  arg66_1 = None
        index_133 = torch.ops.aten.index.Tensor(arg417_1, [arg242_1]);  arg417_1 = None
        constant_pad_nd_124 = torch.ops.aten.constant_pad_nd.default(index_132, [0, 0, 0, 4], 0.0);  index_132 = None
        constant_pad_nd_125 = torch.ops.aten.constant_pad_nd.default(index_133, [0, 4], 0.0);  index_133 = None
        index_134 = torch.ops.aten.index.Tensor(arg67_1, [arg243_1]);  arg67_1 = None
        index_135 = torch.ops.aten.index.Tensor(arg418_1, [arg243_1]);  arg418_1 = None
        constant_pad_nd_126 = torch.ops.aten.constant_pad_nd.default(index_134, [0, 0, 0, 1], 0.0);  index_134 = None
        constant_pad_nd_127 = torch.ops.aten.constant_pad_nd.default(index_135, [0, 1], 0.0);  index_135 = None
        index_136 = torch.ops.aten.index.Tensor(arg68_1, [arg244_1]);  arg68_1 = None
        index_137 = torch.ops.aten.index.Tensor(arg419_1, [arg244_1]);  arg419_1 = None
        index_138 = torch.ops.aten.index.Tensor(arg69_1, [arg245_1]);  arg69_1 = None
        index_139 = torch.ops.aten.index.Tensor(arg420_1, [arg245_1]);  arg420_1 = None
        constant_pad_nd_128 = torch.ops.aten.constant_pad_nd.default(index_138, [0, 0, 0, 1], 0.0);  index_138 = None
        constant_pad_nd_129 = torch.ops.aten.constant_pad_nd.default(index_139, [0, 1], 0.0);  index_139 = None
        index_140 = torch.ops.aten.index.Tensor(arg70_1, [arg246_1]);  arg70_1 = None
        index_141 = torch.ops.aten.index.Tensor(arg421_1, [arg246_1]);  arg421_1 = None
        constant_pad_nd_130 = torch.ops.aten.constant_pad_nd.default(index_140, [0, 0, 0, 5], 0.0);  index_140 = None
        constant_pad_nd_131 = torch.ops.aten.constant_pad_nd.default(index_141, [0, 5], 0.0);  index_141 = None
        index_142 = torch.ops.aten.index.Tensor(arg71_1, [arg247_1]);  arg71_1 = None
        index_143 = torch.ops.aten.index.Tensor(arg422_1, [arg247_1]);  arg422_1 = None
        index_144 = torch.ops.aten.index.Tensor(arg72_1, [arg248_1]);  arg72_1 = None
        index_145 = torch.ops.aten.index.Tensor(arg423_1, [arg248_1]);  arg423_1 = None
        constant_pad_nd_132 = torch.ops.aten.constant_pad_nd.default(index_144, [0, 0, 0, 4], 0.0);  index_144 = None
        constant_pad_nd_133 = torch.ops.aten.constant_pad_nd.default(index_145, [0, 4], 0.0);  index_145 = None
        index_146 = torch.ops.aten.index.Tensor(arg73_1, [arg249_1]);  arg73_1 = None
        index_147 = torch.ops.aten.index.Tensor(arg424_1, [arg249_1]);  arg424_1 = None
        constant_pad_nd_134 = torch.ops.aten.constant_pad_nd.default(index_146, [0, 0, 0, 4], 0.0);  index_146 = None
        constant_pad_nd_135 = torch.ops.aten.constant_pad_nd.default(index_147, [0, 4], 0.0);  index_147 = None
        index_148 = torch.ops.aten.index.Tensor(arg74_1, [arg250_1]);  arg74_1 = None
        index_149 = torch.ops.aten.index.Tensor(arg425_1, [arg250_1]);  arg425_1 = None
        constant_pad_nd_136 = torch.ops.aten.constant_pad_nd.default(index_148, [0, 0, 0, 4], 0.0);  index_148 = None
        constant_pad_nd_137 = torch.ops.aten.constant_pad_nd.default(index_149, [0, 4], 0.0);  index_149 = None
        index_150 = torch.ops.aten.index.Tensor(arg75_1, [arg251_1]);  arg75_1 = None
        index_151 = torch.ops.aten.index.Tensor(arg426_1, [arg251_1]);  arg426_1 = None
        constant_pad_nd_138 = torch.ops.aten.constant_pad_nd.default(index_150, [0, 0, 0, 5], 0.0);  index_150 = None
        constant_pad_nd_139 = torch.ops.aten.constant_pad_nd.default(index_151, [0, 5], 0.0);  index_151 = None
        index_152 = torch.ops.aten.index.Tensor(arg76_1, [arg252_1]);  arg76_1 = None
        index_153 = torch.ops.aten.index.Tensor(arg427_1, [arg252_1]);  arg427_1 = None
        constant_pad_nd_140 = torch.ops.aten.constant_pad_nd.default(index_152, [0, 0, 0, 5], 0.0);  index_152 = None
        constant_pad_nd_141 = torch.ops.aten.constant_pad_nd.default(index_153, [0, 5], 0.0);  index_153 = None
        index_154 = torch.ops.aten.index.Tensor(arg77_1, [arg253_1]);  arg77_1 = None
        index_155 = torch.ops.aten.index.Tensor(arg428_1, [arg253_1]);  arg428_1 = None
        constant_pad_nd_142 = torch.ops.aten.constant_pad_nd.default(index_154, [0, 0, 0, 5], 0.0);  index_154 = None
        constant_pad_nd_143 = torch.ops.aten.constant_pad_nd.default(index_155, [0, 5], 0.0);  index_155 = None
        index_156 = torch.ops.aten.index.Tensor(arg78_1, [arg254_1]);  arg78_1 = None
        index_157 = torch.ops.aten.index.Tensor(arg429_1, [arg254_1]);  arg429_1 = None
        constant_pad_nd_144 = torch.ops.aten.constant_pad_nd.default(index_156, [0, 0, 0, 5], 0.0);  index_156 = None
        constant_pad_nd_145 = torch.ops.aten.constant_pad_nd.default(index_157, [0, 5], 0.0);  index_157 = None
        index_158 = torch.ops.aten.index.Tensor(arg79_1, [arg255_1]);  arg79_1 = None
        index_159 = torch.ops.aten.index.Tensor(arg430_1, [arg255_1]);  arg430_1 = None
        constant_pad_nd_146 = torch.ops.aten.constant_pad_nd.default(index_158, [0, 0, 0, 5], 0.0);  index_158 = None
        constant_pad_nd_147 = torch.ops.aten.constant_pad_nd.default(index_159, [0, 5], 0.0);  index_159 = None
        index_160 = torch.ops.aten.index.Tensor(arg80_1, [arg256_1]);  arg80_1 = None
        index_161 = torch.ops.aten.index.Tensor(arg431_1, [arg256_1]);  arg431_1 = None
        constant_pad_nd_148 = torch.ops.aten.constant_pad_nd.default(index_160, [0, 0, 0, 1], 0.0);  index_160 = None
        constant_pad_nd_149 = torch.ops.aten.constant_pad_nd.default(index_161, [0, 1], 0.0);  index_161 = None
        index_162 = torch.ops.aten.index.Tensor(arg81_1, [arg257_1]);  arg81_1 = None
        index_163 = torch.ops.aten.index.Tensor(arg432_1, [arg257_1]);  arg432_1 = None
        constant_pad_nd_150 = torch.ops.aten.constant_pad_nd.default(index_162, [0, 0, 0, 1], 0.0);  index_162 = None
        constant_pad_nd_151 = torch.ops.aten.constant_pad_nd.default(index_163, [0, 1], 0.0);  index_163 = None
        index_164 = torch.ops.aten.index.Tensor(arg82_1, [arg258_1]);  arg82_1 = None
        index_165 = torch.ops.aten.index.Tensor(arg433_1, [arg258_1]);  arg433_1 = None
        constant_pad_nd_152 = torch.ops.aten.constant_pad_nd.default(index_164, [0, 0, 0, 5], 0.0);  index_164 = None
        constant_pad_nd_153 = torch.ops.aten.constant_pad_nd.default(index_165, [0, 5], 0.0);  index_165 = None
        index_166 = torch.ops.aten.index.Tensor(arg83_1, [arg259_1]);  arg83_1 = None
        index_167 = torch.ops.aten.index.Tensor(arg434_1, [arg259_1]);  arg434_1 = None
        constant_pad_nd_154 = torch.ops.aten.constant_pad_nd.default(index_166, [0, 0, 0, 1], 0.0);  index_166 = None
        constant_pad_nd_155 = torch.ops.aten.constant_pad_nd.default(index_167, [0, 1], 0.0);  index_167 = None
        index_168 = torch.ops.aten.index.Tensor(arg84_1, [arg260_1]);  arg84_1 = None
        index_169 = torch.ops.aten.index.Tensor(arg435_1, [arg260_1]);  arg435_1 = None
        constant_pad_nd_156 = torch.ops.aten.constant_pad_nd.default(index_168, [0, 0, 0, 5], 0.0);  index_168 = None
        constant_pad_nd_157 = torch.ops.aten.constant_pad_nd.default(index_169, [0, 5], 0.0);  index_169 = None
        index_170 = torch.ops.aten.index.Tensor(arg85_1, [arg261_1]);  arg85_1 = None
        index_171 = torch.ops.aten.index.Tensor(arg436_1, [arg261_1]);  arg436_1 = None
        constant_pad_nd_158 = torch.ops.aten.constant_pad_nd.default(index_170, [0, 0, 0, 1], 0.0);  index_170 = None
        constant_pad_nd_159 = torch.ops.aten.constant_pad_nd.default(index_171, [0, 1], 0.0);  index_171 = None
        index_172 = torch.ops.aten.index.Tensor(arg86_1, [arg262_1]);  arg86_1 = None
        index_173 = torch.ops.aten.index.Tensor(arg437_1, [arg262_1]);  arg437_1 = None
        constant_pad_nd_160 = torch.ops.aten.constant_pad_nd.default(index_172, [0, 0, 0, 1], 0.0);  index_172 = None
        constant_pad_nd_161 = torch.ops.aten.constant_pad_nd.default(index_173, [0, 1], 0.0);  index_173 = None
        index_174 = torch.ops.aten.index.Tensor(arg87_1, [arg263_1]);  arg87_1 = None
        index_175 = torch.ops.aten.index.Tensor(arg438_1, [arg263_1]);  arg438_1 = None
        constant_pad_nd_162 = torch.ops.aten.constant_pad_nd.default(index_174, [0, 0, 0, 1], 0.0);  index_174 = None
        constant_pad_nd_163 = torch.ops.aten.constant_pad_nd.default(index_175, [0, 1], 0.0);  index_175 = None
        index_176 = torch.ops.aten.index.Tensor(arg88_1, [arg264_1]);  arg88_1 = None
        index_177 = torch.ops.aten.index.Tensor(arg439_1, [arg264_1]);  arg439_1 = None
        constant_pad_nd_164 = torch.ops.aten.constant_pad_nd.default(index_176, [0, 0, 0, 4], 0.0);  index_176 = None
        constant_pad_nd_165 = torch.ops.aten.constant_pad_nd.default(index_177, [0, 4], 0.0);  index_177 = None
        index_178 = torch.ops.aten.index.Tensor(arg89_1, [arg265_1]);  arg89_1 = None
        index_179 = torch.ops.aten.index.Tensor(arg440_1, [arg265_1]);  arg440_1 = None
        constant_pad_nd_166 = torch.ops.aten.constant_pad_nd.default(index_178, [0, 0, 0, 5], 0.0);  index_178 = None
        constant_pad_nd_167 = torch.ops.aten.constant_pad_nd.default(index_179, [0, 5], 0.0);  index_179 = None
        index_180 = torch.ops.aten.index.Tensor(arg90_1, [arg266_1]);  arg90_1 = None
        index_181 = torch.ops.aten.index.Tensor(arg441_1, [arg266_1]);  arg441_1 = None
        constant_pad_nd_168 = torch.ops.aten.constant_pad_nd.default(index_180, [0, 0, 0, 1], 0.0);  index_180 = None
        constant_pad_nd_169 = torch.ops.aten.constant_pad_nd.default(index_181, [0, 1], 0.0);  index_181 = None
        index_182 = torch.ops.aten.index.Tensor(arg91_1, [arg267_1]);  arg91_1 = None
        index_183 = torch.ops.aten.index.Tensor(arg442_1, [arg267_1]);  arg442_1 = None
        index_184 = torch.ops.aten.index.Tensor(arg92_1, [arg268_1]);  arg92_1 = None
        index_185 = torch.ops.aten.index.Tensor(arg443_1, [arg268_1]);  arg443_1 = None
        constant_pad_nd_170 = torch.ops.aten.constant_pad_nd.default(index_184, [0, 0, 0, 5], 0.0);  index_184 = None
        constant_pad_nd_171 = torch.ops.aten.constant_pad_nd.default(index_185, [0, 5], 0.0);  index_185 = None
        index_186 = torch.ops.aten.index.Tensor(arg93_1, [arg269_1]);  arg93_1 = None
        index_187 = torch.ops.aten.index.Tensor(arg444_1, [arg269_1]);  arg444_1 = None
        constant_pad_nd_172 = torch.ops.aten.constant_pad_nd.default(index_186, [0, 0, 0, 5], 0.0);  index_186 = None
        constant_pad_nd_173 = torch.ops.aten.constant_pad_nd.default(index_187, [0, 5], 0.0);  index_187 = None
        index_188 = torch.ops.aten.index.Tensor(arg94_1, [arg270_1]);  arg94_1 = None
        index_189 = torch.ops.aten.index.Tensor(arg445_1, [arg270_1]);  arg445_1 = None
        constant_pad_nd_174 = torch.ops.aten.constant_pad_nd.default(index_188, [0, 0, 0, 3], 0.0);  index_188 = None
        constant_pad_nd_175 = torch.ops.aten.constant_pad_nd.default(index_189, [0, 3], 0.0);  index_189 = None
        index_190 = torch.ops.aten.index.Tensor(arg95_1, [arg271_1]);  arg95_1 = None
        index_191 = torch.ops.aten.index.Tensor(arg446_1, [arg271_1]);  arg446_1 = None
        constant_pad_nd_176 = torch.ops.aten.constant_pad_nd.default(index_190, [0, 0, 0, 5], 0.0);  index_190 = None
        constant_pad_nd_177 = torch.ops.aten.constant_pad_nd.default(index_191, [0, 5], 0.0);  index_191 = None
        index_192 = torch.ops.aten.index.Tensor(arg96_1, [arg272_1]);  arg96_1 = None
        index_193 = torch.ops.aten.index.Tensor(arg447_1, [arg272_1]);  arg447_1 = None
        constant_pad_nd_178 = torch.ops.aten.constant_pad_nd.default(index_192, [0, 0, 0, 1], 0.0);  index_192 = None
        constant_pad_nd_179 = torch.ops.aten.constant_pad_nd.default(index_193, [0, 1], 0.0);  index_193 = None
        index_194 = torch.ops.aten.index.Tensor(arg97_1, [arg273_1]);  arg97_1 = None
        index_195 = torch.ops.aten.index.Tensor(arg448_1, [arg273_1]);  arg448_1 = None
        constant_pad_nd_180 = torch.ops.aten.constant_pad_nd.default(index_194, [0, 0, 0, 1], 0.0);  index_194 = None
        constant_pad_nd_181 = torch.ops.aten.constant_pad_nd.default(index_195, [0, 1], 0.0);  index_195 = None
        index_196 = torch.ops.aten.index.Tensor(arg98_1, [arg274_1]);  arg98_1 = None
        index_197 = torch.ops.aten.index.Tensor(arg449_1, [arg274_1]);  arg449_1 = None
        constant_pad_nd_182 = torch.ops.aten.constant_pad_nd.default(index_196, [0, 0, 0, 5], 0.0);  index_196 = None
        constant_pad_nd_183 = torch.ops.aten.constant_pad_nd.default(index_197, [0, 5], 0.0);  index_197 = None
        index_198 = torch.ops.aten.index.Tensor(arg99_1, [arg275_1]);  arg99_1 = None
        index_199 = torch.ops.aten.index.Tensor(arg450_1, [arg275_1]);  arg450_1 = None
        constant_pad_nd_184 = torch.ops.aten.constant_pad_nd.default(index_198, [0, 0, 0, 5], 0.0);  index_198 = None
        constant_pad_nd_185 = torch.ops.aten.constant_pad_nd.default(index_199, [0, 5], 0.0);  index_199 = None
        index_200 = torch.ops.aten.index.Tensor(arg100_1, [arg276_1]);  arg100_1 = None
        index_201 = torch.ops.aten.index.Tensor(arg451_1, [arg276_1]);  arg451_1 = None
        constant_pad_nd_186 = torch.ops.aten.constant_pad_nd.default(index_200, [0, 0, 0, 1], 0.0);  index_200 = None
        constant_pad_nd_187 = torch.ops.aten.constant_pad_nd.default(index_201, [0, 1], 0.0);  index_201 = None
        index_202 = torch.ops.aten.index.Tensor(arg101_1, [arg277_1]);  arg101_1 = None
        index_203 = torch.ops.aten.index.Tensor(arg452_1, [arg277_1]);  arg452_1 = None
        constant_pad_nd_188 = torch.ops.aten.constant_pad_nd.default(index_202, [0, 0, 0, 1], 0.0);  index_202 = None
        constant_pad_nd_189 = torch.ops.aten.constant_pad_nd.default(index_203, [0, 1], 0.0);  index_203 = None
        index_204 = torch.ops.aten.index.Tensor(arg102_1, [arg278_1]);  arg102_1 = None
        index_205 = torch.ops.aten.index.Tensor(arg453_1, [arg278_1]);  arg453_1 = None
        constant_pad_nd_190 = torch.ops.aten.constant_pad_nd.default(index_204, [0, 0, 0, 4], 0.0);  index_204 = None
        constant_pad_nd_191 = torch.ops.aten.constant_pad_nd.default(index_205, [0, 4], 0.0);  index_205 = None
        index_206 = torch.ops.aten.index.Tensor(arg103_1, [arg279_1]);  arg103_1 = None
        index_207 = torch.ops.aten.index.Tensor(arg454_1, [arg279_1]);  arg454_1 = None
        constant_pad_nd_192 = torch.ops.aten.constant_pad_nd.default(index_206, [0, 0, 0, 4], 0.0);  index_206 = None
        constant_pad_nd_193 = torch.ops.aten.constant_pad_nd.default(index_207, [0, 4], 0.0);  index_207 = None
        index_208 = torch.ops.aten.index.Tensor(arg104_1, [arg280_1]);  arg104_1 = None
        index_209 = torch.ops.aten.index.Tensor(arg455_1, [arg280_1]);  arg455_1 = None
        index_210 = torch.ops.aten.index.Tensor(arg105_1, [arg281_1]);  arg105_1 = None
        index_211 = torch.ops.aten.index.Tensor(arg456_1, [arg281_1]);  arg456_1 = None
        constant_pad_nd_194 = torch.ops.aten.constant_pad_nd.default(index_210, [0, 0, 0, 1], 0.0);  index_210 = None
        constant_pad_nd_195 = torch.ops.aten.constant_pad_nd.default(index_211, [0, 1], 0.0);  index_211 = None
        index_212 = torch.ops.aten.index.Tensor(arg106_1, [arg282_1]);  arg106_1 = None
        index_213 = torch.ops.aten.index.Tensor(arg457_1, [arg282_1]);  arg457_1 = None
        constant_pad_nd_196 = torch.ops.aten.constant_pad_nd.default(index_212, [0, 0, 0, 4], 0.0);  index_212 = None
        constant_pad_nd_197 = torch.ops.aten.constant_pad_nd.default(index_213, [0, 4], 0.0);  index_213 = None
        index_214 = torch.ops.aten.index.Tensor(arg107_1, [arg283_1]);  arg107_1 = None
        index_215 = torch.ops.aten.index.Tensor(arg458_1, [arg283_1]);  arg458_1 = None
        constant_pad_nd_198 = torch.ops.aten.constant_pad_nd.default(index_214, [0, 0, 0, 4], 0.0);  index_214 = None
        constant_pad_nd_199 = torch.ops.aten.constant_pad_nd.default(index_215, [0, 4], 0.0);  index_215 = None
        index_216 = torch.ops.aten.index.Tensor(arg108_1, [arg284_1]);  arg108_1 = None
        index_217 = torch.ops.aten.index.Tensor(arg459_1, [arg284_1]);  arg459_1 = None
        constant_pad_nd_200 = torch.ops.aten.constant_pad_nd.default(index_216, [0, 0, 0, 1], 0.0);  index_216 = None
        constant_pad_nd_201 = torch.ops.aten.constant_pad_nd.default(index_217, [0, 1], 0.0);  index_217 = None
        index_218 = torch.ops.aten.index.Tensor(arg109_1, [arg285_1]);  arg109_1 = None
        index_219 = torch.ops.aten.index.Tensor(arg460_1, [arg285_1]);  arg460_1 = None
        constant_pad_nd_202 = torch.ops.aten.constant_pad_nd.default(index_218, [0, 0, 0, 4], 0.0);  index_218 = None
        constant_pad_nd_203 = torch.ops.aten.constant_pad_nd.default(index_219, [0, 4], 0.0);  index_219 = None
        index_220 = torch.ops.aten.index.Tensor(arg110_1, [arg286_1]);  arg110_1 = None
        index_221 = torch.ops.aten.index.Tensor(arg461_1, [arg286_1]);  arg461_1 = None
        constant_pad_nd_204 = torch.ops.aten.constant_pad_nd.default(index_220, [0, 0, 0, 1], 0.0);  index_220 = None
        constant_pad_nd_205 = torch.ops.aten.constant_pad_nd.default(index_221, [0, 1], 0.0);  index_221 = None
        index_222 = torch.ops.aten.index.Tensor(arg111_1, [arg287_1]);  arg111_1 = None
        index_223 = torch.ops.aten.index.Tensor(arg462_1, [arg287_1]);  arg462_1 = None
        constant_pad_nd_206 = torch.ops.aten.constant_pad_nd.default(index_222, [0, 0, 0, 4], 0.0);  index_222 = None
        constant_pad_nd_207 = torch.ops.aten.constant_pad_nd.default(index_223, [0, 4], 0.0);  index_223 = None
        index_224 = torch.ops.aten.index.Tensor(arg112_1, [arg288_1]);  arg112_1 = None
        index_225 = torch.ops.aten.index.Tensor(arg463_1, [arg288_1]);  arg463_1 = None
        constant_pad_nd_208 = torch.ops.aten.constant_pad_nd.default(index_224, [0, 0, 0, 4], 0.0);  index_224 = None
        constant_pad_nd_209 = torch.ops.aten.constant_pad_nd.default(index_225, [0, 4], 0.0);  index_225 = None
        index_226 = torch.ops.aten.index.Tensor(arg113_1, [arg289_1]);  arg113_1 = None
        index_227 = torch.ops.aten.index.Tensor(arg464_1, [arg289_1]);  arg464_1 = None
        index_228 = torch.ops.aten.index.Tensor(arg114_1, [arg290_1]);  arg114_1 = None
        index_229 = torch.ops.aten.index.Tensor(arg465_1, [arg290_1]);  arg465_1 = None
        index_230 = torch.ops.aten.index.Tensor(arg115_1, [arg291_1]);  arg115_1 = None
        index_231 = torch.ops.aten.index.Tensor(arg466_1, [arg291_1]);  arg466_1 = None
        constant_pad_nd_210 = torch.ops.aten.constant_pad_nd.default(index_230, [0, 0, 0, 5], 0.0);  index_230 = None
        constant_pad_nd_211 = torch.ops.aten.constant_pad_nd.default(index_231, [0, 5], 0.0);  index_231 = None
        index_232 = torch.ops.aten.index.Tensor(arg116_1, [arg292_1]);  arg116_1 = None
        index_233 = torch.ops.aten.index.Tensor(arg467_1, [arg292_1]);  arg467_1 = None
        constant_pad_nd_212 = torch.ops.aten.constant_pad_nd.default(index_232, [0, 0, 0, 5], 0.0);  index_232 = None
        constant_pad_nd_213 = torch.ops.aten.constant_pad_nd.default(index_233, [0, 5], 0.0);  index_233 = None
        index_234 = torch.ops.aten.index.Tensor(arg117_1, [arg293_1]);  arg117_1 = None
        index_235 = torch.ops.aten.index.Tensor(arg468_1, [arg293_1]);  arg468_1 = None
        constant_pad_nd_214 = torch.ops.aten.constant_pad_nd.default(index_234, [0, 0, 0, 3], 0.0);  index_234 = None
        constant_pad_nd_215 = torch.ops.aten.constant_pad_nd.default(index_235, [0, 3], 0.0);  index_235 = None
        index_236 = torch.ops.aten.index.Tensor(arg118_1, [arg294_1]);  arg118_1 = None
        index_237 = torch.ops.aten.index.Tensor(arg469_1, [arg294_1]);  arg469_1 = None
        constant_pad_nd_216 = torch.ops.aten.constant_pad_nd.default(index_236, [0, 0, 0, 1], 0.0);  index_236 = None
        constant_pad_nd_217 = torch.ops.aten.constant_pad_nd.default(index_237, [0, 1], 0.0);  index_237 = None
        index_238 = torch.ops.aten.index.Tensor(arg119_1, [arg295_1]);  arg119_1 = None
        index_239 = torch.ops.aten.index.Tensor(arg470_1, [arg295_1]);  arg470_1 = None
        constant_pad_nd_218 = torch.ops.aten.constant_pad_nd.default(index_238, [0, 0, 0, 4], 0.0);  index_238 = None
        constant_pad_nd_219 = torch.ops.aten.constant_pad_nd.default(index_239, [0, 4], 0.0);  index_239 = None
        index_240 = torch.ops.aten.index.Tensor(arg120_1, [arg296_1]);  arg120_1 = None
        index_241 = torch.ops.aten.index.Tensor(arg471_1, [arg296_1]);  arg471_1 = None
        constant_pad_nd_220 = torch.ops.aten.constant_pad_nd.default(index_240, [0, 0, 0, 1], 0.0);  index_240 = None
        constant_pad_nd_221 = torch.ops.aten.constant_pad_nd.default(index_241, [0, 1], 0.0);  index_241 = None
        index_242 = torch.ops.aten.index.Tensor(arg121_1, [arg297_1]);  arg121_1 = None
        index_243 = torch.ops.aten.index.Tensor(arg472_1, [arg297_1]);  arg472_1 = None
        constant_pad_nd_222 = torch.ops.aten.constant_pad_nd.default(index_242, [0, 0, 0, 4], 0.0);  index_242 = None
        constant_pad_nd_223 = torch.ops.aten.constant_pad_nd.default(index_243, [0, 4], 0.0);  index_243 = None
        index_244 = torch.ops.aten.index.Tensor(arg122_1, [arg298_1]);  arg122_1 = None
        index_245 = torch.ops.aten.index.Tensor(arg473_1, [arg298_1]);  arg473_1 = None
        constant_pad_nd_224 = torch.ops.aten.constant_pad_nd.default(index_244, [0, 0, 0, 4], 0.0);  index_244 = None
        constant_pad_nd_225 = torch.ops.aten.constant_pad_nd.default(index_245, [0, 4], 0.0);  index_245 = None
        index_246 = torch.ops.aten.index.Tensor(arg123_1, [arg299_1]);  arg123_1 = None
        index_247 = torch.ops.aten.index.Tensor(arg474_1, [arg299_1]);  arg474_1 = None
        constant_pad_nd_226 = torch.ops.aten.constant_pad_nd.default(index_246, [0, 0, 0, 4], 0.0);  index_246 = None
        constant_pad_nd_227 = torch.ops.aten.constant_pad_nd.default(index_247, [0, 4], 0.0);  index_247 = None
        index_248 = torch.ops.aten.index.Tensor(arg124_1, [arg300_1]);  arg124_1 = None
        index_249 = torch.ops.aten.index.Tensor(arg475_1, [arg300_1]);  arg475_1 = None
        constant_pad_nd_228 = torch.ops.aten.constant_pad_nd.default(index_248, [0, 0, 0, 1], 0.0);  index_248 = None
        constant_pad_nd_229 = torch.ops.aten.constant_pad_nd.default(index_249, [0, 1], 0.0);  index_249 = None
        index_250 = torch.ops.aten.index.Tensor(arg125_1, [arg301_1]);  arg125_1 = None
        index_251 = torch.ops.aten.index.Tensor(arg476_1, [arg301_1]);  arg476_1 = None
        constant_pad_nd_230 = torch.ops.aten.constant_pad_nd.default(index_250, [0, 0, 0, 1], 0.0);  index_250 = None
        constant_pad_nd_231 = torch.ops.aten.constant_pad_nd.default(index_251, [0, 1], 0.0);  index_251 = None
        index_252 = torch.ops.aten.index.Tensor(arg126_1, [arg302_1]);  arg126_1 = None
        index_253 = torch.ops.aten.index.Tensor(arg477_1, [arg302_1]);  arg477_1 = None
        constant_pad_nd_232 = torch.ops.aten.constant_pad_nd.default(index_252, [0, 0, 0, 5], 0.0);  index_252 = None
        constant_pad_nd_233 = torch.ops.aten.constant_pad_nd.default(index_253, [0, 5], 0.0);  index_253 = None
        index_254 = torch.ops.aten.index.Tensor(arg127_1, [arg303_1]);  arg127_1 = None
        index_255 = torch.ops.aten.index.Tensor(arg478_1, [arg303_1]);  arg478_1 = None
        constant_pad_nd_234 = torch.ops.aten.constant_pad_nd.default(index_254, [0, 0, 0, 4], 0.0);  index_254 = None
        constant_pad_nd_235 = torch.ops.aten.constant_pad_nd.default(index_255, [0, 4], 0.0);  index_255 = None
        index_256 = torch.ops.aten.index.Tensor(arg128_1, [arg304_1]);  arg128_1 = None
        index_257 = torch.ops.aten.index.Tensor(arg479_1, [arg304_1]);  arg479_1 = None
        constant_pad_nd_236 = torch.ops.aten.constant_pad_nd.default(index_256, [0, 0, 0, 3], 0.0);  index_256 = None
        constant_pad_nd_237 = torch.ops.aten.constant_pad_nd.default(index_257, [0, 3], 0.0);  index_257 = None
        index_258 = torch.ops.aten.index.Tensor(arg129_1, [arg305_1]);  arg129_1 = None
        index_259 = torch.ops.aten.index.Tensor(arg480_1, [arg305_1]);  arg480_1 = None
        constant_pad_nd_238 = torch.ops.aten.constant_pad_nd.default(index_258, [0, 0, 0, 3], 0.0);  index_258 = None
        constant_pad_nd_239 = torch.ops.aten.constant_pad_nd.default(index_259, [0, 3], 0.0);  index_259 = None
        index_260 = torch.ops.aten.index.Tensor(arg130_1, [arg306_1]);  arg130_1 = None
        index_261 = torch.ops.aten.index.Tensor(arg481_1, [arg306_1]);  arg481_1 = None
        constant_pad_nd_240 = torch.ops.aten.constant_pad_nd.default(index_260, [0, 0, 0, 5], 0.0);  index_260 = None
        constant_pad_nd_241 = torch.ops.aten.constant_pad_nd.default(index_261, [0, 5], 0.0);  index_261 = None
        index_262 = torch.ops.aten.index.Tensor(arg131_1, [arg307_1]);  arg131_1 = None
        index_263 = torch.ops.aten.index.Tensor(arg482_1, [arg307_1]);  arg482_1 = None
        constant_pad_nd_242 = torch.ops.aten.constant_pad_nd.default(index_262, [0, 0, 0, 1], 0.0);  index_262 = None
        constant_pad_nd_243 = torch.ops.aten.constant_pad_nd.default(index_263, [0, 1], 0.0);  index_263 = None
        index_264 = torch.ops.aten.index.Tensor(arg132_1, [arg308_1]);  arg132_1 = None
        index_265 = torch.ops.aten.index.Tensor(arg483_1, [arg308_1]);  arg483_1 = None
        constant_pad_nd_244 = torch.ops.aten.constant_pad_nd.default(index_264, [0, 0, 0, 4], 0.0);  index_264 = None
        constant_pad_nd_245 = torch.ops.aten.constant_pad_nd.default(index_265, [0, 4], 0.0);  index_265 = None
        index_266 = torch.ops.aten.index.Tensor(arg133_1, [arg309_1]);  arg133_1 = None
        index_267 = torch.ops.aten.index.Tensor(arg484_1, [arg309_1]);  arg484_1 = None
        constant_pad_nd_246 = torch.ops.aten.constant_pad_nd.default(index_266, [0, 0, 0, 4], 0.0);  index_266 = None
        constant_pad_nd_247 = torch.ops.aten.constant_pad_nd.default(index_267, [0, 4], 0.0);  index_267 = None
        index_268 = torch.ops.aten.index.Tensor(arg134_1, [arg310_1]);  arg134_1 = None
        index_269 = torch.ops.aten.index.Tensor(arg485_1, [arg310_1]);  arg485_1 = None
        constant_pad_nd_248 = torch.ops.aten.constant_pad_nd.default(index_268, [0, 0, 0, 4], 0.0);  index_268 = None
        constant_pad_nd_249 = torch.ops.aten.constant_pad_nd.default(index_269, [0, 4], 0.0);  index_269 = None
        index_270 = torch.ops.aten.index.Tensor(arg135_1, [arg311_1]);  arg135_1 = None
        index_271 = torch.ops.aten.index.Tensor(arg486_1, [arg311_1]);  arg486_1 = None
        constant_pad_nd_250 = torch.ops.aten.constant_pad_nd.default(index_270, [0, 0, 0, 5], 0.0);  index_270 = None
        constant_pad_nd_251 = torch.ops.aten.constant_pad_nd.default(index_271, [0, 5], 0.0);  index_271 = None
        index_272 = torch.ops.aten.index.Tensor(arg136_1, [arg312_1]);  arg136_1 = None
        index_273 = torch.ops.aten.index.Tensor(arg487_1, [arg312_1]);  arg487_1 = None
        constant_pad_nd_252 = torch.ops.aten.constant_pad_nd.default(index_272, [0, 0, 0, 1], 0.0);  index_272 = None
        constant_pad_nd_253 = torch.ops.aten.constant_pad_nd.default(index_273, [0, 1], 0.0);  index_273 = None
        index_274 = torch.ops.aten.index.Tensor(arg137_1, [arg313_1]);  arg137_1 = None
        index_275 = torch.ops.aten.index.Tensor(arg488_1, [arg313_1]);  arg488_1 = None
        constant_pad_nd_254 = torch.ops.aten.constant_pad_nd.default(index_274, [0, 0, 0, 1], 0.0);  index_274 = None
        constant_pad_nd_255 = torch.ops.aten.constant_pad_nd.default(index_275, [0, 1], 0.0);  index_275 = None
        index_276 = torch.ops.aten.index.Tensor(arg138_1, [arg314_1]);  arg138_1 = None
        index_277 = torch.ops.aten.index.Tensor(arg489_1, [arg314_1]);  arg489_1 = None
        constant_pad_nd_256 = torch.ops.aten.constant_pad_nd.default(index_276, [0, 0, 0, 4], 0.0);  index_276 = None
        constant_pad_nd_257 = torch.ops.aten.constant_pad_nd.default(index_277, [0, 4], 0.0);  index_277 = None
        index_278 = torch.ops.aten.index.Tensor(arg139_1, [arg315_1]);  arg139_1 = None
        index_279 = torch.ops.aten.index.Tensor(arg490_1, [arg315_1]);  arg490_1 = None
        constant_pad_nd_258 = torch.ops.aten.constant_pad_nd.default(index_278, [0, 0, 0, 4], 0.0);  index_278 = None
        constant_pad_nd_259 = torch.ops.aten.constant_pad_nd.default(index_279, [0, 4], 0.0);  index_279 = None
        index_280 = torch.ops.aten.index.Tensor(arg140_1, [arg316_1]);  arg140_1 = None
        index_281 = torch.ops.aten.index.Tensor(arg491_1, [arg316_1]);  arg491_1 = None
        constant_pad_nd_260 = torch.ops.aten.constant_pad_nd.default(index_280, [0, 0, 0, 1], 0.0);  index_280 = None
        constant_pad_nd_261 = torch.ops.aten.constant_pad_nd.default(index_281, [0, 1], 0.0);  index_281 = None
        index_282 = torch.ops.aten.index.Tensor(arg141_1, [arg317_1]);  arg141_1 = None
        index_283 = torch.ops.aten.index.Tensor(arg492_1, [arg317_1]);  arg492_1 = None
        constant_pad_nd_262 = torch.ops.aten.constant_pad_nd.default(index_282, [0, 0, 0, 1], 0.0);  index_282 = None
        constant_pad_nd_263 = torch.ops.aten.constant_pad_nd.default(index_283, [0, 1], 0.0);  index_283 = None
        index_284 = torch.ops.aten.index.Tensor(arg142_1, [arg318_1]);  arg142_1 = None
        index_285 = torch.ops.aten.index.Tensor(arg493_1, [arg318_1]);  arg493_1 = None
        constant_pad_nd_264 = torch.ops.aten.constant_pad_nd.default(index_284, [0, 0, 0, 5], 0.0);  index_284 = None
        constant_pad_nd_265 = torch.ops.aten.constant_pad_nd.default(index_285, [0, 5], 0.0);  index_285 = None
        index_286 = torch.ops.aten.index.Tensor(arg143_1, [arg319_1]);  arg143_1 = None
        index_287 = torch.ops.aten.index.Tensor(arg494_1, [arg319_1]);  arg494_1 = None
        constant_pad_nd_266 = torch.ops.aten.constant_pad_nd.default(index_286, [0, 0, 0, 5], 0.0);  index_286 = None
        constant_pad_nd_267 = torch.ops.aten.constant_pad_nd.default(index_287, [0, 5], 0.0);  index_287 = None
        index_288 = torch.ops.aten.index.Tensor(arg144_1, [arg320_1]);  arg144_1 = None
        index_289 = torch.ops.aten.index.Tensor(arg495_1, [arg320_1]);  arg495_1 = None
        index_290 = torch.ops.aten.index.Tensor(arg145_1, [arg321_1]);  arg145_1 = None
        index_291 = torch.ops.aten.index.Tensor(arg496_1, [arg321_1]);  arg496_1 = None
        constant_pad_nd_268 = torch.ops.aten.constant_pad_nd.default(index_290, [0, 0, 0, 4], 0.0);  index_290 = None
        constant_pad_nd_269 = torch.ops.aten.constant_pad_nd.default(index_291, [0, 4], 0.0);  index_291 = None
        index_292 = torch.ops.aten.index.Tensor(arg146_1, [arg322_1]);  arg146_1 = None
        index_293 = torch.ops.aten.index.Tensor(arg497_1, [arg322_1]);  arg497_1 = None
        constant_pad_nd_270 = torch.ops.aten.constant_pad_nd.default(index_292, [0, 0, 0, 5], 0.0);  index_292 = None
        constant_pad_nd_271 = torch.ops.aten.constant_pad_nd.default(index_293, [0, 5], 0.0);  index_293 = None
        index_294 = torch.ops.aten.index.Tensor(arg147_1, [arg323_1]);  arg147_1 = None
        index_295 = torch.ops.aten.index.Tensor(arg498_1, [arg323_1]);  arg498_1 = None
        constant_pad_nd_272 = torch.ops.aten.constant_pad_nd.default(index_294, [0, 0, 0, 1], 0.0);  index_294 = None
        constant_pad_nd_273 = torch.ops.aten.constant_pad_nd.default(index_295, [0, 1], 0.0);  index_295 = None
        index_296 = torch.ops.aten.index.Tensor(arg148_1, [arg324_1]);  arg148_1 = None
        index_297 = torch.ops.aten.index.Tensor(arg499_1, [arg324_1]);  arg499_1 = None
        constant_pad_nd_274 = torch.ops.aten.constant_pad_nd.default(index_296, [0, 0, 0, 4], 0.0);  index_296 = None
        constant_pad_nd_275 = torch.ops.aten.constant_pad_nd.default(index_297, [0, 4], 0.0);  index_297 = None
        index_298 = torch.ops.aten.index.Tensor(arg149_1, [arg325_1]);  arg149_1 = None
        index_299 = torch.ops.aten.index.Tensor(arg500_1, [arg325_1]);  arg500_1 = None
        constant_pad_nd_276 = torch.ops.aten.constant_pad_nd.default(index_298, [0, 0, 0, 4], 0.0);  index_298 = None
        constant_pad_nd_277 = torch.ops.aten.constant_pad_nd.default(index_299, [0, 4], 0.0);  index_299 = None
        index_300 = torch.ops.aten.index.Tensor(arg150_1, [arg326_1]);  arg150_1 = None
        index_301 = torch.ops.aten.index.Tensor(arg501_1, [arg326_1]);  arg501_1 = None
        index_302 = torch.ops.aten.index.Tensor(arg151_1, [arg327_1]);  arg151_1 = None
        index_303 = torch.ops.aten.index.Tensor(arg502_1, [arg327_1]);  arg502_1 = None
        constant_pad_nd_278 = torch.ops.aten.constant_pad_nd.default(index_302, [0, 0, 0, 4], 0.0);  index_302 = None
        constant_pad_nd_279 = torch.ops.aten.constant_pad_nd.default(index_303, [0, 4], 0.0);  index_303 = None
        index_304 = torch.ops.aten.index.Tensor(arg152_1, [arg328_1]);  arg152_1 = None
        index_305 = torch.ops.aten.index.Tensor(arg503_1, [arg328_1]);  arg503_1 = None
        constant_pad_nd_280 = torch.ops.aten.constant_pad_nd.default(index_304, [0, 0, 0, 1], 0.0);  index_304 = None
        constant_pad_nd_281 = torch.ops.aten.constant_pad_nd.default(index_305, [0, 1], 0.0);  index_305 = None
        index_306 = torch.ops.aten.index.Tensor(arg153_1, [arg329_1]);  arg153_1 = None
        index_307 = torch.ops.aten.index.Tensor(arg504_1, [arg329_1]);  arg504_1 = None
        constant_pad_nd_282 = torch.ops.aten.constant_pad_nd.default(index_306, [0, 0, 0, 1], 0.0);  index_306 = None
        constant_pad_nd_283 = torch.ops.aten.constant_pad_nd.default(index_307, [0, 1], 0.0);  index_307 = None
        index_308 = torch.ops.aten.index.Tensor(arg154_1, [arg330_1]);  arg154_1 = None
        index_309 = torch.ops.aten.index.Tensor(arg505_1, [arg330_1]);  arg505_1 = None
        constant_pad_nd_284 = torch.ops.aten.constant_pad_nd.default(index_308, [0, 0, 0, 5], 0.0);  index_308 = None
        constant_pad_nd_285 = torch.ops.aten.constant_pad_nd.default(index_309, [0, 5], 0.0);  index_309 = None
        index_310 = torch.ops.aten.index.Tensor(arg155_1, [arg331_1]);  arg155_1 = None
        index_311 = torch.ops.aten.index.Tensor(arg506_1, [arg331_1]);  arg506_1 = None
        constant_pad_nd_286 = torch.ops.aten.constant_pad_nd.default(index_310, [0, 0, 0, 5], 0.0);  index_310 = None
        constant_pad_nd_287 = torch.ops.aten.constant_pad_nd.default(index_311, [0, 5], 0.0);  index_311 = None
        index_312 = torch.ops.aten.index.Tensor(arg156_1, [arg332_1]);  arg156_1 = None
        index_313 = torch.ops.aten.index.Tensor(arg507_1, [arg332_1]);  arg507_1 = None
        constant_pad_nd_288 = torch.ops.aten.constant_pad_nd.default(index_312, [0, 0, 0, 3], 0.0);  index_312 = None
        constant_pad_nd_289 = torch.ops.aten.constant_pad_nd.default(index_313, [0, 3], 0.0);  index_313 = None
        index_314 = torch.ops.aten.index.Tensor(arg157_1, [arg333_1]);  arg157_1 = None
        index_315 = torch.ops.aten.index.Tensor(arg508_1, [arg333_1]);  arg508_1 = None
        constant_pad_nd_290 = torch.ops.aten.constant_pad_nd.default(index_314, [0, 0, 0, 4], 0.0);  index_314 = None
        constant_pad_nd_291 = torch.ops.aten.constant_pad_nd.default(index_315, [0, 4], 0.0);  index_315 = None
        index_316 = torch.ops.aten.index.Tensor(arg158_1, [arg334_1]);  arg158_1 = None
        index_317 = torch.ops.aten.index.Tensor(arg509_1, [arg334_1]);  arg509_1 = None
        constant_pad_nd_292 = torch.ops.aten.constant_pad_nd.default(index_316, [0, 0, 0, 4], 0.0);  index_316 = None
        constant_pad_nd_293 = torch.ops.aten.constant_pad_nd.default(index_317, [0, 4], 0.0);  index_317 = None
        index_318 = torch.ops.aten.index.Tensor(arg159_1, [arg335_1]);  arg159_1 = None
        index_319 = torch.ops.aten.index.Tensor(arg510_1, [arg335_1]);  arg510_1 = None
        constant_pad_nd_294 = torch.ops.aten.constant_pad_nd.default(index_318, [0, 0, 0, 4], 0.0);  index_318 = None
        constant_pad_nd_295 = torch.ops.aten.constant_pad_nd.default(index_319, [0, 4], 0.0);  index_319 = None
        index_320 = torch.ops.aten.index.Tensor(arg160_1, [arg336_1]);  arg160_1 = None
        index_321 = torch.ops.aten.index.Tensor(arg511_1, [arg336_1]);  arg511_1 = None
        constant_pad_nd_296 = torch.ops.aten.constant_pad_nd.default(index_320, [0, 0, 0, 4], 0.0);  index_320 = None
        constant_pad_nd_297 = torch.ops.aten.constant_pad_nd.default(index_321, [0, 4], 0.0);  index_321 = None
        index_322 = torch.ops.aten.index.Tensor(arg161_1, [arg337_1]);  arg161_1 = None
        index_323 = torch.ops.aten.index.Tensor(arg512_1, [arg337_1]);  arg512_1 = None
        constant_pad_nd_298 = torch.ops.aten.constant_pad_nd.default(index_322, [0, 0, 0, 4], 0.0);  index_322 = None
        constant_pad_nd_299 = torch.ops.aten.constant_pad_nd.default(index_323, [0, 4], 0.0);  index_323 = None
        index_324 = torch.ops.aten.index.Tensor(arg162_1, [arg338_1]);  arg162_1 = None
        index_325 = torch.ops.aten.index.Tensor(arg513_1, [arg338_1]);  arg513_1 = None
        constant_pad_nd_300 = torch.ops.aten.constant_pad_nd.default(index_324, [0, 0, 0, 3], 0.0);  index_324 = None
        constant_pad_nd_301 = torch.ops.aten.constant_pad_nd.default(index_325, [0, 3], 0.0);  index_325 = None
        index_326 = torch.ops.aten.index.Tensor(arg163_1, [arg339_1]);  arg163_1 = None
        index_327 = torch.ops.aten.index.Tensor(arg514_1, [arg339_1]);  arg514_1 = None
        constant_pad_nd_302 = torch.ops.aten.constant_pad_nd.default(index_326, [0, 0, 0, 1], 0.0);  index_326 = None
        constant_pad_nd_303 = torch.ops.aten.constant_pad_nd.default(index_327, [0, 1], 0.0);  index_327 = None
        index_328 = torch.ops.aten.index.Tensor(arg164_1, [arg340_1]);  arg164_1 = None
        index_329 = torch.ops.aten.index.Tensor(arg515_1, [arg340_1]);  arg515_1 = None
        constant_pad_nd_304 = torch.ops.aten.constant_pad_nd.default(index_328, [0, 0, 0, 4], 0.0);  index_328 = None
        constant_pad_nd_305 = torch.ops.aten.constant_pad_nd.default(index_329, [0, 4], 0.0);  index_329 = None
        index_330 = torch.ops.aten.index.Tensor(arg165_1, [arg341_1]);  arg165_1 = None
        index_331 = torch.ops.aten.index.Tensor(arg516_1, [arg341_1]);  arg516_1 = None
        constant_pad_nd_306 = torch.ops.aten.constant_pad_nd.default(index_330, [0, 0, 0, 1], 0.0);  index_330 = None
        constant_pad_nd_307 = torch.ops.aten.constant_pad_nd.default(index_331, [0, 1], 0.0);  index_331 = None
        index_332 = torch.ops.aten.index.Tensor(arg166_1, [arg342_1]);  arg166_1 = None
        index_333 = torch.ops.aten.index.Tensor(arg517_1, [arg342_1]);  arg517_1 = None
        constant_pad_nd_308 = torch.ops.aten.constant_pad_nd.default(index_332, [0, 0, 0, 1], 0.0);  index_332 = None
        constant_pad_nd_309 = torch.ops.aten.constant_pad_nd.default(index_333, [0, 1], 0.0);  index_333 = None
        index_334 = torch.ops.aten.index.Tensor(arg167_1, [arg343_1]);  arg167_1 = None
        index_335 = torch.ops.aten.index.Tensor(arg518_1, [arg343_1]);  arg518_1 = None
        constant_pad_nd_310 = torch.ops.aten.constant_pad_nd.default(index_334, [0, 0, 0, 4], 0.0);  index_334 = None
        constant_pad_nd_311 = torch.ops.aten.constant_pad_nd.default(index_335, [0, 4], 0.0);  index_335 = None
        index_336 = torch.ops.aten.index.Tensor(arg168_1, [arg344_1]);  arg168_1 = None
        index_337 = torch.ops.aten.index.Tensor(arg519_1, [arg344_1]);  arg519_1 = None
        constant_pad_nd_312 = torch.ops.aten.constant_pad_nd.default(index_336, [0, 0, 0, 1], 0.0);  index_336 = None
        constant_pad_nd_313 = torch.ops.aten.constant_pad_nd.default(index_337, [0, 1], 0.0);  index_337 = None
        index_338 = torch.ops.aten.index.Tensor(arg169_1, [arg345_1]);  arg169_1 = None
        index_339 = torch.ops.aten.index.Tensor(arg520_1, [arg345_1]);  arg520_1 = None
        constant_pad_nd_314 = torch.ops.aten.constant_pad_nd.default(index_338, [0, 0, 0, 5], 0.0);  index_338 = None
        constant_pad_nd_315 = torch.ops.aten.constant_pad_nd.default(index_339, [0, 5], 0.0);  index_339 = None
        index_340 = torch.ops.aten.index.Tensor(arg170_1, [arg346_1]);  arg170_1 = None
        index_341 = torch.ops.aten.index.Tensor(arg521_1, [arg346_1]);  arg521_1 = None
        constant_pad_nd_316 = torch.ops.aten.constant_pad_nd.default(index_340, [0, 0, 0, 5], 0.0);  index_340 = None
        constant_pad_nd_317 = torch.ops.aten.constant_pad_nd.default(index_341, [0, 5], 0.0);  index_341 = None
        index_342 = torch.ops.aten.index.Tensor(arg171_1, [arg347_1]);  arg171_1 = None
        index_343 = torch.ops.aten.index.Tensor(arg522_1, [arg347_1]);  arg522_1 = None
        constant_pad_nd_318 = torch.ops.aten.constant_pad_nd.default(index_342, [0, 0, 0, 4], 0.0);  index_342 = None
        constant_pad_nd_319 = torch.ops.aten.constant_pad_nd.default(index_343, [0, 4], 0.0);  index_343 = None
        index_344 = torch.ops.aten.index.Tensor(arg172_1, [arg348_1]);  arg172_1 = None
        index_345 = torch.ops.aten.index.Tensor(arg523_1, [arg348_1]);  arg523_1 = None
        constant_pad_nd_320 = torch.ops.aten.constant_pad_nd.default(index_344, [0, 0, 0, 5], 0.0);  index_344 = None
        constant_pad_nd_321 = torch.ops.aten.constant_pad_nd.default(index_345, [0, 5], 0.0);  index_345 = None
        index_346 = torch.ops.aten.index.Tensor(arg173_1, [arg349_1]);  arg173_1 = None
        index_347 = torch.ops.aten.index.Tensor(arg524_1, [arg349_1]);  arg524_1 = None
        constant_pad_nd_322 = torch.ops.aten.constant_pad_nd.default(index_346, [0, 0, 0, 1], 0.0);  index_346 = None
        constant_pad_nd_323 = torch.ops.aten.constant_pad_nd.default(index_347, [0, 1], 0.0);  index_347 = None
        index_348 = torch.ops.aten.index.Tensor(arg174_1, [arg350_1]);  arg174_1 = None
        index_349 = torch.ops.aten.index.Tensor(arg525_1, [arg350_1]);  arg525_1 = None
        constant_pad_nd_324 = torch.ops.aten.constant_pad_nd.default(index_348, [0, 0, 0, 4], 0.0);  index_348 = None
        constant_pad_nd_325 = torch.ops.aten.constant_pad_nd.default(index_349, [0, 4], 0.0);  index_349 = None
        cat = torch.ops.aten.cat.default([constant_pad_nd, constant_pad_nd_2, constant_pad_nd_4, constant_pad_nd_6, constant_pad_nd_8, constant_pad_nd_10, constant_pad_nd_12, constant_pad_nd_14, constant_pad_nd_16, constant_pad_nd_18, constant_pad_nd_20, constant_pad_nd_22, constant_pad_nd_24, constant_pad_nd_26, constant_pad_nd_28, constant_pad_nd_30, constant_pad_nd_32, constant_pad_nd_34, constant_pad_nd_36, constant_pad_nd_38, constant_pad_nd_40, constant_pad_nd_42, constant_pad_nd_44, constant_pad_nd_46, constant_pad_nd_48, constant_pad_nd_50, index_52, constant_pad_nd_52, constant_pad_nd_54, constant_pad_nd_56, constant_pad_nd_58, constant_pad_nd_60, constant_pad_nd_62, constant_pad_nd_64, constant_pad_nd_66, constant_pad_nd_68, constant_pad_nd_70, index_74, constant_pad_nd_72, constant_pad_nd_74, constant_pad_nd_76, constant_pad_nd_78, constant_pad_nd_80, constant_pad_nd_82, constant_pad_nd_84, constant_pad_nd_86, constant_pad_nd_88, constant_pad_nd_90, index_96, constant_pad_nd_92, constant_pad_nd_94, constant_pad_nd_96, constant_pad_nd_98, constant_pad_nd_100, constant_pad_nd_102, constant_pad_nd_104, constant_pad_nd_106, constant_pad_nd_108, constant_pad_nd_110, constant_pad_nd_112, constant_pad_nd_114, constant_pad_nd_116, constant_pad_nd_118, constant_pad_nd_120, constant_pad_nd_122, index_130, constant_pad_nd_124, constant_pad_nd_126, index_136, constant_pad_nd_128, constant_pad_nd_130, index_142, constant_pad_nd_132, constant_pad_nd_134, constant_pad_nd_136, constant_pad_nd_138, constant_pad_nd_140, constant_pad_nd_142, constant_pad_nd_144, constant_pad_nd_146, constant_pad_nd_148, constant_pad_nd_150, constant_pad_nd_152, constant_pad_nd_154, constant_pad_nd_156, constant_pad_nd_158, constant_pad_nd_160, constant_pad_nd_162, constant_pad_nd_164, constant_pad_nd_166, constant_pad_nd_168, index_182, constant_pad_nd_170, constant_pad_nd_172, constant_pad_nd_174, constant_pad_nd_176, constant_pad_nd_178, constant_pad_nd_180, constant_pad_nd_182, constant_pad_nd_184, constant_pad_nd_186, constant_pad_nd_188, constant_pad_nd_190, constant_pad_nd_192, index_208, constant_pad_nd_194, constant_pad_nd_196, constant_pad_nd_198, constant_pad_nd_200, constant_pad_nd_202, constant_pad_nd_204, constant_pad_nd_206, constant_pad_nd_208, index_226, index_228, constant_pad_nd_210, constant_pad_nd_212, constant_pad_nd_214, constant_pad_nd_216, constant_pad_nd_218, constant_pad_nd_220, constant_pad_nd_222, constant_pad_nd_224, constant_pad_nd_226, constant_pad_nd_228, constant_pad_nd_230, constant_pad_nd_232, constant_pad_nd_234, constant_pad_nd_236, constant_pad_nd_238, constant_pad_nd_240, constant_pad_nd_242, constant_pad_nd_244, constant_pad_nd_246, constant_pad_nd_248, constant_pad_nd_250, constant_pad_nd_252, constant_pad_nd_254, constant_pad_nd_256, constant_pad_nd_258, constant_pad_nd_260, constant_pad_nd_262, constant_pad_nd_264, constant_pad_nd_266, index_288, constant_pad_nd_268, constant_pad_nd_270, constant_pad_nd_272, constant_pad_nd_274, constant_pad_nd_276, index_300, constant_pad_nd_278, constant_pad_nd_280, constant_pad_nd_282, constant_pad_nd_284, constant_pad_nd_286, constant_pad_nd_288, constant_pad_nd_290, constant_pad_nd_292, constant_pad_nd_294, constant_pad_nd_296, constant_pad_nd_298, constant_pad_nd_300, constant_pad_nd_302, constant_pad_nd_304, constant_pad_nd_306, constant_pad_nd_308, constant_pad_nd_310, constant_pad_nd_312, constant_pad_nd_314, constant_pad_nd_316, constant_pad_nd_318, constant_pad_nd_320, constant_pad_nd_322, constant_pad_nd_324]);  constant_pad_nd = constant_pad_nd_2 = constant_pad_nd_4 = constant_pad_nd_6 = constant_pad_nd_8 = constant_pad_nd_10 = constant_pad_nd_12 = constant_pad_nd_14 = constant_pad_nd_16 = constant_pad_nd_18 = constant_pad_nd_20 = constant_pad_nd_22 = constant_pad_nd_24 = constant_pad_nd_26 = constant_pad_nd_28 = constant_pad_nd_30 = constant_pad_nd_32 = constant_pad_nd_34 = constant_pad_nd_36 = constant_pad_nd_38 = constant_pad_nd_40 = constant_pad_nd_42 = constant_pad_nd_44 = constant_pad_nd_46 = constant_pad_nd_48 = constant_pad_nd_50 = index_52 = constant_pad_nd_52 = constant_pad_nd_54 = constant_pad_nd_56 = constant_pad_nd_58 = constant_pad_nd_60 = constant_pad_nd_62 = constant_pad_nd_64 = constant_pad_nd_66 = constant_pad_nd_68 = constant_pad_nd_70 = index_74 = constant_pad_nd_72 = constant_pad_nd_74 = constant_pad_nd_76 = constant_pad_nd_78 = constant_pad_nd_80 = constant_pad_nd_82 = constant_pad_nd_84 = constant_pad_nd_86 = constant_pad_nd_88 = constant_pad_nd_90 = index_96 = constant_pad_nd_92 = constant_pad_nd_94 = constant_pad_nd_96 = constant_pad_nd_98 = constant_pad_nd_100 = constant_pad_nd_102 = constant_pad_nd_104 = constant_pad_nd_106 = constant_pad_nd_108 = constant_pad_nd_110 = constant_pad_nd_112 = constant_pad_nd_114 = constant_pad_nd_116 = constant_pad_nd_118 = constant_pad_nd_120 = constant_pad_nd_122 = index_130 = constant_pad_nd_124 = constant_pad_nd_126 = index_136 = constant_pad_nd_128 = constant_pad_nd_130 = index_142 = constant_pad_nd_132 = constant_pad_nd_134 = constant_pad_nd_136 = constant_pad_nd_138 = constant_pad_nd_140 = constant_pad_nd_142 = constant_pad_nd_144 = constant_pad_nd_146 = constant_pad_nd_148 = constant_pad_nd_150 = constant_pad_nd_152 = constant_pad_nd_154 = constant_pad_nd_156 = constant_pad_nd_158 = constant_pad_nd_160 = constant_pad_nd_162 = constant_pad_nd_164 = constant_pad_nd_166 = constant_pad_nd_168 = index_182 = constant_pad_nd_170 = constant_pad_nd_172 = constant_pad_nd_174 = constant_pad_nd_176 = constant_pad_nd_178 = constant_pad_nd_180 = constant_pad_nd_182 = constant_pad_nd_184 = constant_pad_nd_186 = constant_pad_nd_188 = constant_pad_nd_190 = constant_pad_nd_192 = index_208 = constant_pad_nd_194 = constant_pad_nd_196 = constant_pad_nd_198 = constant_pad_nd_200 = constant_pad_nd_202 = constant_pad_nd_204 = constant_pad_nd_206 = constant_pad_nd_208 = index_226 = index_228 = constant_pad_nd_210 = constant_pad_nd_212 = constant_pad_nd_214 = constant_pad_nd_216 = constant_pad_nd_218 = constant_pad_nd_220 = constant_pad_nd_222 = constant_pad_nd_224 = constant_pad_nd_226 = constant_pad_nd_228 = constant_pad_nd_230 = constant_pad_nd_232 = constant_pad_nd_234 = constant_pad_nd_236 = constant_pad_nd_238 = constant_pad_nd_240 = constant_pad_nd_242 = constant_pad_nd_244 = constant_pad_nd_246 = constant_pad_nd_248 = constant_pad_nd_250 = constant_pad_nd_252 = constant_pad_nd_254 = constant_pad_nd_256 = constant_pad_nd_258 = constant_pad_nd_260 = constant_pad_nd_262 = constant_pad_nd_264 = constant_pad_nd_266 = index_288 = constant_pad_nd_268 = constant_pad_nd_270 = constant_pad_nd_272 = constant_pad_nd_274 = constant_pad_nd_276 = index_300 = constant_pad_nd_278 = constant_pad_nd_280 = constant_pad_nd_282 = constant_pad_nd_284 = constant_pad_nd_286 = constant_pad_nd_288 = constant_pad_nd_290 = constant_pad_nd_292 = constant_pad_nd_294 = constant_pad_nd_296 = constant_pad_nd_298 = constant_pad_nd_300 = constant_pad_nd_302 = constant_pad_nd_304 = constant_pad_nd_306 = constant_pad_nd_308 = constant_pad_nd_310 = constant_pad_nd_312 = constant_pad_nd_314 = constant_pad_nd_316 = constant_pad_nd_318 = constant_pad_nd_320 = constant_pad_nd_322 = constant_pad_nd_324 = None
        cat_1 = torch.ops.aten.cat.default([constant_pad_nd_1, constant_pad_nd_3, constant_pad_nd_5, constant_pad_nd_7, constant_pad_nd_9, constant_pad_nd_11, constant_pad_nd_13, constant_pad_nd_15, constant_pad_nd_17, constant_pad_nd_19, constant_pad_nd_21, constant_pad_nd_23, constant_pad_nd_25, constant_pad_nd_27, constant_pad_nd_29, constant_pad_nd_31, constant_pad_nd_33, constant_pad_nd_35, constant_pad_nd_37, constant_pad_nd_39, constant_pad_nd_41, constant_pad_nd_43, constant_pad_nd_45, constant_pad_nd_47, constant_pad_nd_49, constant_pad_nd_51, index_53, constant_pad_nd_53, constant_pad_nd_55, constant_pad_nd_57, constant_pad_nd_59, constant_pad_nd_61, constant_pad_nd_63, constant_pad_nd_65, constant_pad_nd_67, constant_pad_nd_69, constant_pad_nd_71, index_75, constant_pad_nd_73, constant_pad_nd_75, constant_pad_nd_77, constant_pad_nd_79, constant_pad_nd_81, constant_pad_nd_83, constant_pad_nd_85, constant_pad_nd_87, constant_pad_nd_89, constant_pad_nd_91, index_97, constant_pad_nd_93, constant_pad_nd_95, constant_pad_nd_97, constant_pad_nd_99, constant_pad_nd_101, constant_pad_nd_103, constant_pad_nd_105, constant_pad_nd_107, constant_pad_nd_109, constant_pad_nd_111, constant_pad_nd_113, constant_pad_nd_115, constant_pad_nd_117, constant_pad_nd_119, constant_pad_nd_121, constant_pad_nd_123, index_131, constant_pad_nd_125, constant_pad_nd_127, index_137, constant_pad_nd_129, constant_pad_nd_131, index_143, constant_pad_nd_133, constant_pad_nd_135, constant_pad_nd_137, constant_pad_nd_139, constant_pad_nd_141, constant_pad_nd_143, constant_pad_nd_145, constant_pad_nd_147, constant_pad_nd_149, constant_pad_nd_151, constant_pad_nd_153, constant_pad_nd_155, constant_pad_nd_157, constant_pad_nd_159, constant_pad_nd_161, constant_pad_nd_163, constant_pad_nd_165, constant_pad_nd_167, constant_pad_nd_169, index_183, constant_pad_nd_171, constant_pad_nd_173, constant_pad_nd_175, constant_pad_nd_177, constant_pad_nd_179, constant_pad_nd_181, constant_pad_nd_183, constant_pad_nd_185, constant_pad_nd_187, constant_pad_nd_189, constant_pad_nd_191, constant_pad_nd_193, index_209, constant_pad_nd_195, constant_pad_nd_197, constant_pad_nd_199, constant_pad_nd_201, constant_pad_nd_203, constant_pad_nd_205, constant_pad_nd_207, constant_pad_nd_209, index_227, index_229, constant_pad_nd_211, constant_pad_nd_213, constant_pad_nd_215, constant_pad_nd_217, constant_pad_nd_219, constant_pad_nd_221, constant_pad_nd_223, constant_pad_nd_225, constant_pad_nd_227, constant_pad_nd_229, constant_pad_nd_231, constant_pad_nd_233, constant_pad_nd_235, constant_pad_nd_237, constant_pad_nd_239, constant_pad_nd_241, constant_pad_nd_243, constant_pad_nd_245, constant_pad_nd_247, constant_pad_nd_249, constant_pad_nd_251, constant_pad_nd_253, constant_pad_nd_255, constant_pad_nd_257, constant_pad_nd_259, constant_pad_nd_261, constant_pad_nd_263, constant_pad_nd_265, constant_pad_nd_267, index_289, constant_pad_nd_269, constant_pad_nd_271, constant_pad_nd_273, constant_pad_nd_275, constant_pad_nd_277, index_301, constant_pad_nd_279, constant_pad_nd_281, constant_pad_nd_283, constant_pad_nd_285, constant_pad_nd_287, constant_pad_nd_289, constant_pad_nd_291, constant_pad_nd_293, constant_pad_nd_295, constant_pad_nd_297, constant_pad_nd_299, constant_pad_nd_301, constant_pad_nd_303, constant_pad_nd_305, constant_pad_nd_307, constant_pad_nd_309, constant_pad_nd_311, constant_pad_nd_313, constant_pad_nd_315, constant_pad_nd_317, constant_pad_nd_319, constant_pad_nd_321, constant_pad_nd_323, constant_pad_nd_325]);  constant_pad_nd_1 = constant_pad_nd_3 = constant_pad_nd_5 = constant_pad_nd_7 = constant_pad_nd_9 = constant_pad_nd_11 = constant_pad_nd_13 = constant_pad_nd_15 = constant_pad_nd_17 = constant_pad_nd_19 = constant_pad_nd_21 = constant_pad_nd_23 = constant_pad_nd_25 = constant_pad_nd_27 = constant_pad_nd_29 = constant_pad_nd_31 = constant_pad_nd_33 = constant_pad_nd_35 = constant_pad_nd_37 = constant_pad_nd_39 = constant_pad_nd_41 = constant_pad_nd_43 = constant_pad_nd_45 = constant_pad_nd_47 = constant_pad_nd_49 = constant_pad_nd_51 = index_53 = constant_pad_nd_53 = constant_pad_nd_55 = constant_pad_nd_57 = constant_pad_nd_59 = constant_pad_nd_61 = constant_pad_nd_63 = constant_pad_nd_65 = constant_pad_nd_67 = constant_pad_nd_69 = constant_pad_nd_71 = index_75 = constant_pad_nd_73 = constant_pad_nd_75 = constant_pad_nd_77 = constant_pad_nd_79 = constant_pad_nd_81 = constant_pad_nd_83 = constant_pad_nd_85 = constant_pad_nd_87 = constant_pad_nd_89 = constant_pad_nd_91 = index_97 = constant_pad_nd_93 = constant_pad_nd_95 = constant_pad_nd_97 = constant_pad_nd_99 = constant_pad_nd_101 = constant_pad_nd_103 = constant_pad_nd_105 = constant_pad_nd_107 = constant_pad_nd_109 = constant_pad_nd_111 = constant_pad_nd_113 = constant_pad_nd_115 = constant_pad_nd_117 = constant_pad_nd_119 = constant_pad_nd_121 = constant_pad_nd_123 = index_131 = constant_pad_nd_125 = constant_pad_nd_127 = index_137 = constant_pad_nd_129 = constant_pad_nd_131 = index_143 = constant_pad_nd_133 = constant_pad_nd_135 = constant_pad_nd_137 = constant_pad_nd_139 = constant_pad_nd_141 = constant_pad_nd_143 = constant_pad_nd_145 = constant_pad_nd_147 = constant_pad_nd_149 = constant_pad_nd_151 = constant_pad_nd_153 = constant_pad_nd_155 = constant_pad_nd_157 = constant_pad_nd_159 = constant_pad_nd_161 = constant_pad_nd_163 = constant_pad_nd_165 = constant_pad_nd_167 = constant_pad_nd_169 = index_183 = constant_pad_nd_171 = constant_pad_nd_173 = constant_pad_nd_175 = constant_pad_nd_177 = constant_pad_nd_179 = constant_pad_nd_181 = constant_pad_nd_183 = constant_pad_nd_185 = constant_pad_nd_187 = constant_pad_nd_189 = constant_pad_nd_191 = constant_pad_nd_193 = index_209 = constant_pad_nd_195 = constant_pad_nd_197 = constant_pad_nd_199 = constant_pad_nd_201 = constant_pad_nd_203 = constant_pad_nd_205 = constant_pad_nd_207 = constant_pad_nd_209 = index_227 = index_229 = constant_pad_nd_211 = constant_pad_nd_213 = constant_pad_nd_215 = constant_pad_nd_217 = constant_pad_nd_219 = constant_pad_nd_221 = constant_pad_nd_223 = constant_pad_nd_225 = constant_pad_nd_227 = constant_pad_nd_229 = constant_pad_nd_231 = constant_pad_nd_233 = constant_pad_nd_235 = constant_pad_nd_237 = constant_pad_nd_239 = constant_pad_nd_241 = constant_pad_nd_243 = constant_pad_nd_245 = constant_pad_nd_247 = constant_pad_nd_249 = constant_pad_nd_251 = constant_pad_nd_253 = constant_pad_nd_255 = constant_pad_nd_257 = constant_pad_nd_259 = constant_pad_nd_261 = constant_pad_nd_263 = constant_pad_nd_265 = constant_pad_nd_267 = index_289 = constant_pad_nd_269 = constant_pad_nd_271 = constant_pad_nd_273 = constant_pad_nd_275 = constant_pad_nd_277 = index_301 = constant_pad_nd_279 = constant_pad_nd_281 = constant_pad_nd_283 = constant_pad_nd_285 = constant_pad_nd_287 = constant_pad_nd_289 = constant_pad_nd_291 = constant_pad_nd_293 = constant_pad_nd_295 = constant_pad_nd_297 = constant_pad_nd_299 = constant_pad_nd_301 = constant_pad_nd_303 = constant_pad_nd_305 = constant_pad_nd_307 = constant_pad_nd_309 = constant_pad_nd_311 = constant_pad_nd_313 = constant_pad_nd_315 = constant_pad_nd_317 = constant_pad_nd_319 = constant_pad_nd_321 = constant_pad_nd_323 = constant_pad_nd_325 = None
        constant_pad_nd_326 = torch.ops.aten.constant_pad_nd.default(slice_1, [0, 0, 0, 4], 0.0);  slice_1 = None
        constant_pad_nd_327 = torch.ops.aten.constant_pad_nd.default(slice_2, [0, 0, 0, 1], 0.0);  slice_2 = None
        constant_pad_nd_328 = torch.ops.aten.constant_pad_nd.default(slice_3, [0, 0, 0, 5], 0.0);  slice_3 = None
        constant_pad_nd_329 = torch.ops.aten.constant_pad_nd.default(slice_4, [0, 0, 0, 3], 0.0);  slice_4 = None
        constant_pad_nd_330 = torch.ops.aten.constant_pad_nd.default(slice_5, [0, 0, 0, 1], 0.0);  slice_5 = None
        constant_pad_nd_331 = torch.ops.aten.constant_pad_nd.default(slice_6, [0, 0, 0, 1], 0.0);  slice_6 = None
        constant_pad_nd_332 = torch.ops.aten.constant_pad_nd.default(slice_7, [0, 0, 0, 1], 0.0);  slice_7 = None
        constant_pad_nd_333 = torch.ops.aten.constant_pad_nd.default(slice_8, [0, 0, 0, 1], 0.0);  slice_8 = None
        constant_pad_nd_334 = torch.ops.aten.constant_pad_nd.default(slice_9, [0, 0, 0, 1], 0.0);  slice_9 = None
        constant_pad_nd_335 = torch.ops.aten.constant_pad_nd.default(slice_10, [0, 0, 0, 5], 0.0);  slice_10 = None
        constant_pad_nd_336 = torch.ops.aten.constant_pad_nd.default(slice_11, [0, 0, 0, 1], 0.0);  slice_11 = None
        constant_pad_nd_337 = torch.ops.aten.constant_pad_nd.default(slice_12, [0, 0, 0, 4], 0.0);  slice_12 = None
        constant_pad_nd_338 = torch.ops.aten.constant_pad_nd.default(slice_13, [0, 0, 0, 4], 0.0);  slice_13 = None
        constant_pad_nd_339 = torch.ops.aten.constant_pad_nd.default(slice_14, [0, 0, 0, 4], 0.0);  slice_14 = None
        constant_pad_nd_340 = torch.ops.aten.constant_pad_nd.default(slice_15, [0, 0, 0, 4], 0.0);  slice_15 = None
        constant_pad_nd_341 = torch.ops.aten.constant_pad_nd.default(slice_16, [0, 0, 0, 5], 0.0);  slice_16 = None
        constant_pad_nd_342 = torch.ops.aten.constant_pad_nd.default(slice_17, [0, 0, 0, 1], 0.0);  slice_17 = None
        constant_pad_nd_343 = torch.ops.aten.constant_pad_nd.default(slice_18, [0, 0, 0, 1], 0.0);  slice_18 = None
        constant_pad_nd_344 = torch.ops.aten.constant_pad_nd.default(slice_19, [0, 0, 0, 4], 0.0);  slice_19 = None
        constant_pad_nd_345 = torch.ops.aten.constant_pad_nd.default(slice_20, [0, 0, 0, 1], 0.0);  slice_20 = None
        constant_pad_nd_346 = torch.ops.aten.constant_pad_nd.default(slice_21, [0, 0, 0, 5], 0.0);  slice_21 = None
        constant_pad_nd_347 = torch.ops.aten.constant_pad_nd.default(slice_22, [0, 0, 0, 5], 0.0);  slice_22 = None
        constant_pad_nd_348 = torch.ops.aten.constant_pad_nd.default(slice_23, [0, 0, 0, 5], 0.0);  slice_23 = None
        constant_pad_nd_349 = torch.ops.aten.constant_pad_nd.default(slice_24, [0, 0, 0, 1], 0.0);  slice_24 = None
        constant_pad_nd_350 = torch.ops.aten.constant_pad_nd.default(slice_25, [0, 0, 0, 4], 0.0);  slice_25 = None
        constant_pad_nd_351 = torch.ops.aten.constant_pad_nd.default(slice_26, [0, 0, 0, 4], 0.0);  slice_26 = None
        constant_pad_nd_352 = torch.ops.aten.constant_pad_nd.default(slice_28, [0, 0, 0, 1], 0.0);  slice_28 = None
        constant_pad_nd_353 = torch.ops.aten.constant_pad_nd.default(slice_29, [0, 0, 0, 4], 0.0);  slice_29 = None
        constant_pad_nd_354 = torch.ops.aten.constant_pad_nd.default(slice_30, [0, 0, 0, 3], 0.0);  slice_30 = None
        constant_pad_nd_355 = torch.ops.aten.constant_pad_nd.default(slice_31, [0, 0, 0, 1], 0.0);  slice_31 = None
        constant_pad_nd_356 = torch.ops.aten.constant_pad_nd.default(slice_32, [0, 0, 0, 3], 0.0);  slice_32 = None
        constant_pad_nd_357 = torch.ops.aten.constant_pad_nd.default(slice_33, [0, 0, 0, 3], 0.0);  slice_33 = None
        constant_pad_nd_358 = torch.ops.aten.constant_pad_nd.default(slice_34, [0, 0, 0, 3], 0.0);  slice_34 = None
        constant_pad_nd_359 = torch.ops.aten.constant_pad_nd.default(slice_35, [0, 0, 0, 1], 0.0);  slice_35 = None
        constant_pad_nd_360 = torch.ops.aten.constant_pad_nd.default(slice_36, [0, 0, 0, 1], 0.0);  slice_36 = None
        constant_pad_nd_361 = torch.ops.aten.constant_pad_nd.default(slice_37, [0, 0, 0, 1], 0.0);  slice_37 = None
        constant_pad_nd_362 = torch.ops.aten.constant_pad_nd.default(slice_39, [0, 0, 0, 4], 0.0);  slice_39 = None
        constant_pad_nd_363 = torch.ops.aten.constant_pad_nd.default(slice_40, [0, 0, 0, 4], 0.0);  slice_40 = None
        constant_pad_nd_364 = torch.ops.aten.constant_pad_nd.default(slice_41, [0, 0, 0, 3], 0.0);  slice_41 = None
        constant_pad_nd_365 = torch.ops.aten.constant_pad_nd.default(slice_42, [0, 0, 0, 4], 0.0);  slice_42 = None
        constant_pad_nd_366 = torch.ops.aten.constant_pad_nd.default(slice_43, [0, 0, 0, 1], 0.0);  slice_43 = None
        constant_pad_nd_367 = torch.ops.aten.constant_pad_nd.default(slice_44, [0, 0, 0, 1], 0.0);  slice_44 = None
        constant_pad_nd_368 = torch.ops.aten.constant_pad_nd.default(slice_45, [0, 0, 0, 4], 0.0);  slice_45 = None
        constant_pad_nd_369 = torch.ops.aten.constant_pad_nd.default(slice_46, [0, 0, 0, 5], 0.0);  slice_46 = None
        constant_pad_nd_370 = torch.ops.aten.constant_pad_nd.default(slice_47, [0, 0, 0, 1], 0.0);  slice_47 = None
        constant_pad_nd_371 = torch.ops.aten.constant_pad_nd.default(slice_48, [0, 0, 0, 1], 0.0);  slice_48 = None
        constant_pad_nd_372 = torch.ops.aten.constant_pad_nd.default(slice_50, [0, 0, 0, 5], 0.0);  slice_50 = None
        constant_pad_nd_373 = torch.ops.aten.constant_pad_nd.default(slice_51, [0, 0, 0, 3], 0.0);  slice_51 = None
        constant_pad_nd_374 = torch.ops.aten.constant_pad_nd.default(slice_52, [0, 0, 0, 1], 0.0);  slice_52 = None
        constant_pad_nd_375 = torch.ops.aten.constant_pad_nd.default(slice_53, [0, 0, 0, 4], 0.0);  slice_53 = None
        constant_pad_nd_376 = torch.ops.aten.constant_pad_nd.default(slice_54, [0, 0, 0, 4], 0.0);  slice_54 = None
        constant_pad_nd_377 = torch.ops.aten.constant_pad_nd.default(slice_55, [0, 0, 0, 5], 0.0);  slice_55 = None
        constant_pad_nd_378 = torch.ops.aten.constant_pad_nd.default(slice_56, [0, 0, 0, 5], 0.0);  slice_56 = None
        constant_pad_nd_379 = torch.ops.aten.constant_pad_nd.default(slice_57, [0, 0, 0, 4], 0.0);  slice_57 = None
        constant_pad_nd_380 = torch.ops.aten.constant_pad_nd.default(slice_58, [0, 0, 0, 4], 0.0);  slice_58 = None
        constant_pad_nd_381 = torch.ops.aten.constant_pad_nd.default(slice_59, [0, 0, 0, 4], 0.0);  slice_59 = None
        constant_pad_nd_382 = torch.ops.aten.constant_pad_nd.default(slice_60, [0, 0, 0, 4], 0.0);  slice_60 = None
        constant_pad_nd_383 = torch.ops.aten.constant_pad_nd.default(slice_61, [0, 0, 0, 4], 0.0);  slice_61 = None
        constant_pad_nd_384 = torch.ops.aten.constant_pad_nd.default(slice_62, [0, 0, 0, 1], 0.0);  slice_62 = None
        constant_pad_nd_385 = torch.ops.aten.constant_pad_nd.default(slice_63, [0, 0, 0, 4], 0.0);  slice_63 = None
        constant_pad_nd_386 = torch.ops.aten.constant_pad_nd.default(slice_64, [0, 0, 0, 1], 0.0);  slice_64 = None
        constant_pad_nd_387 = torch.ops.aten.constant_pad_nd.default(slice_65, [0, 0, 0, 4], 0.0);  slice_65 = None
        constant_pad_nd_388 = torch.ops.aten.constant_pad_nd.default(slice_67, [0, 0, 0, 4], 0.0);  slice_67 = None
        constant_pad_nd_389 = torch.ops.aten.constant_pad_nd.default(slice_68, [0, 0, 0, 1], 0.0);  slice_68 = None
        constant_pad_nd_390 = torch.ops.aten.constant_pad_nd.default(slice_70, [0, 0, 0, 1], 0.0);  slice_70 = None
        constant_pad_nd_391 = torch.ops.aten.constant_pad_nd.default(slice_71, [0, 0, 0, 5], 0.0);  slice_71 = None
        constant_pad_nd_392 = torch.ops.aten.constant_pad_nd.default(slice_73, [0, 0, 0, 4], 0.0);  slice_73 = None
        constant_pad_nd_393 = torch.ops.aten.constant_pad_nd.default(slice_74, [0, 0, 0, 4], 0.0);  slice_74 = None
        constant_pad_nd_394 = torch.ops.aten.constant_pad_nd.default(slice_75, [0, 0, 0, 4], 0.0);  slice_75 = None
        constant_pad_nd_395 = torch.ops.aten.constant_pad_nd.default(slice_76, [0, 0, 0, 5], 0.0);  slice_76 = None
        constant_pad_nd_396 = torch.ops.aten.constant_pad_nd.default(slice_77, [0, 0, 0, 5], 0.0);  slice_77 = None
        constant_pad_nd_397 = torch.ops.aten.constant_pad_nd.default(slice_78, [0, 0, 0, 5], 0.0);  slice_78 = None
        constant_pad_nd_398 = torch.ops.aten.constant_pad_nd.default(slice_79, [0, 0, 0, 5], 0.0);  slice_79 = None
        constant_pad_nd_399 = torch.ops.aten.constant_pad_nd.default(slice_80, [0, 0, 0, 5], 0.0);  slice_80 = None
        constant_pad_nd_400 = torch.ops.aten.constant_pad_nd.default(slice_81, [0, 0, 0, 1], 0.0);  slice_81 = None
        constant_pad_nd_401 = torch.ops.aten.constant_pad_nd.default(slice_82, [0, 0, 0, 1], 0.0);  slice_82 = None
        constant_pad_nd_402 = torch.ops.aten.constant_pad_nd.default(slice_83, [0, 0, 0, 5], 0.0);  slice_83 = None
        constant_pad_nd_403 = torch.ops.aten.constant_pad_nd.default(slice_84, [0, 0, 0, 1], 0.0);  slice_84 = None
        constant_pad_nd_404 = torch.ops.aten.constant_pad_nd.default(slice_85, [0, 0, 0, 5], 0.0);  slice_85 = None
        constant_pad_nd_405 = torch.ops.aten.constant_pad_nd.default(slice_86, [0, 0, 0, 1], 0.0);  slice_86 = None
        constant_pad_nd_406 = torch.ops.aten.constant_pad_nd.default(slice_87, [0, 0, 0, 1], 0.0);  slice_87 = None
        constant_pad_nd_407 = torch.ops.aten.constant_pad_nd.default(slice_88, [0, 0, 0, 1], 0.0);  slice_88 = None
        constant_pad_nd_408 = torch.ops.aten.constant_pad_nd.default(slice_89, [0, 0, 0, 4], 0.0);  slice_89 = None
        constant_pad_nd_409 = torch.ops.aten.constant_pad_nd.default(slice_90, [0, 0, 0, 5], 0.0);  slice_90 = None
        constant_pad_nd_410 = torch.ops.aten.constant_pad_nd.default(slice_91, [0, 0, 0, 1], 0.0);  slice_91 = None
        constant_pad_nd_411 = torch.ops.aten.constant_pad_nd.default(slice_93, [0, 0, 0, 5], 0.0);  slice_93 = None
        constant_pad_nd_412 = torch.ops.aten.constant_pad_nd.default(slice_94, [0, 0, 0, 5], 0.0);  slice_94 = None
        constant_pad_nd_413 = torch.ops.aten.constant_pad_nd.default(slice_95, [0, 0, 0, 3], 0.0);  slice_95 = None
        constant_pad_nd_414 = torch.ops.aten.constant_pad_nd.default(slice_96, [0, 0, 0, 5], 0.0);  slice_96 = None
        constant_pad_nd_415 = torch.ops.aten.constant_pad_nd.default(slice_97, [0, 0, 0, 1], 0.0);  slice_97 = None
        constant_pad_nd_416 = torch.ops.aten.constant_pad_nd.default(slice_98, [0, 0, 0, 1], 0.0);  slice_98 = None
        constant_pad_nd_417 = torch.ops.aten.constant_pad_nd.default(slice_99, [0, 0, 0, 5], 0.0);  slice_99 = None
        constant_pad_nd_418 = torch.ops.aten.constant_pad_nd.default(slice_100, [0, 0, 0, 5], 0.0);  slice_100 = None
        constant_pad_nd_419 = torch.ops.aten.constant_pad_nd.default(slice_101, [0, 0, 0, 1], 0.0);  slice_101 = None
        constant_pad_nd_420 = torch.ops.aten.constant_pad_nd.default(slice_102, [0, 0, 0, 1], 0.0);  slice_102 = None
        constant_pad_nd_421 = torch.ops.aten.constant_pad_nd.default(slice_103, [0, 0, 0, 4], 0.0);  slice_103 = None
        constant_pad_nd_422 = torch.ops.aten.constant_pad_nd.default(slice_104, [0, 0, 0, 4], 0.0);  slice_104 = None
        constant_pad_nd_423 = torch.ops.aten.constant_pad_nd.default(slice_106, [0, 0, 0, 1], 0.0);  slice_106 = None
        constant_pad_nd_424 = torch.ops.aten.constant_pad_nd.default(slice_107, [0, 0, 0, 4], 0.0);  slice_107 = None
        constant_pad_nd_425 = torch.ops.aten.constant_pad_nd.default(slice_108, [0, 0, 0, 4], 0.0);  slice_108 = None
        constant_pad_nd_426 = torch.ops.aten.constant_pad_nd.default(slice_109, [0, 0, 0, 1], 0.0);  slice_109 = None
        constant_pad_nd_427 = torch.ops.aten.constant_pad_nd.default(slice_110, [0, 0, 0, 4], 0.0);  slice_110 = None
        constant_pad_nd_428 = torch.ops.aten.constant_pad_nd.default(slice_111, [0, 0, 0, 1], 0.0);  slice_111 = None
        constant_pad_nd_429 = torch.ops.aten.constant_pad_nd.default(slice_112, [0, 0, 0, 4], 0.0);  slice_112 = None
        constant_pad_nd_430 = torch.ops.aten.constant_pad_nd.default(slice_113, [0, 0, 0, 4], 0.0);  slice_113 = None
        constant_pad_nd_431 = torch.ops.aten.constant_pad_nd.default(slice_116, [0, 0, 0, 5], 0.0);  slice_116 = None
        constant_pad_nd_432 = torch.ops.aten.constant_pad_nd.default(slice_117, [0, 0, 0, 5], 0.0);  slice_117 = None
        constant_pad_nd_433 = torch.ops.aten.constant_pad_nd.default(slice_118, [0, 0, 0, 3], 0.0);  slice_118 = None
        constant_pad_nd_434 = torch.ops.aten.constant_pad_nd.default(slice_119, [0, 0, 0, 1], 0.0);  slice_119 = None
        constant_pad_nd_435 = torch.ops.aten.constant_pad_nd.default(slice_120, [0, 0, 0, 4], 0.0);  slice_120 = None
        constant_pad_nd_436 = torch.ops.aten.constant_pad_nd.default(slice_121, [0, 0, 0, 1], 0.0);  slice_121 = None
        constant_pad_nd_437 = torch.ops.aten.constant_pad_nd.default(slice_122, [0, 0, 0, 4], 0.0);  slice_122 = None
        constant_pad_nd_438 = torch.ops.aten.constant_pad_nd.default(slice_123, [0, 0, 0, 4], 0.0);  slice_123 = None
        constant_pad_nd_439 = torch.ops.aten.constant_pad_nd.default(slice_124, [0, 0, 0, 4], 0.0);  slice_124 = None
        constant_pad_nd_440 = torch.ops.aten.constant_pad_nd.default(slice_125, [0, 0, 0, 1], 0.0);  slice_125 = None
        constant_pad_nd_441 = torch.ops.aten.constant_pad_nd.default(slice_126, [0, 0, 0, 1], 0.0);  slice_126 = None
        constant_pad_nd_442 = torch.ops.aten.constant_pad_nd.default(slice_127, [0, 0, 0, 5], 0.0);  slice_127 = None
        constant_pad_nd_443 = torch.ops.aten.constant_pad_nd.default(slice_128, [0, 0, 0, 4], 0.0);  slice_128 = None
        constant_pad_nd_444 = torch.ops.aten.constant_pad_nd.default(slice_129, [0, 0, 0, 3], 0.0);  slice_129 = None
        constant_pad_nd_445 = torch.ops.aten.constant_pad_nd.default(slice_130, [0, 0, 0, 3], 0.0);  slice_130 = None
        constant_pad_nd_446 = torch.ops.aten.constant_pad_nd.default(slice_131, [0, 0, 0, 5], 0.0);  slice_131 = None
        constant_pad_nd_447 = torch.ops.aten.constant_pad_nd.default(slice_132, [0, 0, 0, 1], 0.0);  slice_132 = None
        constant_pad_nd_448 = torch.ops.aten.constant_pad_nd.default(slice_133, [0, 0, 0, 4], 0.0);  slice_133 = None
        constant_pad_nd_449 = torch.ops.aten.constant_pad_nd.default(slice_134, [0, 0, 0, 4], 0.0);  slice_134 = None
        constant_pad_nd_450 = torch.ops.aten.constant_pad_nd.default(slice_135, [0, 0, 0, 4], 0.0);  slice_135 = None
        constant_pad_nd_451 = torch.ops.aten.constant_pad_nd.default(slice_136, [0, 0, 0, 5], 0.0);  slice_136 = None
        constant_pad_nd_452 = torch.ops.aten.constant_pad_nd.default(slice_137, [0, 0, 0, 1], 0.0);  slice_137 = None
        constant_pad_nd_453 = torch.ops.aten.constant_pad_nd.default(slice_138, [0, 0, 0, 1], 0.0);  slice_138 = None
        constant_pad_nd_454 = torch.ops.aten.constant_pad_nd.default(slice_139, [0, 0, 0, 4], 0.0);  slice_139 = None
        constant_pad_nd_455 = torch.ops.aten.constant_pad_nd.default(slice_140, [0, 0, 0, 4], 0.0);  slice_140 = None
        constant_pad_nd_456 = torch.ops.aten.constant_pad_nd.default(slice_141, [0, 0, 0, 1], 0.0);  slice_141 = None
        constant_pad_nd_457 = torch.ops.aten.constant_pad_nd.default(slice_142, [0, 0, 0, 1], 0.0);  slice_142 = None
        constant_pad_nd_458 = torch.ops.aten.constant_pad_nd.default(slice_143, [0, 0, 0, 5], 0.0);  slice_143 = None
        constant_pad_nd_459 = torch.ops.aten.constant_pad_nd.default(slice_144, [0, 0, 0, 5], 0.0);  slice_144 = None
        constant_pad_nd_460 = torch.ops.aten.constant_pad_nd.default(slice_146, [0, 0, 0, 4], 0.0);  slice_146 = None
        constant_pad_nd_461 = torch.ops.aten.constant_pad_nd.default(slice_147, [0, 0, 0, 5], 0.0);  slice_147 = None
        constant_pad_nd_462 = torch.ops.aten.constant_pad_nd.default(slice_148, [0, 0, 0, 1], 0.0);  slice_148 = None
        constant_pad_nd_463 = torch.ops.aten.constant_pad_nd.default(slice_149, [0, 0, 0, 4], 0.0);  slice_149 = None
        constant_pad_nd_464 = torch.ops.aten.constant_pad_nd.default(slice_150, [0, 0, 0, 4], 0.0);  slice_150 = None
        constant_pad_nd_465 = torch.ops.aten.constant_pad_nd.default(slice_152, [0, 0, 0, 4], 0.0);  slice_152 = None
        constant_pad_nd_466 = torch.ops.aten.constant_pad_nd.default(slice_153, [0, 0, 0, 1], 0.0);  slice_153 = None
        constant_pad_nd_467 = torch.ops.aten.constant_pad_nd.default(slice_154, [0, 0, 0, 1], 0.0);  slice_154 = None
        constant_pad_nd_468 = torch.ops.aten.constant_pad_nd.default(slice_155, [0, 0, 0, 5], 0.0);  slice_155 = None
        constant_pad_nd_469 = torch.ops.aten.constant_pad_nd.default(slice_156, [0, 0, 0, 5], 0.0);  slice_156 = None
        constant_pad_nd_470 = torch.ops.aten.constant_pad_nd.default(slice_157, [0, 0, 0, 3], 0.0);  slice_157 = None
        constant_pad_nd_471 = torch.ops.aten.constant_pad_nd.default(slice_158, [0, 0, 0, 4], 0.0);  slice_158 = None
        constant_pad_nd_472 = torch.ops.aten.constant_pad_nd.default(slice_159, [0, 0, 0, 4], 0.0);  slice_159 = None
        constant_pad_nd_473 = torch.ops.aten.constant_pad_nd.default(slice_160, [0, 0, 0, 4], 0.0);  slice_160 = None
        constant_pad_nd_474 = torch.ops.aten.constant_pad_nd.default(slice_161, [0, 0, 0, 4], 0.0);  slice_161 = None
        constant_pad_nd_475 = torch.ops.aten.constant_pad_nd.default(slice_162, [0, 0, 0, 4], 0.0);  slice_162 = None
        constant_pad_nd_476 = torch.ops.aten.constant_pad_nd.default(slice_163, [0, 0, 0, 3], 0.0);  slice_163 = None
        constant_pad_nd_477 = torch.ops.aten.constant_pad_nd.default(slice_164, [0, 0, 0, 1], 0.0);  slice_164 = None
        constant_pad_nd_478 = torch.ops.aten.constant_pad_nd.default(slice_165, [0, 0, 0, 4], 0.0);  slice_165 = None
        constant_pad_nd_479 = torch.ops.aten.constant_pad_nd.default(slice_166, [0, 0, 0, 1], 0.0);  slice_166 = None
        constant_pad_nd_480 = torch.ops.aten.constant_pad_nd.default(slice_167, [0, 0, 0, 1], 0.0);  slice_167 = None
        constant_pad_nd_481 = torch.ops.aten.constant_pad_nd.default(slice_168, [0, 0, 0, 4], 0.0);  slice_168 = None
        constant_pad_nd_482 = torch.ops.aten.constant_pad_nd.default(slice_169, [0, 0, 0, 1], 0.0);  slice_169 = None
        constant_pad_nd_483 = torch.ops.aten.constant_pad_nd.default(slice_170, [0, 0, 0, 5], 0.0);  slice_170 = None
        constant_pad_nd_484 = torch.ops.aten.constant_pad_nd.default(slice_171, [0, 0, 0, 5], 0.0);  slice_171 = None
        constant_pad_nd_485 = torch.ops.aten.constant_pad_nd.default(slice_172, [0, 0, 0, 4], 0.0);  slice_172 = None
        constant_pad_nd_486 = torch.ops.aten.constant_pad_nd.default(slice_173, [0, 0, 0, 5], 0.0);  slice_173 = None
        constant_pad_nd_487 = torch.ops.aten.constant_pad_nd.default(slice_174, [0, 0, 0, 1], 0.0);  slice_174 = None
        constant_pad_nd_488 = torch.ops.aten.constant_pad_nd.default(slice_175, [0, 0, 0, 4], 0.0);  slice_175 = None
        cat_2 = torch.ops.aten.cat.default([constant_pad_nd_326, constant_pad_nd_326, constant_pad_nd_327, constant_pad_nd_327, constant_pad_nd_328, constant_pad_nd_328, constant_pad_nd_329, constant_pad_nd_329, constant_pad_nd_330, constant_pad_nd_330, constant_pad_nd_331, constant_pad_nd_331, constant_pad_nd_332, constant_pad_nd_332, constant_pad_nd_333, constant_pad_nd_333, constant_pad_nd_334, constant_pad_nd_334, constant_pad_nd_335, constant_pad_nd_335, constant_pad_nd_336, constant_pad_nd_336, constant_pad_nd_337, constant_pad_nd_337, constant_pad_nd_338, constant_pad_nd_338, constant_pad_nd_339, constant_pad_nd_339, constant_pad_nd_340, constant_pad_nd_340, constant_pad_nd_341, constant_pad_nd_341, constant_pad_nd_342, constant_pad_nd_342, constant_pad_nd_343, constant_pad_nd_343, constant_pad_nd_344, constant_pad_nd_344, constant_pad_nd_345, constant_pad_nd_345, constant_pad_nd_346, constant_pad_nd_346, constant_pad_nd_347, constant_pad_nd_347, constant_pad_nd_348, constant_pad_nd_348, constant_pad_nd_349, constant_pad_nd_349, constant_pad_nd_350, constant_pad_nd_350, constant_pad_nd_351, constant_pad_nd_351, slice_27, slice_27, constant_pad_nd_352, constant_pad_nd_352, constant_pad_nd_353, constant_pad_nd_353, constant_pad_nd_354, constant_pad_nd_354, constant_pad_nd_355, constant_pad_nd_355, constant_pad_nd_356, constant_pad_nd_356, constant_pad_nd_357, constant_pad_nd_357, constant_pad_nd_358, constant_pad_nd_358, constant_pad_nd_359, constant_pad_nd_359, constant_pad_nd_360, constant_pad_nd_360, constant_pad_nd_361, constant_pad_nd_361, slice_38, slice_38, constant_pad_nd_362, constant_pad_nd_362, constant_pad_nd_363, constant_pad_nd_363, constant_pad_nd_364, constant_pad_nd_364, constant_pad_nd_365, constant_pad_nd_365, constant_pad_nd_366, constant_pad_nd_366, constant_pad_nd_367, constant_pad_nd_367, constant_pad_nd_368, constant_pad_nd_368, constant_pad_nd_369, constant_pad_nd_369, constant_pad_nd_370, constant_pad_nd_370, constant_pad_nd_371, constant_pad_nd_371, slice_49, slice_49, constant_pad_nd_372, constant_pad_nd_372, constant_pad_nd_373, constant_pad_nd_373, constant_pad_nd_374, constant_pad_nd_374, constant_pad_nd_375, constant_pad_nd_375, constant_pad_nd_376, constant_pad_nd_376, constant_pad_nd_377, constant_pad_nd_377, constant_pad_nd_378, constant_pad_nd_378, constant_pad_nd_379, constant_pad_nd_379, constant_pad_nd_380, constant_pad_nd_380, constant_pad_nd_381, constant_pad_nd_381, constant_pad_nd_382, constant_pad_nd_382, constant_pad_nd_383, constant_pad_nd_383, constant_pad_nd_384, constant_pad_nd_384, constant_pad_nd_385, constant_pad_nd_385, constant_pad_nd_386, constant_pad_nd_386, constant_pad_nd_387, constant_pad_nd_387, slice_66, slice_66, constant_pad_nd_388, constant_pad_nd_388, constant_pad_nd_389, constant_pad_nd_389, slice_69, slice_69, constant_pad_nd_390, constant_pad_nd_390, constant_pad_nd_391, constant_pad_nd_391, slice_72, slice_72, constant_pad_nd_392, constant_pad_nd_392, constant_pad_nd_393, constant_pad_nd_393, constant_pad_nd_394, constant_pad_nd_394, constant_pad_nd_395, constant_pad_nd_395, constant_pad_nd_396, constant_pad_nd_396, constant_pad_nd_397, constant_pad_nd_397, constant_pad_nd_398, constant_pad_nd_398, constant_pad_nd_399, constant_pad_nd_399, constant_pad_nd_400, constant_pad_nd_400, constant_pad_nd_401, constant_pad_nd_401, constant_pad_nd_402, constant_pad_nd_402, constant_pad_nd_403, constant_pad_nd_403, constant_pad_nd_404, constant_pad_nd_404, constant_pad_nd_405, constant_pad_nd_405, constant_pad_nd_406, constant_pad_nd_406, constant_pad_nd_407, constant_pad_nd_407, constant_pad_nd_408, constant_pad_nd_408, constant_pad_nd_409, constant_pad_nd_409, constant_pad_nd_410, constant_pad_nd_410, slice_92, slice_92, constant_pad_nd_411, constant_pad_nd_411, constant_pad_nd_412, constant_pad_nd_412, constant_pad_nd_413, constant_pad_nd_413, constant_pad_nd_414, constant_pad_nd_414, constant_pad_nd_415, constant_pad_nd_415, constant_pad_nd_416, constant_pad_nd_416, constant_pad_nd_417, constant_pad_nd_417, constant_pad_nd_418, constant_pad_nd_418, constant_pad_nd_419, constant_pad_nd_419, constant_pad_nd_420, constant_pad_nd_420, constant_pad_nd_421, constant_pad_nd_421, constant_pad_nd_422, constant_pad_nd_422, slice_105, slice_105, constant_pad_nd_423, constant_pad_nd_423, constant_pad_nd_424, constant_pad_nd_424, constant_pad_nd_425, constant_pad_nd_425, constant_pad_nd_426, constant_pad_nd_426, constant_pad_nd_427, constant_pad_nd_427, constant_pad_nd_428, constant_pad_nd_428, constant_pad_nd_429, constant_pad_nd_429, constant_pad_nd_430, constant_pad_nd_430, slice_114, slice_114, slice_115, slice_115, constant_pad_nd_431, constant_pad_nd_431, constant_pad_nd_432, constant_pad_nd_432, constant_pad_nd_433, constant_pad_nd_433, constant_pad_nd_434, constant_pad_nd_434, constant_pad_nd_435, constant_pad_nd_435, constant_pad_nd_436, constant_pad_nd_436, constant_pad_nd_437, constant_pad_nd_437, constant_pad_nd_438, constant_pad_nd_438, constant_pad_nd_439, constant_pad_nd_439, constant_pad_nd_440, constant_pad_nd_440, constant_pad_nd_441, constant_pad_nd_441, constant_pad_nd_442, constant_pad_nd_442, constant_pad_nd_443, constant_pad_nd_443, constant_pad_nd_444, constant_pad_nd_444, constant_pad_nd_445, constant_pad_nd_445, constant_pad_nd_446, constant_pad_nd_446, constant_pad_nd_447, constant_pad_nd_447, constant_pad_nd_448, constant_pad_nd_448, constant_pad_nd_449, constant_pad_nd_449, constant_pad_nd_450, constant_pad_nd_450, constant_pad_nd_451, constant_pad_nd_451, constant_pad_nd_452, constant_pad_nd_452, constant_pad_nd_453, constant_pad_nd_453, constant_pad_nd_454, constant_pad_nd_454, constant_pad_nd_455, constant_pad_nd_455, constant_pad_nd_456, constant_pad_nd_456, constant_pad_nd_457, constant_pad_nd_457, constant_pad_nd_458, constant_pad_nd_458, constant_pad_nd_459, constant_pad_nd_459, slice_145, slice_145, constant_pad_nd_460, constant_pad_nd_460, constant_pad_nd_461, constant_pad_nd_461, constant_pad_nd_462, constant_pad_nd_462, constant_pad_nd_463, constant_pad_nd_463, constant_pad_nd_464, constant_pad_nd_464, slice_151, slice_151, constant_pad_nd_465, constant_pad_nd_465, constant_pad_nd_466, constant_pad_nd_466, constant_pad_nd_467, constant_pad_nd_467, constant_pad_nd_468, constant_pad_nd_468, constant_pad_nd_469, constant_pad_nd_469, constant_pad_nd_470, constant_pad_nd_470, constant_pad_nd_471, constant_pad_nd_471, constant_pad_nd_472, constant_pad_nd_472, constant_pad_nd_473, constant_pad_nd_473, constant_pad_nd_474, constant_pad_nd_474, constant_pad_nd_475, constant_pad_nd_475, constant_pad_nd_476, constant_pad_nd_476, constant_pad_nd_477, constant_pad_nd_477, constant_pad_nd_478, constant_pad_nd_478, constant_pad_nd_479, constant_pad_nd_479, constant_pad_nd_480, constant_pad_nd_480, constant_pad_nd_481, constant_pad_nd_481, constant_pad_nd_482, constant_pad_nd_482, constant_pad_nd_483, constant_pad_nd_483, constant_pad_nd_484, constant_pad_nd_484, constant_pad_nd_485, constant_pad_nd_485, constant_pad_nd_486, constant_pad_nd_486, constant_pad_nd_487, constant_pad_nd_487, constant_pad_nd_488, constant_pad_nd_488], 1);  constant_pad_nd_326 = constant_pad_nd_327 = constant_pad_nd_328 = constant_pad_nd_329 = constant_pad_nd_330 = constant_pad_nd_331 = constant_pad_nd_332 = constant_pad_nd_333 = constant_pad_nd_334 = constant_pad_nd_335 = constant_pad_nd_336 = constant_pad_nd_337 = constant_pad_nd_338 = constant_pad_nd_339 = constant_pad_nd_340 = constant_pad_nd_341 = constant_pad_nd_342 = constant_pad_nd_343 = constant_pad_nd_344 = constant_pad_nd_345 = constant_pad_nd_346 = constant_pad_nd_347 = constant_pad_nd_348 = constant_pad_nd_349 = constant_pad_nd_350 = constant_pad_nd_351 = slice_27 = constant_pad_nd_352 = constant_pad_nd_353 = constant_pad_nd_354 = constant_pad_nd_355 = constant_pad_nd_356 = constant_pad_nd_357 = constant_pad_nd_358 = constant_pad_nd_359 = constant_pad_nd_360 = constant_pad_nd_361 = slice_38 = constant_pad_nd_362 = constant_pad_nd_363 = constant_pad_nd_364 = constant_pad_nd_365 = constant_pad_nd_366 = constant_pad_nd_367 = constant_pad_nd_368 = constant_pad_nd_369 = constant_pad_nd_370 = constant_pad_nd_371 = slice_49 = constant_pad_nd_372 = constant_pad_nd_373 = constant_pad_nd_374 = constant_pad_nd_375 = constant_pad_nd_376 = constant_pad_nd_377 = constant_pad_nd_378 = constant_pad_nd_379 = constant_pad_nd_380 = constant_pad_nd_381 = constant_pad_nd_382 = constant_pad_nd_383 = constant_pad_nd_384 = constant_pad_nd_385 = constant_pad_nd_386 = constant_pad_nd_387 = slice_66 = constant_pad_nd_388 = constant_pad_nd_389 = slice_69 = constant_pad_nd_390 = constant_pad_nd_391 = slice_72 = constant_pad_nd_392 = constant_pad_nd_393 = constant_pad_nd_394 = constant_pad_nd_395 = constant_pad_nd_396 = constant_pad_nd_397 = constant_pad_nd_398 = constant_pad_nd_399 = constant_pad_nd_400 = constant_pad_nd_401 = constant_pad_nd_402 = constant_pad_nd_403 = constant_pad_nd_404 = constant_pad_nd_405 = constant_pad_nd_406 = constant_pad_nd_407 = constant_pad_nd_408 = constant_pad_nd_409 = constant_pad_nd_410 = slice_92 = constant_pad_nd_411 = constant_pad_nd_412 = constant_pad_nd_413 = constant_pad_nd_414 = constant_pad_nd_415 = constant_pad_nd_416 = constant_pad_nd_417 = constant_pad_nd_418 = constant_pad_nd_419 = constant_pad_nd_420 = constant_pad_nd_421 = constant_pad_nd_422 = slice_105 = constant_pad_nd_423 = constant_pad_nd_424 = constant_pad_nd_425 = constant_pad_nd_426 = constant_pad_nd_427 = constant_pad_nd_428 = constant_pad_nd_429 = constant_pad_nd_430 = slice_114 = slice_115 = constant_pad_nd_431 = constant_pad_nd_432 = constant_pad_nd_433 = constant_pad_nd_434 = constant_pad_nd_435 = constant_pad_nd_436 = constant_pad_nd_437 = constant_pad_nd_438 = constant_pad_nd_439 = constant_pad_nd_440 = constant_pad_nd_441 = constant_pad_nd_442 = constant_pad_nd_443 = constant_pad_nd_444 = constant_pad_nd_445 = constant_pad_nd_446 = constant_pad_nd_447 = constant_pad_nd_448 = constant_pad_nd_449 = constant_pad_nd_450 = constant_pad_nd_451 = constant_pad_nd_452 = constant_pad_nd_453 = constant_pad_nd_454 = constant_pad_nd_455 = constant_pad_nd_456 = constant_pad_nd_457 = constant_pad_nd_458 = constant_pad_nd_459 = slice_145 = constant_pad_nd_460 = constant_pad_nd_461 = constant_pad_nd_462 = constant_pad_nd_463 = constant_pad_nd_464 = slice_151 = constant_pad_nd_465 = constant_pad_nd_466 = constant_pad_nd_467 = constant_pad_nd_468 = constant_pad_nd_469 = constant_pad_nd_470 = constant_pad_nd_471 = constant_pad_nd_472 = constant_pad_nd_473 = constant_pad_nd_474 = constant_pad_nd_475 = constant_pad_nd_476 = constant_pad_nd_477 = constant_pad_nd_478 = constant_pad_nd_479 = constant_pad_nd_480 = constant_pad_nd_481 = constant_pad_nd_482 = constant_pad_nd_483 = constant_pad_nd_484 = constant_pad_nd_485 = constant_pad_nd_486 = constant_pad_nd_487 = constant_pad_nd_488 = None
        view = torch.ops.aten.view.default(cat_2, [49, 350, 12, 3]);  cat_2 = None
        unsqueeze = torch.ops.aten.unsqueeze.default(cat, 0);  cat = None
        expand = torch.ops.aten.expand.default(unsqueeze, [49, 350, 12, 3]);  unsqueeze = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(cat_1, 0);  cat_1 = None
        expand_1 = torch.ops.aten.expand.default(unsqueeze_1, [49, 350, 12]);  unsqueeze_1 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(expand_1, 3)
        bitwise_not = torch.ops.aten.bitwise_not.default(unsqueeze_2);  unsqueeze_2 = None
        full_default = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(bitwise_not, full_default, expand);  bitwise_not = full_default = expand = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(expand_1, 3)
        bitwise_not_1 = torch.ops.aten.bitwise_not.default(unsqueeze_3);  unsqueeze_3 = None
        full_default_1 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1 = torch.ops.aten.where.self(bitwise_not_1, full_default_1, view);  bitwise_not_1 = full_default_1 = view = None
        sub = torch.ops.aten.sub.Tensor(where, where_1);  where = where_1 = None
        pow_1 = torch.ops.aten.pow.Tensor_Scalar(sub, 2);  sub = None
        sum_1 = torch.ops.aten.sum.dim_IntList(pow_1, [-1, -2]);  pow_1 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(expand_1, [-1]);  expand_1 = None
        div = torch.ops.aten.div.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
        isnan = torch.ops.aten.isnan.default(div)
        full_default_2 = torch.ops.aten.full.default([], 100000000.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2 = torch.ops.aten.where.self(isnan, full_default_2, div);  isnan = full_default_2 = None
        eq = torch.ops.aten.eq.Scalar(div, -inf)
        full_default_3 = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_3 = torch.ops.aten.where.self(eq, full_default_3, where_2);  eq = full_default_3 = where_2 = None
        eq_1 = torch.ops.aten.eq.Scalar(div, inf);  div = None
        full_default_4 = torch.ops.aten.full.default([], 3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_4 = torch.ops.aten.where.self(eq_1, full_default_4, where_3);  eq_1 = full_default_4 = where_3 = None
        add = torch.ops.aten.add.Tensor(where_4, 1e-08);  where_4 = None
        sqrt = torch.ops.aten.sqrt.default(add);  add = None
        slice_176 = torch.ops.aten.slice.Tensor(sqrt, 1, 0, 2)
        min_1 = torch.ops.aten.min.dim(slice_176, -1);  slice_176 = None
        getitem_1 = min_1[1];  min_1 = None
        index_350 = torch.ops.aten.index.Tensor(arg176_1, [getitem_1]);  arg176_1 = None
        gt = torch.ops.aten.gt.Scalar(getitem_1, 0);  getitem_1 = None
        slice_177 = torch.ops.aten.slice.Tensor(sqrt, 1, 2, 4)
        min_2 = torch.ops.aten.min.dim(slice_177, -1);  slice_177 = None
        getitem_3 = min_2[1];  min_2 = None
        index_351 = torch.ops.aten.index.Tensor(arg177_1, [getitem_3]);  arg177_1 = None
        gt_1 = torch.ops.aten.gt.Scalar(getitem_3, 0);  getitem_3 = None
        slice_178 = torch.ops.aten.slice.Tensor(sqrt, 1, 4, 6)
        min_3 = torch.ops.aten.min.dim(slice_178, -1);  slice_178 = None
        getitem_5 = min_3[1];  min_3 = None
        index_352 = torch.ops.aten.index.Tensor(arg178_1, [getitem_5]);  arg178_1 = None
        gt_2 = torch.ops.aten.gt.Scalar(getitem_5, 0);  getitem_5 = None
        slice_179 = torch.ops.aten.slice.Tensor(sqrt, 1, 6, 8)
        min_4 = torch.ops.aten.min.dim(slice_179, -1);  slice_179 = None
        getitem_7 = min_4[1];  min_4 = None
        index_353 = torch.ops.aten.index.Tensor(arg179_1, [getitem_7]);  arg179_1 = None
        gt_3 = torch.ops.aten.gt.Scalar(getitem_7, 0);  getitem_7 = None
        slice_180 = torch.ops.aten.slice.Tensor(sqrt, 1, 8, 10)
        min_5 = torch.ops.aten.min.dim(slice_180, -1);  slice_180 = None
        getitem_9 = min_5[1];  min_5 = None
        index_354 = torch.ops.aten.index.Tensor(arg180_1, [getitem_9]);  arg180_1 = None
        gt_4 = torch.ops.aten.gt.Scalar(getitem_9, 0);  getitem_9 = None
        slice_181 = torch.ops.aten.slice.Tensor(sqrt, 1, 10, 12)
        min_6 = torch.ops.aten.min.dim(slice_181, -1);  slice_181 = None
        getitem_11 = min_6[1];  min_6 = None
        index_355 = torch.ops.aten.index.Tensor(arg181_1, [getitem_11]);  arg181_1 = None
        gt_5 = torch.ops.aten.gt.Scalar(getitem_11, 0);  getitem_11 = None
        slice_182 = torch.ops.aten.slice.Tensor(sqrt, 1, 12, 14)
        min_7 = torch.ops.aten.min.dim(slice_182, -1);  slice_182 = None
        getitem_13 = min_7[1];  min_7 = None
        index_356 = torch.ops.aten.index.Tensor(arg182_1, [getitem_13]);  arg182_1 = None
        gt_6 = torch.ops.aten.gt.Scalar(getitem_13, 0);  getitem_13 = None
        slice_183 = torch.ops.aten.slice.Tensor(sqrt, 1, 14, 16)
        min_8 = torch.ops.aten.min.dim(slice_183, -1);  slice_183 = None
        getitem_15 = min_8[1];  min_8 = None
        index_357 = torch.ops.aten.index.Tensor(arg183_1, [getitem_15]);  arg183_1 = None
        gt_7 = torch.ops.aten.gt.Scalar(getitem_15, 0);  getitem_15 = None
        slice_184 = torch.ops.aten.slice.Tensor(sqrt, 1, 16, 18)
        min_9 = torch.ops.aten.min.dim(slice_184, -1);  slice_184 = None
        getitem_17 = min_9[1];  min_9 = None
        index_358 = torch.ops.aten.index.Tensor(arg184_1, [getitem_17]);  arg184_1 = None
        gt_8 = torch.ops.aten.gt.Scalar(getitem_17, 0);  getitem_17 = None
        slice_185 = torch.ops.aten.slice.Tensor(sqrt, 1, 18, 20)
        min_10 = torch.ops.aten.min.dim(slice_185, -1);  slice_185 = None
        getitem_19 = min_10[1];  min_10 = None
        index_359 = torch.ops.aten.index.Tensor(arg185_1, [getitem_19]);  arg185_1 = None
        gt_9 = torch.ops.aten.gt.Scalar(getitem_19, 0);  getitem_19 = None
        slice_186 = torch.ops.aten.slice.Tensor(sqrt, 1, 20, 22)
        min_11 = torch.ops.aten.min.dim(slice_186, -1);  slice_186 = None
        getitem_21 = min_11[1];  min_11 = None
        index_360 = torch.ops.aten.index.Tensor(arg186_1, [getitem_21]);  arg186_1 = None
        gt_10 = torch.ops.aten.gt.Scalar(getitem_21, 0);  getitem_21 = None
        slice_187 = torch.ops.aten.slice.Tensor(sqrt, 1, 22, 24)
        min_12 = torch.ops.aten.min.dim(slice_187, -1);  slice_187 = None
        getitem_23 = min_12[1];  min_12 = None
        index_361 = torch.ops.aten.index.Tensor(arg187_1, [getitem_23]);  arg187_1 = None
        gt_11 = torch.ops.aten.gt.Scalar(getitem_23, 0);  getitem_23 = None
        slice_188 = torch.ops.aten.slice.Tensor(sqrt, 1, 24, 26)
        min_13 = torch.ops.aten.min.dim(slice_188, -1);  slice_188 = None
        getitem_25 = min_13[1];  min_13 = None
        index_362 = torch.ops.aten.index.Tensor(arg188_1, [getitem_25]);  arg188_1 = None
        gt_12 = torch.ops.aten.gt.Scalar(getitem_25, 0);  getitem_25 = None
        slice_189 = torch.ops.aten.slice.Tensor(sqrt, 1, 26, 28)
        min_14 = torch.ops.aten.min.dim(slice_189, -1);  slice_189 = None
        getitem_27 = min_14[1];  min_14 = None
        index_363 = torch.ops.aten.index.Tensor(arg189_1, [getitem_27]);  arg189_1 = None
        gt_13 = torch.ops.aten.gt.Scalar(getitem_27, 0);  getitem_27 = None
        slice_190 = torch.ops.aten.slice.Tensor(sqrt, 1, 28, 30)
        min_15 = torch.ops.aten.min.dim(slice_190, -1);  slice_190 = None
        getitem_29 = min_15[1];  min_15 = None
        index_364 = torch.ops.aten.index.Tensor(arg190_1, [getitem_29]);  arg190_1 = None
        gt_14 = torch.ops.aten.gt.Scalar(getitem_29, 0);  getitem_29 = None
        slice_191 = torch.ops.aten.slice.Tensor(sqrt, 1, 30, 32)
        min_16 = torch.ops.aten.min.dim(slice_191, -1);  slice_191 = None
        getitem_31 = min_16[1];  min_16 = None
        index_365 = torch.ops.aten.index.Tensor(arg191_1, [getitem_31]);  arg191_1 = None
        gt_15 = torch.ops.aten.gt.Scalar(getitem_31, 0);  getitem_31 = None
        slice_192 = torch.ops.aten.slice.Tensor(sqrt, 1, 32, 34)
        min_17 = torch.ops.aten.min.dim(slice_192, -1);  slice_192 = None
        getitem_33 = min_17[1];  min_17 = None
        index_366 = torch.ops.aten.index.Tensor(arg192_1, [getitem_33]);  arg192_1 = None
        gt_16 = torch.ops.aten.gt.Scalar(getitem_33, 0);  getitem_33 = None
        slice_193 = torch.ops.aten.slice.Tensor(sqrt, 1, 34, 36)
        min_18 = torch.ops.aten.min.dim(slice_193, -1);  slice_193 = None
        getitem_35 = min_18[1];  min_18 = None
        index_367 = torch.ops.aten.index.Tensor(arg193_1, [getitem_35]);  arg193_1 = None
        gt_17 = torch.ops.aten.gt.Scalar(getitem_35, 0);  getitem_35 = None
        slice_194 = torch.ops.aten.slice.Tensor(sqrt, 1, 36, 38)
        min_19 = torch.ops.aten.min.dim(slice_194, -1);  slice_194 = None
        getitem_37 = min_19[1];  min_19 = None
        index_368 = torch.ops.aten.index.Tensor(arg194_1, [getitem_37]);  arg194_1 = None
        gt_18 = torch.ops.aten.gt.Scalar(getitem_37, 0);  getitem_37 = None
        slice_195 = torch.ops.aten.slice.Tensor(sqrt, 1, 38, 40)
        min_20 = torch.ops.aten.min.dim(slice_195, -1);  slice_195 = None
        getitem_39 = min_20[1];  min_20 = None
        index_369 = torch.ops.aten.index.Tensor(arg195_1, [getitem_39]);  arg195_1 = None
        gt_19 = torch.ops.aten.gt.Scalar(getitem_39, 0);  getitem_39 = None
        slice_196 = torch.ops.aten.slice.Tensor(sqrt, 1, 40, 42)
        min_21 = torch.ops.aten.min.dim(slice_196, -1);  slice_196 = None
        getitem_41 = min_21[1];  min_21 = None
        index_370 = torch.ops.aten.index.Tensor(arg196_1, [getitem_41]);  arg196_1 = None
        gt_20 = torch.ops.aten.gt.Scalar(getitem_41, 0);  getitem_41 = None
        slice_197 = torch.ops.aten.slice.Tensor(sqrt, 1, 42, 44)
        min_22 = torch.ops.aten.min.dim(slice_197, -1);  slice_197 = None
        getitem_43 = min_22[1];  min_22 = None
        index_371 = torch.ops.aten.index.Tensor(arg197_1, [getitem_43]);  arg197_1 = None
        gt_21 = torch.ops.aten.gt.Scalar(getitem_43, 0);  getitem_43 = None
        slice_198 = torch.ops.aten.slice.Tensor(sqrt, 1, 44, 46)
        min_23 = torch.ops.aten.min.dim(slice_198, -1);  slice_198 = None
        getitem_45 = min_23[1];  min_23 = None
        index_372 = torch.ops.aten.index.Tensor(arg198_1, [getitem_45]);  arg198_1 = None
        gt_22 = torch.ops.aten.gt.Scalar(getitem_45, 0);  getitem_45 = None
        slice_199 = torch.ops.aten.slice.Tensor(sqrt, 1, 46, 48)
        min_24 = torch.ops.aten.min.dim(slice_199, -1);  slice_199 = None
        getitem_47 = min_24[1];  min_24 = None
        index_373 = torch.ops.aten.index.Tensor(arg199_1, [getitem_47]);  arg199_1 = None
        gt_23 = torch.ops.aten.gt.Scalar(getitem_47, 0);  getitem_47 = None
        slice_200 = torch.ops.aten.slice.Tensor(sqrt, 1, 48, 50)
        min_25 = torch.ops.aten.min.dim(slice_200, -1);  slice_200 = None
        getitem_49 = min_25[1];  min_25 = None
        index_374 = torch.ops.aten.index.Tensor(arg200_1, [getitem_49]);  arg200_1 = None
        gt_24 = torch.ops.aten.gt.Scalar(getitem_49, 0);  getitem_49 = None
        slice_201 = torch.ops.aten.slice.Tensor(sqrt, 1, 50, 52)
        min_26 = torch.ops.aten.min.dim(slice_201, -1);  slice_201 = None
        getitem_51 = min_26[1];  min_26 = None
        index_375 = torch.ops.aten.index.Tensor(arg201_1, [getitem_51]);  arg201_1 = None
        gt_25 = torch.ops.aten.gt.Scalar(getitem_51, 0);  getitem_51 = None
        slice_202 = torch.ops.aten.slice.Tensor(sqrt, 1, 52, 54)
        min_27 = torch.ops.aten.min.dim(slice_202, -1);  slice_202 = None
        getitem_53 = min_27[1];  min_27 = None
        index_376 = torch.ops.aten.index.Tensor(arg202_1, [getitem_53]);  arg202_1 = None
        gt_26 = torch.ops.aten.gt.Scalar(getitem_53, 0);  getitem_53 = None
        slice_203 = torch.ops.aten.slice.Tensor(sqrt, 1, 54, 56)
        min_28 = torch.ops.aten.min.dim(slice_203, -1);  slice_203 = None
        getitem_55 = min_28[1];  min_28 = None
        index_377 = torch.ops.aten.index.Tensor(arg203_1, [getitem_55]);  arg203_1 = None
        gt_27 = torch.ops.aten.gt.Scalar(getitem_55, 0);  getitem_55 = None
        slice_204 = torch.ops.aten.slice.Tensor(sqrt, 1, 56, 58)
        min_29 = torch.ops.aten.min.dim(slice_204, -1);  slice_204 = None
        getitem_57 = min_29[1];  min_29 = None
        index_378 = torch.ops.aten.index.Tensor(arg204_1, [getitem_57]);  arg204_1 = None
        gt_28 = torch.ops.aten.gt.Scalar(getitem_57, 0);  getitem_57 = None
        slice_205 = torch.ops.aten.slice.Tensor(sqrt, 1, 58, 60)
        min_30 = torch.ops.aten.min.dim(slice_205, -1);  slice_205 = None
        getitem_59 = min_30[1];  min_30 = None
        index_379 = torch.ops.aten.index.Tensor(arg205_1, [getitem_59]);  arg205_1 = None
        gt_29 = torch.ops.aten.gt.Scalar(getitem_59, 0);  getitem_59 = None
        slice_206 = torch.ops.aten.slice.Tensor(sqrt, 1, 60, 62)
        min_31 = torch.ops.aten.min.dim(slice_206, -1);  slice_206 = None
        getitem_61 = min_31[1];  min_31 = None
        index_380 = torch.ops.aten.index.Tensor(arg206_1, [getitem_61]);  arg206_1 = None
        gt_30 = torch.ops.aten.gt.Scalar(getitem_61, 0);  getitem_61 = None
        slice_207 = torch.ops.aten.slice.Tensor(sqrt, 1, 62, 64)
        min_32 = torch.ops.aten.min.dim(slice_207, -1);  slice_207 = None
        getitem_63 = min_32[1];  min_32 = None
        index_381 = torch.ops.aten.index.Tensor(arg207_1, [getitem_63]);  arg207_1 = None
        gt_31 = torch.ops.aten.gt.Scalar(getitem_63, 0);  getitem_63 = None
        slice_208 = torch.ops.aten.slice.Tensor(sqrt, 1, 64, 66)
        min_33 = torch.ops.aten.min.dim(slice_208, -1);  slice_208 = None
        getitem_65 = min_33[1];  min_33 = None
        index_382 = torch.ops.aten.index.Tensor(arg208_1, [getitem_65]);  arg208_1 = None
        gt_32 = torch.ops.aten.gt.Scalar(getitem_65, 0);  getitem_65 = None
        slice_209 = torch.ops.aten.slice.Tensor(sqrt, 1, 66, 68)
        min_34 = torch.ops.aten.min.dim(slice_209, -1);  slice_209 = None
        getitem_67 = min_34[1];  min_34 = None
        index_383 = torch.ops.aten.index.Tensor(arg209_1, [getitem_67]);  arg209_1 = None
        gt_33 = torch.ops.aten.gt.Scalar(getitem_67, 0);  getitem_67 = None
        slice_210 = torch.ops.aten.slice.Tensor(sqrt, 1, 68, 70)
        min_35 = torch.ops.aten.min.dim(slice_210, -1);  slice_210 = None
        getitem_69 = min_35[1];  min_35 = None
        index_384 = torch.ops.aten.index.Tensor(arg210_1, [getitem_69]);  arg210_1 = None
        gt_34 = torch.ops.aten.gt.Scalar(getitem_69, 0);  getitem_69 = None
        slice_211 = torch.ops.aten.slice.Tensor(sqrt, 1, 70, 72)
        min_36 = torch.ops.aten.min.dim(slice_211, -1);  slice_211 = None
        getitem_71 = min_36[1];  min_36 = None
        index_385 = torch.ops.aten.index.Tensor(arg211_1, [getitem_71]);  arg211_1 = None
        gt_35 = torch.ops.aten.gt.Scalar(getitem_71, 0);  getitem_71 = None
        slice_212 = torch.ops.aten.slice.Tensor(sqrt, 1, 72, 74)
        min_37 = torch.ops.aten.min.dim(slice_212, -1);  slice_212 = None
        getitem_73 = min_37[1];  min_37 = None
        index_386 = torch.ops.aten.index.Tensor(arg212_1, [getitem_73]);  arg212_1 = None
        gt_36 = torch.ops.aten.gt.Scalar(getitem_73, 0);  getitem_73 = None
        slice_213 = torch.ops.aten.slice.Tensor(sqrt, 1, 74, 76)
        min_38 = torch.ops.aten.min.dim(slice_213, -1);  slice_213 = None
        getitem_75 = min_38[1];  min_38 = None
        index_387 = torch.ops.aten.index.Tensor(arg213_1, [getitem_75]);  arg213_1 = None
        gt_37 = torch.ops.aten.gt.Scalar(getitem_75, 0);  getitem_75 = None
        slice_214 = torch.ops.aten.slice.Tensor(sqrt, 1, 76, 78)
        min_39 = torch.ops.aten.min.dim(slice_214, -1);  slice_214 = None
        getitem_77 = min_39[1];  min_39 = None
        index_388 = torch.ops.aten.index.Tensor(arg214_1, [getitem_77]);  arg214_1 = None
        gt_38 = torch.ops.aten.gt.Scalar(getitem_77, 0);  getitem_77 = None
        slice_215 = torch.ops.aten.slice.Tensor(sqrt, 1, 78, 80)
        min_40 = torch.ops.aten.min.dim(slice_215, -1);  slice_215 = None
        getitem_79 = min_40[1];  min_40 = None
        index_389 = torch.ops.aten.index.Tensor(arg215_1, [getitem_79]);  arg215_1 = None
        gt_39 = torch.ops.aten.gt.Scalar(getitem_79, 0);  getitem_79 = None
        slice_216 = torch.ops.aten.slice.Tensor(sqrt, 1, 80, 82)
        min_41 = torch.ops.aten.min.dim(slice_216, -1);  slice_216 = None
        getitem_81 = min_41[1];  min_41 = None
        index_390 = torch.ops.aten.index.Tensor(arg216_1, [getitem_81]);  arg216_1 = None
        gt_40 = torch.ops.aten.gt.Scalar(getitem_81, 0);  getitem_81 = None
        slice_217 = torch.ops.aten.slice.Tensor(sqrt, 1, 82, 84)
        min_42 = torch.ops.aten.min.dim(slice_217, -1);  slice_217 = None
        getitem_83 = min_42[1];  min_42 = None
        index_391 = torch.ops.aten.index.Tensor(arg217_1, [getitem_83]);  arg217_1 = None
        gt_41 = torch.ops.aten.gt.Scalar(getitem_83, 0);  getitem_83 = None
        slice_218 = torch.ops.aten.slice.Tensor(sqrt, 1, 84, 86)
        min_43 = torch.ops.aten.min.dim(slice_218, -1);  slice_218 = None
        getitem_85 = min_43[1];  min_43 = None
        index_392 = torch.ops.aten.index.Tensor(arg218_1, [getitem_85]);  arg218_1 = None
        gt_42 = torch.ops.aten.gt.Scalar(getitem_85, 0);  getitem_85 = None
        slice_219 = torch.ops.aten.slice.Tensor(sqrt, 1, 86, 88)
        min_44 = torch.ops.aten.min.dim(slice_219, -1);  slice_219 = None
        getitem_87 = min_44[1];  min_44 = None
        index_393 = torch.ops.aten.index.Tensor(arg219_1, [getitem_87]);  arg219_1 = None
        gt_43 = torch.ops.aten.gt.Scalar(getitem_87, 0);  getitem_87 = None
        slice_220 = torch.ops.aten.slice.Tensor(sqrt, 1, 88, 90)
        min_45 = torch.ops.aten.min.dim(slice_220, -1);  slice_220 = None
        getitem_89 = min_45[1];  min_45 = None
        index_394 = torch.ops.aten.index.Tensor(arg220_1, [getitem_89]);  arg220_1 = None
        gt_44 = torch.ops.aten.gt.Scalar(getitem_89, 0);  getitem_89 = None
        slice_221 = torch.ops.aten.slice.Tensor(sqrt, 1, 90, 92)
        min_46 = torch.ops.aten.min.dim(slice_221, -1);  slice_221 = None
        getitem_91 = min_46[1];  min_46 = None
        index_395 = torch.ops.aten.index.Tensor(arg221_1, [getitem_91]);  arg221_1 = None
        gt_45 = torch.ops.aten.gt.Scalar(getitem_91, 0);  getitem_91 = None
        slice_222 = torch.ops.aten.slice.Tensor(sqrt, 1, 92, 94)
        min_47 = torch.ops.aten.min.dim(slice_222, -1);  slice_222 = None
        getitem_93 = min_47[1];  min_47 = None
        index_396 = torch.ops.aten.index.Tensor(arg222_1, [getitem_93]);  arg222_1 = None
        gt_46 = torch.ops.aten.gt.Scalar(getitem_93, 0);  getitem_93 = None
        slice_223 = torch.ops.aten.slice.Tensor(sqrt, 1, 94, 96)
        min_48 = torch.ops.aten.min.dim(slice_223, -1);  slice_223 = None
        getitem_95 = min_48[1];  min_48 = None
        index_397 = torch.ops.aten.index.Tensor(arg223_1, [getitem_95]);  arg223_1 = None
        gt_47 = torch.ops.aten.gt.Scalar(getitem_95, 0);  getitem_95 = None
        slice_224 = torch.ops.aten.slice.Tensor(sqrt, 1, 96, 98)
        min_49 = torch.ops.aten.min.dim(slice_224, -1);  slice_224 = None
        getitem_97 = min_49[1];  min_49 = None
        index_398 = torch.ops.aten.index.Tensor(arg224_1, [getitem_97]);  arg224_1 = None
        gt_48 = torch.ops.aten.gt.Scalar(getitem_97, 0);  getitem_97 = None
        slice_225 = torch.ops.aten.slice.Tensor(sqrt, 1, 98, 100)
        min_50 = torch.ops.aten.min.dim(slice_225, -1);  slice_225 = None
        getitem_99 = min_50[1];  min_50 = None
        index_399 = torch.ops.aten.index.Tensor(arg225_1, [getitem_99]);  arg225_1 = None
        gt_49 = torch.ops.aten.gt.Scalar(getitem_99, 0);  getitem_99 = None
        slice_226 = torch.ops.aten.slice.Tensor(sqrt, 1, 100, 102)
        min_51 = torch.ops.aten.min.dim(slice_226, -1);  slice_226 = None
        getitem_101 = min_51[1];  min_51 = None
        index_400 = torch.ops.aten.index.Tensor(arg226_1, [getitem_101]);  arg226_1 = None
        gt_50 = torch.ops.aten.gt.Scalar(getitem_101, 0);  getitem_101 = None
        slice_227 = torch.ops.aten.slice.Tensor(sqrt, 1, 102, 104)
        min_52 = torch.ops.aten.min.dim(slice_227, -1);  slice_227 = None
        getitem_103 = min_52[1];  min_52 = None
        index_401 = torch.ops.aten.index.Tensor(arg227_1, [getitem_103]);  arg227_1 = None
        gt_51 = torch.ops.aten.gt.Scalar(getitem_103, 0);  getitem_103 = None
        slice_228 = torch.ops.aten.slice.Tensor(sqrt, 1, 104, 106)
        min_53 = torch.ops.aten.min.dim(slice_228, -1);  slice_228 = None
        getitem_105 = min_53[1];  min_53 = None
        index_402 = torch.ops.aten.index.Tensor(arg228_1, [getitem_105]);  arg228_1 = None
        gt_52 = torch.ops.aten.gt.Scalar(getitem_105, 0);  getitem_105 = None
        slice_229 = torch.ops.aten.slice.Tensor(sqrt, 1, 106, 108)
        min_54 = torch.ops.aten.min.dim(slice_229, -1);  slice_229 = None
        getitem_107 = min_54[1];  min_54 = None
        index_403 = torch.ops.aten.index.Tensor(arg229_1, [getitem_107]);  arg229_1 = None
        gt_53 = torch.ops.aten.gt.Scalar(getitem_107, 0);  getitem_107 = None
        slice_230 = torch.ops.aten.slice.Tensor(sqrt, 1, 108, 110)
        min_55 = torch.ops.aten.min.dim(slice_230, -1);  slice_230 = None
        getitem_109 = min_55[1];  min_55 = None
        index_404 = torch.ops.aten.index.Tensor(arg230_1, [getitem_109]);  arg230_1 = None
        gt_54 = torch.ops.aten.gt.Scalar(getitem_109, 0);  getitem_109 = None
        slice_231 = torch.ops.aten.slice.Tensor(sqrt, 1, 110, 112)
        min_56 = torch.ops.aten.min.dim(slice_231, -1);  slice_231 = None
        getitem_111 = min_56[1];  min_56 = None
        index_405 = torch.ops.aten.index.Tensor(arg231_1, [getitem_111]);  arg231_1 = None
        gt_55 = torch.ops.aten.gt.Scalar(getitem_111, 0);  getitem_111 = None
        slice_232 = torch.ops.aten.slice.Tensor(sqrt, 1, 112, 114)
        min_57 = torch.ops.aten.min.dim(slice_232, -1);  slice_232 = None
        getitem_113 = min_57[1];  min_57 = None
        index_406 = torch.ops.aten.index.Tensor(arg232_1, [getitem_113]);  arg232_1 = None
        gt_56 = torch.ops.aten.gt.Scalar(getitem_113, 0);  getitem_113 = None
        slice_233 = torch.ops.aten.slice.Tensor(sqrt, 1, 114, 116)
        min_58 = torch.ops.aten.min.dim(slice_233, -1);  slice_233 = None
        getitem_115 = min_58[1];  min_58 = None
        index_407 = torch.ops.aten.index.Tensor(arg233_1, [getitem_115]);  arg233_1 = None
        gt_57 = torch.ops.aten.gt.Scalar(getitem_115, 0);  getitem_115 = None
        slice_234 = torch.ops.aten.slice.Tensor(sqrt, 1, 116, 118)
        min_59 = torch.ops.aten.min.dim(slice_234, -1);  slice_234 = None
        getitem_117 = min_59[1];  min_59 = None
        index_408 = torch.ops.aten.index.Tensor(arg234_1, [getitem_117]);  arg234_1 = None
        gt_58 = torch.ops.aten.gt.Scalar(getitem_117, 0);  getitem_117 = None
        slice_235 = torch.ops.aten.slice.Tensor(sqrt, 1, 118, 120)
        min_60 = torch.ops.aten.min.dim(slice_235, -1);  slice_235 = None
        getitem_119 = min_60[1];  min_60 = None
        index_409 = torch.ops.aten.index.Tensor(arg235_1, [getitem_119]);  arg235_1 = None
        gt_59 = torch.ops.aten.gt.Scalar(getitem_119, 0);  getitem_119 = None
        slice_236 = torch.ops.aten.slice.Tensor(sqrt, 1, 120, 122)
        min_61 = torch.ops.aten.min.dim(slice_236, -1);  slice_236 = None
        getitem_121 = min_61[1];  min_61 = None
        index_410 = torch.ops.aten.index.Tensor(arg236_1, [getitem_121]);  arg236_1 = None
        gt_60 = torch.ops.aten.gt.Scalar(getitem_121, 0);  getitem_121 = None
        slice_237 = torch.ops.aten.slice.Tensor(sqrt, 1, 122, 124)
        min_62 = torch.ops.aten.min.dim(slice_237, -1);  slice_237 = None
        getitem_123 = min_62[1];  min_62 = None
        index_411 = torch.ops.aten.index.Tensor(arg237_1, [getitem_123]);  arg237_1 = None
        gt_61 = torch.ops.aten.gt.Scalar(getitem_123, 0);  getitem_123 = None
        slice_238 = torch.ops.aten.slice.Tensor(sqrt, 1, 124, 126)
        min_63 = torch.ops.aten.min.dim(slice_238, -1);  slice_238 = None
        getitem_125 = min_63[1];  min_63 = None
        index_412 = torch.ops.aten.index.Tensor(arg238_1, [getitem_125]);  arg238_1 = None
        gt_62 = torch.ops.aten.gt.Scalar(getitem_125, 0);  getitem_125 = None
        slice_239 = torch.ops.aten.slice.Tensor(sqrt, 1, 126, 128)
        min_64 = torch.ops.aten.min.dim(slice_239, -1);  slice_239 = None
        getitem_127 = min_64[1];  min_64 = None
        index_413 = torch.ops.aten.index.Tensor(arg239_1, [getitem_127]);  arg239_1 = None
        gt_63 = torch.ops.aten.gt.Scalar(getitem_127, 0);  getitem_127 = None
        slice_240 = torch.ops.aten.slice.Tensor(sqrt, 1, 128, 130)
        min_65 = torch.ops.aten.min.dim(slice_240, -1);  slice_240 = None
        getitem_129 = min_65[1];  min_65 = None
        index_414 = torch.ops.aten.index.Tensor(arg240_1, [getitem_129]);  arg240_1 = None
        gt_64 = torch.ops.aten.gt.Scalar(getitem_129, 0);  getitem_129 = None
        slice_241 = torch.ops.aten.slice.Tensor(sqrt, 1, 130, 132)
        min_66 = torch.ops.aten.min.dim(slice_241, -1);  slice_241 = None
        getitem_131 = min_66[1];  min_66 = None
        index_415 = torch.ops.aten.index.Tensor(arg241_1, [getitem_131]);  arg241_1 = None
        gt_65 = torch.ops.aten.gt.Scalar(getitem_131, 0);  getitem_131 = None
        slice_242 = torch.ops.aten.slice.Tensor(sqrt, 1, 132, 134)
        min_67 = torch.ops.aten.min.dim(slice_242, -1);  slice_242 = None
        getitem_133 = min_67[1];  min_67 = None
        index_416 = torch.ops.aten.index.Tensor(arg242_1, [getitem_133]);  arg242_1 = None
        gt_66 = torch.ops.aten.gt.Scalar(getitem_133, 0);  getitem_133 = None
        slice_243 = torch.ops.aten.slice.Tensor(sqrt, 1, 134, 136)
        min_68 = torch.ops.aten.min.dim(slice_243, -1);  slice_243 = None
        getitem_135 = min_68[1];  min_68 = None
        index_417 = torch.ops.aten.index.Tensor(arg243_1, [getitem_135]);  arg243_1 = None
        gt_67 = torch.ops.aten.gt.Scalar(getitem_135, 0);  getitem_135 = None
        slice_244 = torch.ops.aten.slice.Tensor(sqrt, 1, 136, 138)
        min_69 = torch.ops.aten.min.dim(slice_244, -1);  slice_244 = None
        getitem_137 = min_69[1];  min_69 = None
        index_418 = torch.ops.aten.index.Tensor(arg244_1, [getitem_137]);  arg244_1 = None
        gt_68 = torch.ops.aten.gt.Scalar(getitem_137, 0);  getitem_137 = None
        slice_245 = torch.ops.aten.slice.Tensor(sqrt, 1, 138, 140)
        min_70 = torch.ops.aten.min.dim(slice_245, -1);  slice_245 = None
        getitem_139 = min_70[1];  min_70 = None
        index_419 = torch.ops.aten.index.Tensor(arg245_1, [getitem_139]);  arg245_1 = None
        gt_69 = torch.ops.aten.gt.Scalar(getitem_139, 0);  getitem_139 = None
        slice_246 = torch.ops.aten.slice.Tensor(sqrt, 1, 140, 142)
        min_71 = torch.ops.aten.min.dim(slice_246, -1);  slice_246 = None
        getitem_141 = min_71[1];  min_71 = None
        index_420 = torch.ops.aten.index.Tensor(arg246_1, [getitem_141]);  arg246_1 = None
        gt_70 = torch.ops.aten.gt.Scalar(getitem_141, 0);  getitem_141 = None
        slice_247 = torch.ops.aten.slice.Tensor(sqrt, 1, 142, 144)
        min_72 = torch.ops.aten.min.dim(slice_247, -1);  slice_247 = None
        getitem_143 = min_72[1];  min_72 = None
        index_421 = torch.ops.aten.index.Tensor(arg247_1, [getitem_143]);  arg247_1 = None
        gt_71 = torch.ops.aten.gt.Scalar(getitem_143, 0);  getitem_143 = None
        slice_248 = torch.ops.aten.slice.Tensor(sqrt, 1, 144, 146)
        min_73 = torch.ops.aten.min.dim(slice_248, -1);  slice_248 = None
        getitem_145 = min_73[1];  min_73 = None
        index_422 = torch.ops.aten.index.Tensor(arg248_1, [getitem_145]);  arg248_1 = None
        gt_72 = torch.ops.aten.gt.Scalar(getitem_145, 0);  getitem_145 = None
        slice_249 = torch.ops.aten.slice.Tensor(sqrt, 1, 146, 148)
        min_74 = torch.ops.aten.min.dim(slice_249, -1);  slice_249 = None
        getitem_147 = min_74[1];  min_74 = None
        index_423 = torch.ops.aten.index.Tensor(arg249_1, [getitem_147]);  arg249_1 = None
        gt_73 = torch.ops.aten.gt.Scalar(getitem_147, 0);  getitem_147 = None
        slice_250 = torch.ops.aten.slice.Tensor(sqrt, 1, 148, 150)
        min_75 = torch.ops.aten.min.dim(slice_250, -1);  slice_250 = None
        getitem_149 = min_75[1];  min_75 = None
        index_424 = torch.ops.aten.index.Tensor(arg250_1, [getitem_149]);  arg250_1 = None
        gt_74 = torch.ops.aten.gt.Scalar(getitem_149, 0);  getitem_149 = None
        slice_251 = torch.ops.aten.slice.Tensor(sqrt, 1, 150, 152)
        min_76 = torch.ops.aten.min.dim(slice_251, -1);  slice_251 = None
        getitem_151 = min_76[1];  min_76 = None
        index_425 = torch.ops.aten.index.Tensor(arg251_1, [getitem_151]);  arg251_1 = None
        gt_75 = torch.ops.aten.gt.Scalar(getitem_151, 0);  getitem_151 = None
        slice_252 = torch.ops.aten.slice.Tensor(sqrt, 1, 152, 154)
        min_77 = torch.ops.aten.min.dim(slice_252, -1);  slice_252 = None
        getitem_153 = min_77[1];  min_77 = None
        index_426 = torch.ops.aten.index.Tensor(arg252_1, [getitem_153]);  arg252_1 = None
        gt_76 = torch.ops.aten.gt.Scalar(getitem_153, 0);  getitem_153 = None
        slice_253 = torch.ops.aten.slice.Tensor(sqrt, 1, 154, 156)
        min_78 = torch.ops.aten.min.dim(slice_253, -1);  slice_253 = None
        getitem_155 = min_78[1];  min_78 = None
        index_427 = torch.ops.aten.index.Tensor(arg253_1, [getitem_155]);  arg253_1 = None
        gt_77 = torch.ops.aten.gt.Scalar(getitem_155, 0);  getitem_155 = None
        slice_254 = torch.ops.aten.slice.Tensor(sqrt, 1, 156, 158)
        min_79 = torch.ops.aten.min.dim(slice_254, -1);  slice_254 = None
        getitem_157 = min_79[1];  min_79 = None
        index_428 = torch.ops.aten.index.Tensor(arg254_1, [getitem_157]);  arg254_1 = None
        gt_78 = torch.ops.aten.gt.Scalar(getitem_157, 0);  getitem_157 = None
        slice_255 = torch.ops.aten.slice.Tensor(sqrt, 1, 158, 160)
        min_80 = torch.ops.aten.min.dim(slice_255, -1);  slice_255 = None
        getitem_159 = min_80[1];  min_80 = None
        index_429 = torch.ops.aten.index.Tensor(arg255_1, [getitem_159]);  arg255_1 = None
        gt_79 = torch.ops.aten.gt.Scalar(getitem_159, 0);  getitem_159 = None
        slice_256 = torch.ops.aten.slice.Tensor(sqrt, 1, 160, 162)
        min_81 = torch.ops.aten.min.dim(slice_256, -1);  slice_256 = None
        getitem_161 = min_81[1];  min_81 = None
        index_430 = torch.ops.aten.index.Tensor(arg256_1, [getitem_161]);  arg256_1 = None
        gt_80 = torch.ops.aten.gt.Scalar(getitem_161, 0);  getitem_161 = None
        slice_257 = torch.ops.aten.slice.Tensor(sqrt, 1, 162, 164)
        min_82 = torch.ops.aten.min.dim(slice_257, -1);  slice_257 = None
        getitem_163 = min_82[1];  min_82 = None
        index_431 = torch.ops.aten.index.Tensor(arg257_1, [getitem_163]);  arg257_1 = None
        gt_81 = torch.ops.aten.gt.Scalar(getitem_163, 0);  getitem_163 = None
        slice_258 = torch.ops.aten.slice.Tensor(sqrt, 1, 164, 166)
        min_83 = torch.ops.aten.min.dim(slice_258, -1);  slice_258 = None
        getitem_165 = min_83[1];  min_83 = None
        index_432 = torch.ops.aten.index.Tensor(arg258_1, [getitem_165]);  arg258_1 = None
        gt_82 = torch.ops.aten.gt.Scalar(getitem_165, 0);  getitem_165 = None
        slice_259 = torch.ops.aten.slice.Tensor(sqrt, 1, 166, 168)
        min_84 = torch.ops.aten.min.dim(slice_259, -1);  slice_259 = None
        getitem_167 = min_84[1];  min_84 = None
        index_433 = torch.ops.aten.index.Tensor(arg259_1, [getitem_167]);  arg259_1 = None
        gt_83 = torch.ops.aten.gt.Scalar(getitem_167, 0);  getitem_167 = None
        slice_260 = torch.ops.aten.slice.Tensor(sqrt, 1, 168, 170)
        min_85 = torch.ops.aten.min.dim(slice_260, -1);  slice_260 = None
        getitem_169 = min_85[1];  min_85 = None
        index_434 = torch.ops.aten.index.Tensor(arg260_1, [getitem_169]);  arg260_1 = None
        gt_84 = torch.ops.aten.gt.Scalar(getitem_169, 0);  getitem_169 = None
        slice_261 = torch.ops.aten.slice.Tensor(sqrt, 1, 170, 172)
        min_86 = torch.ops.aten.min.dim(slice_261, -1);  slice_261 = None
        getitem_171 = min_86[1];  min_86 = None
        index_435 = torch.ops.aten.index.Tensor(arg261_1, [getitem_171]);  arg261_1 = None
        gt_85 = torch.ops.aten.gt.Scalar(getitem_171, 0);  getitem_171 = None
        slice_262 = torch.ops.aten.slice.Tensor(sqrt, 1, 172, 174)
        min_87 = torch.ops.aten.min.dim(slice_262, -1);  slice_262 = None
        getitem_173 = min_87[1];  min_87 = None
        index_436 = torch.ops.aten.index.Tensor(arg262_1, [getitem_173]);  arg262_1 = None
        gt_86 = torch.ops.aten.gt.Scalar(getitem_173, 0);  getitem_173 = None
        slice_263 = torch.ops.aten.slice.Tensor(sqrt, 1, 174, 176)
        min_88 = torch.ops.aten.min.dim(slice_263, -1);  slice_263 = None
        getitem_175 = min_88[1];  min_88 = None
        index_437 = torch.ops.aten.index.Tensor(arg263_1, [getitem_175]);  arg263_1 = None
        gt_87 = torch.ops.aten.gt.Scalar(getitem_175, 0);  getitem_175 = None
        slice_264 = torch.ops.aten.slice.Tensor(sqrt, 1, 176, 178)
        min_89 = torch.ops.aten.min.dim(slice_264, -1);  slice_264 = None
        getitem_177 = min_89[1];  min_89 = None
        index_438 = torch.ops.aten.index.Tensor(arg264_1, [getitem_177]);  arg264_1 = None
        gt_88 = torch.ops.aten.gt.Scalar(getitem_177, 0);  getitem_177 = None
        slice_265 = torch.ops.aten.slice.Tensor(sqrt, 1, 178, 180)
        min_90 = torch.ops.aten.min.dim(slice_265, -1);  slice_265 = None
        getitem_179 = min_90[1];  min_90 = None
        index_439 = torch.ops.aten.index.Tensor(arg265_1, [getitem_179]);  arg265_1 = None
        gt_89 = torch.ops.aten.gt.Scalar(getitem_179, 0);  getitem_179 = None
        slice_266 = torch.ops.aten.slice.Tensor(sqrt, 1, 180, 182)
        min_91 = torch.ops.aten.min.dim(slice_266, -1);  slice_266 = None
        getitem_181 = min_91[1];  min_91 = None
        index_440 = torch.ops.aten.index.Tensor(arg266_1, [getitem_181]);  arg266_1 = None
        gt_90 = torch.ops.aten.gt.Scalar(getitem_181, 0);  getitem_181 = None
        slice_267 = torch.ops.aten.slice.Tensor(sqrt, 1, 182, 184)
        min_92 = torch.ops.aten.min.dim(slice_267, -1);  slice_267 = None
        getitem_183 = min_92[1];  min_92 = None
        index_441 = torch.ops.aten.index.Tensor(arg267_1, [getitem_183]);  arg267_1 = None
        gt_91 = torch.ops.aten.gt.Scalar(getitem_183, 0);  getitem_183 = None
        slice_268 = torch.ops.aten.slice.Tensor(sqrt, 1, 184, 186)
        min_93 = torch.ops.aten.min.dim(slice_268, -1);  slice_268 = None
        getitem_185 = min_93[1];  min_93 = None
        index_442 = torch.ops.aten.index.Tensor(arg268_1, [getitem_185]);  arg268_1 = None
        gt_92 = torch.ops.aten.gt.Scalar(getitem_185, 0);  getitem_185 = None
        slice_269 = torch.ops.aten.slice.Tensor(sqrt, 1, 186, 188)
        min_94 = torch.ops.aten.min.dim(slice_269, -1);  slice_269 = None
        getitem_187 = min_94[1];  min_94 = None
        index_443 = torch.ops.aten.index.Tensor(arg269_1, [getitem_187]);  arg269_1 = None
        gt_93 = torch.ops.aten.gt.Scalar(getitem_187, 0);  getitem_187 = None
        slice_270 = torch.ops.aten.slice.Tensor(sqrt, 1, 188, 190)
        min_95 = torch.ops.aten.min.dim(slice_270, -1);  slice_270 = None
        getitem_189 = min_95[1];  min_95 = None
        index_444 = torch.ops.aten.index.Tensor(arg270_1, [getitem_189]);  arg270_1 = None
        gt_94 = torch.ops.aten.gt.Scalar(getitem_189, 0);  getitem_189 = None
        slice_271 = torch.ops.aten.slice.Tensor(sqrt, 1, 190, 192)
        min_96 = torch.ops.aten.min.dim(slice_271, -1);  slice_271 = None
        getitem_191 = min_96[1];  min_96 = None
        index_445 = torch.ops.aten.index.Tensor(arg271_1, [getitem_191]);  arg271_1 = None
        gt_95 = torch.ops.aten.gt.Scalar(getitem_191, 0);  getitem_191 = None
        slice_272 = torch.ops.aten.slice.Tensor(sqrt, 1, 192, 194)
        min_97 = torch.ops.aten.min.dim(slice_272, -1);  slice_272 = None
        getitem_193 = min_97[1];  min_97 = None
        index_446 = torch.ops.aten.index.Tensor(arg272_1, [getitem_193]);  arg272_1 = None
        gt_96 = torch.ops.aten.gt.Scalar(getitem_193, 0);  getitem_193 = None
        slice_273 = torch.ops.aten.slice.Tensor(sqrt, 1, 194, 196)
        min_98 = torch.ops.aten.min.dim(slice_273, -1);  slice_273 = None
        getitem_195 = min_98[1];  min_98 = None
        index_447 = torch.ops.aten.index.Tensor(arg273_1, [getitem_195]);  arg273_1 = None
        gt_97 = torch.ops.aten.gt.Scalar(getitem_195, 0);  getitem_195 = None
        slice_274 = torch.ops.aten.slice.Tensor(sqrt, 1, 196, 198)
        min_99 = torch.ops.aten.min.dim(slice_274, -1);  slice_274 = None
        getitem_197 = min_99[1];  min_99 = None
        index_448 = torch.ops.aten.index.Tensor(arg274_1, [getitem_197]);  arg274_1 = None
        gt_98 = torch.ops.aten.gt.Scalar(getitem_197, 0);  getitem_197 = None
        slice_275 = torch.ops.aten.slice.Tensor(sqrt, 1, 198, 200)
        min_100 = torch.ops.aten.min.dim(slice_275, -1);  slice_275 = None
        getitem_199 = min_100[1];  min_100 = None
        index_449 = torch.ops.aten.index.Tensor(arg275_1, [getitem_199]);  arg275_1 = None
        gt_99 = torch.ops.aten.gt.Scalar(getitem_199, 0);  getitem_199 = None
        slice_276 = torch.ops.aten.slice.Tensor(sqrt, 1, 200, 202)
        min_101 = torch.ops.aten.min.dim(slice_276, -1);  slice_276 = None
        getitem_201 = min_101[1];  min_101 = None
        index_450 = torch.ops.aten.index.Tensor(arg276_1, [getitem_201]);  arg276_1 = None
        gt_100 = torch.ops.aten.gt.Scalar(getitem_201, 0);  getitem_201 = None
        slice_277 = torch.ops.aten.slice.Tensor(sqrt, 1, 202, 204)
        min_102 = torch.ops.aten.min.dim(slice_277, -1);  slice_277 = None
        getitem_203 = min_102[1];  min_102 = None
        index_451 = torch.ops.aten.index.Tensor(arg277_1, [getitem_203]);  arg277_1 = None
        gt_101 = torch.ops.aten.gt.Scalar(getitem_203, 0);  getitem_203 = None
        slice_278 = torch.ops.aten.slice.Tensor(sqrt, 1, 204, 206)
        min_103 = torch.ops.aten.min.dim(slice_278, -1);  slice_278 = None
        getitem_205 = min_103[1];  min_103 = None
        index_452 = torch.ops.aten.index.Tensor(arg278_1, [getitem_205]);  arg278_1 = None
        gt_102 = torch.ops.aten.gt.Scalar(getitem_205, 0);  getitem_205 = None
        slice_279 = torch.ops.aten.slice.Tensor(sqrt, 1, 206, 208)
        min_104 = torch.ops.aten.min.dim(slice_279, -1);  slice_279 = None
        getitem_207 = min_104[1];  min_104 = None
        index_453 = torch.ops.aten.index.Tensor(arg279_1, [getitem_207]);  arg279_1 = None
        gt_103 = torch.ops.aten.gt.Scalar(getitem_207, 0);  getitem_207 = None
        slice_280 = torch.ops.aten.slice.Tensor(sqrt, 1, 208, 210)
        min_105 = torch.ops.aten.min.dim(slice_280, -1);  slice_280 = None
        getitem_209 = min_105[1];  min_105 = None
        index_454 = torch.ops.aten.index.Tensor(arg280_1, [getitem_209]);  arg280_1 = None
        gt_104 = torch.ops.aten.gt.Scalar(getitem_209, 0);  getitem_209 = None
        slice_281 = torch.ops.aten.slice.Tensor(sqrt, 1, 210, 212)
        min_106 = torch.ops.aten.min.dim(slice_281, -1);  slice_281 = None
        getitem_211 = min_106[1];  min_106 = None
        index_455 = torch.ops.aten.index.Tensor(arg281_1, [getitem_211]);  arg281_1 = None
        gt_105 = torch.ops.aten.gt.Scalar(getitem_211, 0);  getitem_211 = None
        slice_282 = torch.ops.aten.slice.Tensor(sqrt, 1, 212, 214)
        min_107 = torch.ops.aten.min.dim(slice_282, -1);  slice_282 = None
        getitem_213 = min_107[1];  min_107 = None
        index_456 = torch.ops.aten.index.Tensor(arg282_1, [getitem_213]);  arg282_1 = None
        gt_106 = torch.ops.aten.gt.Scalar(getitem_213, 0);  getitem_213 = None
        slice_283 = torch.ops.aten.slice.Tensor(sqrt, 1, 214, 216)
        min_108 = torch.ops.aten.min.dim(slice_283, -1);  slice_283 = None
        getitem_215 = min_108[1];  min_108 = None
        index_457 = torch.ops.aten.index.Tensor(arg283_1, [getitem_215]);  arg283_1 = None
        gt_107 = torch.ops.aten.gt.Scalar(getitem_215, 0);  getitem_215 = None
        slice_284 = torch.ops.aten.slice.Tensor(sqrt, 1, 216, 218)
        min_109 = torch.ops.aten.min.dim(slice_284, -1);  slice_284 = None
        getitem_217 = min_109[1];  min_109 = None
        index_458 = torch.ops.aten.index.Tensor(arg284_1, [getitem_217]);  arg284_1 = None
        gt_108 = torch.ops.aten.gt.Scalar(getitem_217, 0);  getitem_217 = None
        slice_285 = torch.ops.aten.slice.Tensor(sqrt, 1, 218, 220)
        min_110 = torch.ops.aten.min.dim(slice_285, -1);  slice_285 = None
        getitem_219 = min_110[1];  min_110 = None
        index_459 = torch.ops.aten.index.Tensor(arg285_1, [getitem_219]);  arg285_1 = None
        gt_109 = torch.ops.aten.gt.Scalar(getitem_219, 0);  getitem_219 = None
        slice_286 = torch.ops.aten.slice.Tensor(sqrt, 1, 220, 222)
        min_111 = torch.ops.aten.min.dim(slice_286, -1);  slice_286 = None
        getitem_221 = min_111[1];  min_111 = None
        index_460 = torch.ops.aten.index.Tensor(arg286_1, [getitem_221]);  arg286_1 = None
        gt_110 = torch.ops.aten.gt.Scalar(getitem_221, 0);  getitem_221 = None
        slice_287 = torch.ops.aten.slice.Tensor(sqrt, 1, 222, 224)
        min_112 = torch.ops.aten.min.dim(slice_287, -1);  slice_287 = None
        getitem_223 = min_112[1];  min_112 = None
        index_461 = torch.ops.aten.index.Tensor(arg287_1, [getitem_223]);  arg287_1 = None
        gt_111 = torch.ops.aten.gt.Scalar(getitem_223, 0);  getitem_223 = None
        slice_288 = torch.ops.aten.slice.Tensor(sqrt, 1, 224, 226)
        min_113 = torch.ops.aten.min.dim(slice_288, -1);  slice_288 = None
        getitem_225 = min_113[1];  min_113 = None
        index_462 = torch.ops.aten.index.Tensor(arg288_1, [getitem_225]);  arg288_1 = None
        gt_112 = torch.ops.aten.gt.Scalar(getitem_225, 0);  getitem_225 = None
        slice_289 = torch.ops.aten.slice.Tensor(sqrt, 1, 226, 228)
        min_114 = torch.ops.aten.min.dim(slice_289, -1);  slice_289 = None
        getitem_227 = min_114[1];  min_114 = None
        index_463 = torch.ops.aten.index.Tensor(arg289_1, [getitem_227]);  arg289_1 = None
        gt_113 = torch.ops.aten.gt.Scalar(getitem_227, 0);  getitem_227 = None
        slice_290 = torch.ops.aten.slice.Tensor(sqrt, 1, 228, 230)
        min_115 = torch.ops.aten.min.dim(slice_290, -1);  slice_290 = None
        getitem_229 = min_115[1];  min_115 = None
        index_464 = torch.ops.aten.index.Tensor(arg290_1, [getitem_229]);  arg290_1 = None
        gt_114 = torch.ops.aten.gt.Scalar(getitem_229, 0);  getitem_229 = None
        slice_291 = torch.ops.aten.slice.Tensor(sqrt, 1, 230, 232)
        min_116 = torch.ops.aten.min.dim(slice_291, -1);  slice_291 = None
        getitem_231 = min_116[1];  min_116 = None
        index_465 = torch.ops.aten.index.Tensor(arg291_1, [getitem_231]);  arg291_1 = None
        gt_115 = torch.ops.aten.gt.Scalar(getitem_231, 0);  getitem_231 = None
        slice_292 = torch.ops.aten.slice.Tensor(sqrt, 1, 232, 234)
        min_117 = torch.ops.aten.min.dim(slice_292, -1);  slice_292 = None
        getitem_233 = min_117[1];  min_117 = None
        index_466 = torch.ops.aten.index.Tensor(arg292_1, [getitem_233]);  arg292_1 = None
        gt_116 = torch.ops.aten.gt.Scalar(getitem_233, 0);  getitem_233 = None
        slice_293 = torch.ops.aten.slice.Tensor(sqrt, 1, 234, 236)
        min_118 = torch.ops.aten.min.dim(slice_293, -1);  slice_293 = None
        getitem_235 = min_118[1];  min_118 = None
        index_467 = torch.ops.aten.index.Tensor(arg293_1, [getitem_235]);  arg293_1 = None
        gt_117 = torch.ops.aten.gt.Scalar(getitem_235, 0);  getitem_235 = None
        slice_294 = torch.ops.aten.slice.Tensor(sqrt, 1, 236, 238)
        min_119 = torch.ops.aten.min.dim(slice_294, -1);  slice_294 = None
        getitem_237 = min_119[1];  min_119 = None
        index_468 = torch.ops.aten.index.Tensor(arg294_1, [getitem_237]);  arg294_1 = None
        gt_118 = torch.ops.aten.gt.Scalar(getitem_237, 0);  getitem_237 = None
        slice_295 = torch.ops.aten.slice.Tensor(sqrt, 1, 238, 240)
        min_120 = torch.ops.aten.min.dim(slice_295, -1);  slice_295 = None
        getitem_239 = min_120[1];  min_120 = None
        index_469 = torch.ops.aten.index.Tensor(arg295_1, [getitem_239]);  arg295_1 = None
        gt_119 = torch.ops.aten.gt.Scalar(getitem_239, 0);  getitem_239 = None
        slice_296 = torch.ops.aten.slice.Tensor(sqrt, 1, 240, 242)
        min_121 = torch.ops.aten.min.dim(slice_296, -1);  slice_296 = None
        getitem_241 = min_121[1];  min_121 = None
        index_470 = torch.ops.aten.index.Tensor(arg296_1, [getitem_241]);  arg296_1 = None
        gt_120 = torch.ops.aten.gt.Scalar(getitem_241, 0);  getitem_241 = None
        slice_297 = torch.ops.aten.slice.Tensor(sqrt, 1, 242, 244)
        min_122 = torch.ops.aten.min.dim(slice_297, -1);  slice_297 = None
        getitem_243 = min_122[1];  min_122 = None
        index_471 = torch.ops.aten.index.Tensor(arg297_1, [getitem_243]);  arg297_1 = None
        gt_121 = torch.ops.aten.gt.Scalar(getitem_243, 0);  getitem_243 = None
        slice_298 = torch.ops.aten.slice.Tensor(sqrt, 1, 244, 246)
        min_123 = torch.ops.aten.min.dim(slice_298, -1);  slice_298 = None
        getitem_245 = min_123[1];  min_123 = None
        index_472 = torch.ops.aten.index.Tensor(arg298_1, [getitem_245]);  arg298_1 = None
        gt_122 = torch.ops.aten.gt.Scalar(getitem_245, 0);  getitem_245 = None
        slice_299 = torch.ops.aten.slice.Tensor(sqrt, 1, 246, 248)
        min_124 = torch.ops.aten.min.dim(slice_299, -1);  slice_299 = None
        getitem_247 = min_124[1];  min_124 = None
        index_473 = torch.ops.aten.index.Tensor(arg299_1, [getitem_247]);  arg299_1 = None
        gt_123 = torch.ops.aten.gt.Scalar(getitem_247, 0);  getitem_247 = None
        slice_300 = torch.ops.aten.slice.Tensor(sqrt, 1, 248, 250)
        min_125 = torch.ops.aten.min.dim(slice_300, -1);  slice_300 = None
        getitem_249 = min_125[1];  min_125 = None
        index_474 = torch.ops.aten.index.Tensor(arg300_1, [getitem_249]);  arg300_1 = None
        gt_124 = torch.ops.aten.gt.Scalar(getitem_249, 0);  getitem_249 = None
        slice_301 = torch.ops.aten.slice.Tensor(sqrt, 1, 250, 252)
        min_126 = torch.ops.aten.min.dim(slice_301, -1);  slice_301 = None
        getitem_251 = min_126[1];  min_126 = None
        index_475 = torch.ops.aten.index.Tensor(arg301_1, [getitem_251]);  arg301_1 = None
        gt_125 = torch.ops.aten.gt.Scalar(getitem_251, 0);  getitem_251 = None
        slice_302 = torch.ops.aten.slice.Tensor(sqrt, 1, 252, 254)
        min_127 = torch.ops.aten.min.dim(slice_302, -1);  slice_302 = None
        getitem_253 = min_127[1];  min_127 = None
        index_476 = torch.ops.aten.index.Tensor(arg302_1, [getitem_253]);  arg302_1 = None
        gt_126 = torch.ops.aten.gt.Scalar(getitem_253, 0);  getitem_253 = None
        slice_303 = torch.ops.aten.slice.Tensor(sqrt, 1, 254, 256)
        min_128 = torch.ops.aten.min.dim(slice_303, -1);  slice_303 = None
        getitem_255 = min_128[1];  min_128 = None
        index_477 = torch.ops.aten.index.Tensor(arg303_1, [getitem_255]);  arg303_1 = None
        gt_127 = torch.ops.aten.gt.Scalar(getitem_255, 0);  getitem_255 = None
        slice_304 = torch.ops.aten.slice.Tensor(sqrt, 1, 256, 258)
        min_129 = torch.ops.aten.min.dim(slice_304, -1);  slice_304 = None
        getitem_257 = min_129[1];  min_129 = None
        index_478 = torch.ops.aten.index.Tensor(arg304_1, [getitem_257]);  arg304_1 = None
        gt_128 = torch.ops.aten.gt.Scalar(getitem_257, 0);  getitem_257 = None
        slice_305 = torch.ops.aten.slice.Tensor(sqrt, 1, 258, 260)
        min_130 = torch.ops.aten.min.dim(slice_305, -1);  slice_305 = None
        getitem_259 = min_130[1];  min_130 = None
        index_479 = torch.ops.aten.index.Tensor(arg305_1, [getitem_259]);  arg305_1 = None
        gt_129 = torch.ops.aten.gt.Scalar(getitem_259, 0);  getitem_259 = None
        slice_306 = torch.ops.aten.slice.Tensor(sqrt, 1, 260, 262)
        min_131 = torch.ops.aten.min.dim(slice_306, -1);  slice_306 = None
        getitem_261 = min_131[1];  min_131 = None
        index_480 = torch.ops.aten.index.Tensor(arg306_1, [getitem_261]);  arg306_1 = None
        gt_130 = torch.ops.aten.gt.Scalar(getitem_261, 0);  getitem_261 = None
        slice_307 = torch.ops.aten.slice.Tensor(sqrt, 1, 262, 264)
        min_132 = torch.ops.aten.min.dim(slice_307, -1);  slice_307 = None
        getitem_263 = min_132[1];  min_132 = None
        index_481 = torch.ops.aten.index.Tensor(arg307_1, [getitem_263]);  arg307_1 = None
        gt_131 = torch.ops.aten.gt.Scalar(getitem_263, 0);  getitem_263 = None
        slice_308 = torch.ops.aten.slice.Tensor(sqrt, 1, 264, 266)
        min_133 = torch.ops.aten.min.dim(slice_308, -1);  slice_308 = None
        getitem_265 = min_133[1];  min_133 = None
        index_482 = torch.ops.aten.index.Tensor(arg308_1, [getitem_265]);  arg308_1 = None
        gt_132 = torch.ops.aten.gt.Scalar(getitem_265, 0);  getitem_265 = None
        slice_309 = torch.ops.aten.slice.Tensor(sqrt, 1, 266, 268)
        min_134 = torch.ops.aten.min.dim(slice_309, -1);  slice_309 = None
        getitem_267 = min_134[1];  min_134 = None
        index_483 = torch.ops.aten.index.Tensor(arg309_1, [getitem_267]);  arg309_1 = None
        gt_133 = torch.ops.aten.gt.Scalar(getitem_267, 0);  getitem_267 = None
        slice_310 = torch.ops.aten.slice.Tensor(sqrt, 1, 268, 270)
        min_135 = torch.ops.aten.min.dim(slice_310, -1);  slice_310 = None
        getitem_269 = min_135[1];  min_135 = None
        index_484 = torch.ops.aten.index.Tensor(arg310_1, [getitem_269]);  arg310_1 = None
        gt_134 = torch.ops.aten.gt.Scalar(getitem_269, 0);  getitem_269 = None
        slice_311 = torch.ops.aten.slice.Tensor(sqrt, 1, 270, 272)
        min_136 = torch.ops.aten.min.dim(slice_311, -1);  slice_311 = None
        getitem_271 = min_136[1];  min_136 = None
        index_485 = torch.ops.aten.index.Tensor(arg311_1, [getitem_271]);  arg311_1 = None
        gt_135 = torch.ops.aten.gt.Scalar(getitem_271, 0);  getitem_271 = None
        slice_312 = torch.ops.aten.slice.Tensor(sqrt, 1, 272, 274)
        min_137 = torch.ops.aten.min.dim(slice_312, -1);  slice_312 = None
        getitem_273 = min_137[1];  min_137 = None
        index_486 = torch.ops.aten.index.Tensor(arg312_1, [getitem_273]);  arg312_1 = None
        gt_136 = torch.ops.aten.gt.Scalar(getitem_273, 0);  getitem_273 = None
        slice_313 = torch.ops.aten.slice.Tensor(sqrt, 1, 274, 276)
        min_138 = torch.ops.aten.min.dim(slice_313, -1);  slice_313 = None
        getitem_275 = min_138[1];  min_138 = None
        index_487 = torch.ops.aten.index.Tensor(arg313_1, [getitem_275]);  arg313_1 = None
        gt_137 = torch.ops.aten.gt.Scalar(getitem_275, 0);  getitem_275 = None
        slice_314 = torch.ops.aten.slice.Tensor(sqrt, 1, 276, 278)
        min_139 = torch.ops.aten.min.dim(slice_314, -1);  slice_314 = None
        getitem_277 = min_139[1];  min_139 = None
        index_488 = torch.ops.aten.index.Tensor(arg314_1, [getitem_277]);  arg314_1 = None
        gt_138 = torch.ops.aten.gt.Scalar(getitem_277, 0);  getitem_277 = None
        slice_315 = torch.ops.aten.slice.Tensor(sqrt, 1, 278, 280)
        min_140 = torch.ops.aten.min.dim(slice_315, -1);  slice_315 = None
        getitem_279 = min_140[1];  min_140 = None
        index_489 = torch.ops.aten.index.Tensor(arg315_1, [getitem_279]);  arg315_1 = None
        gt_139 = torch.ops.aten.gt.Scalar(getitem_279, 0);  getitem_279 = None
        slice_316 = torch.ops.aten.slice.Tensor(sqrt, 1, 280, 282)
        min_141 = torch.ops.aten.min.dim(slice_316, -1);  slice_316 = None
        getitem_281 = min_141[1];  min_141 = None
        index_490 = torch.ops.aten.index.Tensor(arg316_1, [getitem_281]);  arg316_1 = None
        gt_140 = torch.ops.aten.gt.Scalar(getitem_281, 0);  getitem_281 = None
        slice_317 = torch.ops.aten.slice.Tensor(sqrt, 1, 282, 284)
        min_142 = torch.ops.aten.min.dim(slice_317, -1);  slice_317 = None
        getitem_283 = min_142[1];  min_142 = None
        index_491 = torch.ops.aten.index.Tensor(arg317_1, [getitem_283]);  arg317_1 = None
        gt_141 = torch.ops.aten.gt.Scalar(getitem_283, 0);  getitem_283 = None
        slice_318 = torch.ops.aten.slice.Tensor(sqrt, 1, 284, 286)
        min_143 = torch.ops.aten.min.dim(slice_318, -1);  slice_318 = None
        getitem_285 = min_143[1];  min_143 = None
        index_492 = torch.ops.aten.index.Tensor(arg318_1, [getitem_285]);  arg318_1 = None
        gt_142 = torch.ops.aten.gt.Scalar(getitem_285, 0);  getitem_285 = None
        slice_319 = torch.ops.aten.slice.Tensor(sqrt, 1, 286, 288)
        min_144 = torch.ops.aten.min.dim(slice_319, -1);  slice_319 = None
        getitem_287 = min_144[1];  min_144 = None
        index_493 = torch.ops.aten.index.Tensor(arg319_1, [getitem_287]);  arg319_1 = None
        gt_143 = torch.ops.aten.gt.Scalar(getitem_287, 0);  getitem_287 = None
        slice_320 = torch.ops.aten.slice.Tensor(sqrt, 1, 288, 290)
        min_145 = torch.ops.aten.min.dim(slice_320, -1);  slice_320 = None
        getitem_289 = min_145[1];  min_145 = None
        index_494 = torch.ops.aten.index.Tensor(arg320_1, [getitem_289]);  arg320_1 = None
        gt_144 = torch.ops.aten.gt.Scalar(getitem_289, 0);  getitem_289 = None
        slice_321 = torch.ops.aten.slice.Tensor(sqrt, 1, 290, 292)
        min_146 = torch.ops.aten.min.dim(slice_321, -1);  slice_321 = None
        getitem_291 = min_146[1];  min_146 = None
        index_495 = torch.ops.aten.index.Tensor(arg321_1, [getitem_291]);  arg321_1 = None
        gt_145 = torch.ops.aten.gt.Scalar(getitem_291, 0);  getitem_291 = None
        slice_322 = torch.ops.aten.slice.Tensor(sqrt, 1, 292, 294)
        min_147 = torch.ops.aten.min.dim(slice_322, -1);  slice_322 = None
        getitem_293 = min_147[1];  min_147 = None
        index_496 = torch.ops.aten.index.Tensor(arg322_1, [getitem_293]);  arg322_1 = None
        gt_146 = torch.ops.aten.gt.Scalar(getitem_293, 0);  getitem_293 = None
        slice_323 = torch.ops.aten.slice.Tensor(sqrt, 1, 294, 296)
        min_148 = torch.ops.aten.min.dim(slice_323, -1);  slice_323 = None
        getitem_295 = min_148[1];  min_148 = None
        index_497 = torch.ops.aten.index.Tensor(arg323_1, [getitem_295]);  arg323_1 = None
        gt_147 = torch.ops.aten.gt.Scalar(getitem_295, 0);  getitem_295 = None
        slice_324 = torch.ops.aten.slice.Tensor(sqrt, 1, 296, 298)
        min_149 = torch.ops.aten.min.dim(slice_324, -1);  slice_324 = None
        getitem_297 = min_149[1];  min_149 = None
        index_498 = torch.ops.aten.index.Tensor(arg324_1, [getitem_297]);  arg324_1 = None
        gt_148 = torch.ops.aten.gt.Scalar(getitem_297, 0);  getitem_297 = None
        slice_325 = torch.ops.aten.slice.Tensor(sqrt, 1, 298, 300)
        min_150 = torch.ops.aten.min.dim(slice_325, -1);  slice_325 = None
        getitem_299 = min_150[1];  min_150 = None
        index_499 = torch.ops.aten.index.Tensor(arg325_1, [getitem_299]);  arg325_1 = None
        gt_149 = torch.ops.aten.gt.Scalar(getitem_299, 0);  getitem_299 = None
        slice_326 = torch.ops.aten.slice.Tensor(sqrt, 1, 300, 302)
        min_151 = torch.ops.aten.min.dim(slice_326, -1);  slice_326 = None
        getitem_301 = min_151[1];  min_151 = None
        index_500 = torch.ops.aten.index.Tensor(arg326_1, [getitem_301]);  arg326_1 = None
        gt_150 = torch.ops.aten.gt.Scalar(getitem_301, 0);  getitem_301 = None
        slice_327 = torch.ops.aten.slice.Tensor(sqrt, 1, 302, 304)
        min_152 = torch.ops.aten.min.dim(slice_327, -1);  slice_327 = None
        getitem_303 = min_152[1];  min_152 = None
        index_501 = torch.ops.aten.index.Tensor(arg327_1, [getitem_303]);  arg327_1 = None
        gt_151 = torch.ops.aten.gt.Scalar(getitem_303, 0);  getitem_303 = None
        slice_328 = torch.ops.aten.slice.Tensor(sqrt, 1, 304, 306)
        min_153 = torch.ops.aten.min.dim(slice_328, -1);  slice_328 = None
        getitem_305 = min_153[1];  min_153 = None
        index_502 = torch.ops.aten.index.Tensor(arg328_1, [getitem_305]);  arg328_1 = None
        gt_152 = torch.ops.aten.gt.Scalar(getitem_305, 0);  getitem_305 = None
        slice_329 = torch.ops.aten.slice.Tensor(sqrt, 1, 306, 308)
        min_154 = torch.ops.aten.min.dim(slice_329, -1);  slice_329 = None
        getitem_307 = min_154[1];  min_154 = None
        index_503 = torch.ops.aten.index.Tensor(arg329_1, [getitem_307]);  arg329_1 = None
        gt_153 = torch.ops.aten.gt.Scalar(getitem_307, 0);  getitem_307 = None
        slice_330 = torch.ops.aten.slice.Tensor(sqrt, 1, 308, 310)
        min_155 = torch.ops.aten.min.dim(slice_330, -1);  slice_330 = None
        getitem_309 = min_155[1];  min_155 = None
        index_504 = torch.ops.aten.index.Tensor(arg330_1, [getitem_309]);  arg330_1 = None
        gt_154 = torch.ops.aten.gt.Scalar(getitem_309, 0);  getitem_309 = None
        slice_331 = torch.ops.aten.slice.Tensor(sqrt, 1, 310, 312)
        min_156 = torch.ops.aten.min.dim(slice_331, -1);  slice_331 = None
        getitem_311 = min_156[1];  min_156 = None
        index_505 = torch.ops.aten.index.Tensor(arg331_1, [getitem_311]);  arg331_1 = None
        gt_155 = torch.ops.aten.gt.Scalar(getitem_311, 0);  getitem_311 = None
        slice_332 = torch.ops.aten.slice.Tensor(sqrt, 1, 312, 314)
        min_157 = torch.ops.aten.min.dim(slice_332, -1);  slice_332 = None
        getitem_313 = min_157[1];  min_157 = None
        index_506 = torch.ops.aten.index.Tensor(arg332_1, [getitem_313]);  arg332_1 = None
        gt_156 = torch.ops.aten.gt.Scalar(getitem_313, 0);  getitem_313 = None
        slice_333 = torch.ops.aten.slice.Tensor(sqrt, 1, 314, 316)
        min_158 = torch.ops.aten.min.dim(slice_333, -1);  slice_333 = None
        getitem_315 = min_158[1];  min_158 = None
        index_507 = torch.ops.aten.index.Tensor(arg333_1, [getitem_315]);  arg333_1 = None
        gt_157 = torch.ops.aten.gt.Scalar(getitem_315, 0);  getitem_315 = None
        slice_334 = torch.ops.aten.slice.Tensor(sqrt, 1, 316, 318)
        min_159 = torch.ops.aten.min.dim(slice_334, -1);  slice_334 = None
        getitem_317 = min_159[1];  min_159 = None
        index_508 = torch.ops.aten.index.Tensor(arg334_1, [getitem_317]);  arg334_1 = None
        gt_158 = torch.ops.aten.gt.Scalar(getitem_317, 0);  getitem_317 = None
        slice_335 = torch.ops.aten.slice.Tensor(sqrt, 1, 318, 320)
        min_160 = torch.ops.aten.min.dim(slice_335, -1);  slice_335 = None
        getitem_319 = min_160[1];  min_160 = None
        index_509 = torch.ops.aten.index.Tensor(arg335_1, [getitem_319]);  arg335_1 = None
        gt_159 = torch.ops.aten.gt.Scalar(getitem_319, 0);  getitem_319 = None
        slice_336 = torch.ops.aten.slice.Tensor(sqrt, 1, 320, 322)
        min_161 = torch.ops.aten.min.dim(slice_336, -1);  slice_336 = None
        getitem_321 = min_161[1];  min_161 = None
        index_510 = torch.ops.aten.index.Tensor(arg336_1, [getitem_321]);  arg336_1 = None
        gt_160 = torch.ops.aten.gt.Scalar(getitem_321, 0);  getitem_321 = None
        slice_337 = torch.ops.aten.slice.Tensor(sqrt, 1, 322, 324)
        min_162 = torch.ops.aten.min.dim(slice_337, -1);  slice_337 = None
        getitem_323 = min_162[1];  min_162 = None
        index_511 = torch.ops.aten.index.Tensor(arg337_1, [getitem_323]);  arg337_1 = None
        gt_161 = torch.ops.aten.gt.Scalar(getitem_323, 0);  getitem_323 = None
        slice_338 = torch.ops.aten.slice.Tensor(sqrt, 1, 324, 326)
        min_163 = torch.ops.aten.min.dim(slice_338, -1);  slice_338 = None
        getitem_325 = min_163[1];  min_163 = None
        index_512 = torch.ops.aten.index.Tensor(arg338_1, [getitem_325]);  arg338_1 = None
        gt_162 = torch.ops.aten.gt.Scalar(getitem_325, 0);  getitem_325 = None
        slice_339 = torch.ops.aten.slice.Tensor(sqrt, 1, 326, 328)
        min_164 = torch.ops.aten.min.dim(slice_339, -1);  slice_339 = None
        getitem_327 = min_164[1];  min_164 = None
        index_513 = torch.ops.aten.index.Tensor(arg339_1, [getitem_327]);  arg339_1 = None
        gt_163 = torch.ops.aten.gt.Scalar(getitem_327, 0);  getitem_327 = None
        slice_340 = torch.ops.aten.slice.Tensor(sqrt, 1, 328, 330)
        min_165 = torch.ops.aten.min.dim(slice_340, -1);  slice_340 = None
        getitem_329 = min_165[1];  min_165 = None
        index_514 = torch.ops.aten.index.Tensor(arg340_1, [getitem_329]);  arg340_1 = None
        gt_164 = torch.ops.aten.gt.Scalar(getitem_329, 0);  getitem_329 = None
        slice_341 = torch.ops.aten.slice.Tensor(sqrt, 1, 330, 332)
        min_166 = torch.ops.aten.min.dim(slice_341, -1);  slice_341 = None
        getitem_331 = min_166[1];  min_166 = None
        index_515 = torch.ops.aten.index.Tensor(arg341_1, [getitem_331]);  arg341_1 = None
        gt_165 = torch.ops.aten.gt.Scalar(getitem_331, 0);  getitem_331 = None
        slice_342 = torch.ops.aten.slice.Tensor(sqrt, 1, 332, 334)
        min_167 = torch.ops.aten.min.dim(slice_342, -1);  slice_342 = None
        getitem_333 = min_167[1];  min_167 = None
        index_516 = torch.ops.aten.index.Tensor(arg342_1, [getitem_333]);  arg342_1 = None
        gt_166 = torch.ops.aten.gt.Scalar(getitem_333, 0);  getitem_333 = None
        slice_343 = torch.ops.aten.slice.Tensor(sqrt, 1, 334, 336)
        min_168 = torch.ops.aten.min.dim(slice_343, -1);  slice_343 = None
        getitem_335 = min_168[1];  min_168 = None
        index_517 = torch.ops.aten.index.Tensor(arg343_1, [getitem_335]);  arg343_1 = None
        gt_167 = torch.ops.aten.gt.Scalar(getitem_335, 0);  getitem_335 = None
        slice_344 = torch.ops.aten.slice.Tensor(sqrt, 1, 336, 338)
        min_169 = torch.ops.aten.min.dim(slice_344, -1);  slice_344 = None
        getitem_337 = min_169[1];  min_169 = None
        index_518 = torch.ops.aten.index.Tensor(arg344_1, [getitem_337]);  arg344_1 = None
        gt_168 = torch.ops.aten.gt.Scalar(getitem_337, 0);  getitem_337 = None
        slice_345 = torch.ops.aten.slice.Tensor(sqrt, 1, 338, 340)
        min_170 = torch.ops.aten.min.dim(slice_345, -1);  slice_345 = None
        getitem_339 = min_170[1];  min_170 = None
        index_519 = torch.ops.aten.index.Tensor(arg345_1, [getitem_339]);  arg345_1 = None
        gt_169 = torch.ops.aten.gt.Scalar(getitem_339, 0);  getitem_339 = None
        slice_346 = torch.ops.aten.slice.Tensor(sqrt, 1, 340, 342)
        min_171 = torch.ops.aten.min.dim(slice_346, -1);  slice_346 = None
        getitem_341 = min_171[1];  min_171 = None
        index_520 = torch.ops.aten.index.Tensor(arg346_1, [getitem_341]);  arg346_1 = None
        gt_170 = torch.ops.aten.gt.Scalar(getitem_341, 0);  getitem_341 = None
        slice_347 = torch.ops.aten.slice.Tensor(sqrt, 1, 342, 344)
        min_172 = torch.ops.aten.min.dim(slice_347, -1);  slice_347 = None
        getitem_343 = min_172[1];  min_172 = None
        index_521 = torch.ops.aten.index.Tensor(arg347_1, [getitem_343]);  arg347_1 = None
        gt_171 = torch.ops.aten.gt.Scalar(getitem_343, 0);  getitem_343 = None
        slice_348 = torch.ops.aten.slice.Tensor(sqrt, 1, 344, 346)
        min_173 = torch.ops.aten.min.dim(slice_348, -1);  slice_348 = None
        getitem_345 = min_173[1];  min_173 = None
        index_522 = torch.ops.aten.index.Tensor(arg348_1, [getitem_345]);  arg348_1 = None
        gt_172 = torch.ops.aten.gt.Scalar(getitem_345, 0);  getitem_345 = None
        slice_349 = torch.ops.aten.slice.Tensor(sqrt, 1, 346, 348)
        min_174 = torch.ops.aten.min.dim(slice_349, -1);  slice_349 = None
        getitem_347 = min_174[1];  min_174 = None
        index_523 = torch.ops.aten.index.Tensor(arg349_1, [getitem_347]);  arg349_1 = None
        gt_173 = torch.ops.aten.gt.Scalar(getitem_347, 0);  getitem_347 = None
        slice_350 = torch.ops.aten.slice.Tensor(sqrt, 1, 348, 350);  sqrt = None
        min_175 = torch.ops.aten.min.dim(slice_350, -1);  slice_350 = None
        getitem_349 = min_175[1];  min_175 = None
        index_524 = torch.ops.aten.index.Tensor(arg350_1, [getitem_349]);  arg350_1 = None
        gt_174 = torch.ops.aten.gt.Scalar(getitem_349, 0);  getitem_349 = None
        iota = torch.ops.prims.iota.default(8, start = 5, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_1 = torch.ops.prims.iota.default(11, start = 22, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_2 = torch.ops.prims.iota.default(7, start = 33, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_3 = torch.ops.prims.iota.default(9, start = 44, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_4 = torch.ops.prims.iota.default(11, start = 53, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_5 = torch.ops.prims.iota.default(11, start = 68, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_6 = torch.ops.prims.iota.default(11, start = 79, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_7 = torch.ops.prims.iota.default(11, start = 99, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_8 = torch.ops.prims.iota.default(11, start = 110, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_9 = torch.ops.prims.iota.default(7, start = 121, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_10 = torch.ops.prims.iota.default(11, start = 128, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_11 = torch.ops.prims.iota.default(8, start = 139, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_12 = torch.ops.prims.iota.default(8, start = 147, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_13 = torch.ops.prims.iota.default(8, start = 155, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_14 = torch.ops.prims.iota.default(8, start = 169, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_15 = torch.ops.prims.iota.default(7, start = 188, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_16 = torch.ops.prims.iota.default(11, start = 202, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_17 = torch.ops.prims.iota.default(11, start = 218, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_18 = torch.ops.prims.iota.default(8, start = 229, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_19 = torch.ops.prims.iota.default(11, start = 237, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_20 = torch.ops.prims.iota.default(7, start = 248, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_21 = torch.ops.prims.iota.default(7, start = 259, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_22 = torch.ops.prims.iota.default(7, start = 266, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_23 = torch.ops.prims.iota.default(11, start = 273, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_24 = torch.ops.prims.iota.default(8, start = 284, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_25 = torch.ops.prims.iota.default(8, start = 319, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_26 = torch.ops.prims.iota.default(12, start = 337, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_27 = torch.ops.prims.iota.default(11, start = 369, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_28 = torch.ops.prims.iota.default(8, start = 412, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_29 = torch.ops.prims.iota.default(9, start = 425, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_30 = torch.ops.prims.iota.default(11, start = 434, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_31 = torch.ops.prims.iota.default(9, start = 482, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_32 = torch.ops.prims.iota.default(9, start = 491, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_33 = torch.ops.prims.iota.default(9, start = 500, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_34 = torch.ops.prims.iota.default(11, start = 531, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_35 = torch.ops.prims.iota.default(11, start = 553, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_36 = torch.ops.prims.iota.default(11, start = 579, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_37 = torch.ops.prims.iota.default(12, start = 590, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_38 = torch.ops.prims.iota.default(8, start = 602, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_39 = torch.ops.prims.iota.default(8, start = 610, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_40 = torch.ops.prims.iota.default(9, start = 618, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_41 = torch.ops.prims.iota.default(8, start = 645, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_42 = torch.ops.prims.iota.default(11, start = 663, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_43 = torch.ops.prims.iota.default(11, start = 689, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_44 = torch.ops.prims.iota.default(8, start = 718, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_45 = torch.ops.prims.iota.default(7, start = 726, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_46 = torch.ops.prims.iota.default(11, start = 746, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_47 = torch.ops.prims.iota.default(11, start = 779, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_48 = torch.ops.prims.iota.default(12, start = 790, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_49 = torch.ops.prims.iota.default(7, start = 852, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_50 = torch.ops.prims.iota.default(9, start = 865, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_51 = torch.ops.prims.iota.default(11, start = 874, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_52 = torch.ops.prims.iota.default(8, start = 885, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_53 = torch.ops.prims.iota.default(8, start = 893, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_54 = torch.ops.prims.iota.default(7, start = 901, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_55 = torch.ops.prims.iota.default(7, start = 914, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_56 = torch.ops.prims.iota.default(8, start = 956, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_57 = torch.ops.prims.iota.default(8, start = 964, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_58 = torch.ops.prims.iota.default(8, start = 972, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_59 = torch.ops.prims.iota.default(8, start = 1009, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_60 = torch.ops.prims.iota.default(8, start = 1025, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_61 = torch.ops.prims.iota.default(11, start = 1037, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_62 = torch.ops.prims.iota.default(8, start = 1048, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_63 = torch.ops.prims.iota.default(11, start = 1072, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_64 = torch.ops.prims.iota.default(8, start = 1090, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_65 = torch.ops.prims.iota.default(12, start = 1102, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_66 = torch.ops.prims.iota.default(8, start = 1124, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_67 = torch.ops.prims.iota.default(11, start = 1132, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_68 = torch.ops.prims.iota.default(12, start = 1143, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_69 = torch.ops.prims.iota.default(11, start = 1159, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_70 = torch.ops.prims.iota.default(7, start = 1178, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_71 = torch.ops.prims.iota.default(12, start = 1193, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_72 = torch.ops.prims.iota.default(8, start = 1205, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_73 = torch.ops.prims.iota.default(8, start = 1213, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_74 = torch.ops.prims.iota.default(8, start = 1233, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_75 = torch.ops.prims.iota.default(7, start = 1245, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_76 = torch.ops.prims.iota.default(7, start = 1256, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_77 = torch.ops.prims.iota.default(7, start = 1274, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_78 = torch.ops.prims.iota.default(7, start = 1281, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_79 = torch.ops.prims.iota.default(7, start = 1288, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_80 = torch.ops.prims.iota.default(11, start = 1300, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_81 = torch.ops.prims.iota.default(11, start = 1331, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_82 = torch.ops.prims.iota.default(7, start = 1349, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_83 = torch.ops.prims.iota.default(11, start = 1356, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_84 = torch.ops.prims.iota.default(7, start = 1367, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_85 = torch.ops.prims.iota.default(11, start = 1382, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_86 = torch.ops.prims.iota.default(11, start = 1393, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_87 = torch.ops.prims.iota.default(11, start = 1404, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_88 = torch.ops.prims.iota.default(8, start = 1415, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_89 = torch.ops.prims.iota.default(7, start = 1436, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_90 = torch.ops.prims.iota.default(11, start = 1443, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_91 = torch.ops.prims.iota.default(12, start = 1513, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_92 = torch.ops.prims.iota.default(7, start = 1525, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_93 = torch.ops.prims.iota.default(7, start = 1540, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_94 = torch.ops.prims.iota.default(9, start = 1554, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_95 = torch.ops.prims.iota.default(7, start = 1571, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_96 = torch.ops.prims.iota.default(11, start = 1606, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_97 = torch.ops.prims.iota.default(11, start = 1617, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_98 = torch.ops.prims.iota.default(7, start = 1636, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_99 = torch.ops.prims.iota.default(7, start = 1655, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_100 = torch.ops.prims.iota.default(11, start = 1687, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_101 = torch.ops.prims.iota.default(11, start = 1698, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_102 = torch.ops.prims.iota.default(8, start = 1716, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_103 = torch.ops.prims.iota.default(8, start = 1752, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_104 = torch.ops.prims.iota.default(12, start = 1784, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_105 = torch.ops.prims.iota.default(11, start = 1796, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_106 = torch.ops.prims.iota.default(8, start = 1874, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_107 = torch.ops.prims.iota.default(8, start = 1902, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_108 = torch.ops.prims.iota.default(11, start = 1923, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_109 = torch.ops.prims.iota.default(8, start = 1934, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_110 = torch.ops.prims.iota.default(11, start = 1942, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_111 = torch.ops.prims.iota.default(8, start = 1953, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_112 = torch.ops.prims.iota.default(8, start = 1961, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_113 = torch.ops.prims.iota.default(12, start = 1969, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_114 = torch.ops.prims.iota.default(12, start = 1981, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_115 = torch.ops.prims.iota.default(7, start = 2007, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_116 = torch.ops.prims.iota.default(7, start = 2014, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_117 = torch.ops.prims.iota.default(9, start = 2028, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_118 = torch.ops.prims.iota.default(11, start = 2050, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_119 = torch.ops.prims.iota.default(8, start = 2075, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_120 = torch.ops.prims.iota.default(11, start = 2098, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_121 = torch.ops.prims.iota.default(8, start = 2131, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_122 = torch.ops.prims.iota.default(8, start = 2153, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_123 = torch.ops.prims.iota.default(8, start = 2178, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_124 = torch.ops.prims.iota.default(11, start = 2186, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_125 = torch.ops.prims.iota.default(11, start = 2197, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_126 = torch.ops.prims.iota.default(7, start = 2248, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_127 = torch.ops.prims.iota.default(8, start = 2262, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_128 = torch.ops.prims.iota.default(9, start = 2270, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_129 = torch.ops.prims.iota.default(9, start = 2279, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_130 = torch.ops.prims.iota.default(7, start = 2288, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_131 = torch.ops.prims.iota.default(11, start = 2322, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_132 = torch.ops.prims.iota.default(8, start = 2333, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_133 = torch.ops.prims.iota.default(8, start = 2341, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_134 = torch.ops.prims.iota.default(8, start = 2349, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_135 = torch.ops.prims.iota.default(7, start = 2357, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_136 = torch.ops.prims.iota.default(11, start = 2364, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_137 = torch.ops.prims.iota.default(11, start = 2406, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_138 = torch.ops.prims.iota.default(8, start = 2439, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_139 = torch.ops.prims.iota.default(8, start = 2455, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_140 = torch.ops.prims.iota.default(11, start = 2471, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_141 = torch.ops.prims.iota.default(11, start = 2501, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_142 = torch.ops.prims.iota.default(7, start = 2530, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_143 = torch.ops.prims.iota.default(7, start = 2537, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_144 = torch.ops.prims.iota.default(12, start = 2544, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_145 = torch.ops.prims.iota.default(8, start = 2569, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_146 = torch.ops.prims.iota.default(7, start = 2577, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_147 = torch.ops.prims.iota.default(11, start = 2592, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_148 = torch.ops.prims.iota.default(8, start = 2603, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_149 = torch.ops.prims.iota.default(8, start = 2647, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_150 = torch.ops.prims.iota.default(12, start = 2655, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_151 = torch.ops.prims.iota.default(8, start = 2675, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_152 = torch.ops.prims.iota.default(11, start = 2683, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_153 = torch.ops.prims.iota.default(11, start = 2694, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_154 = torch.ops.prims.iota.default(7, start = 2723, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_155 = torch.ops.prims.iota.default(7, start = 2730, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_156 = torch.ops.prims.iota.default(9, start = 2737, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_157 = torch.ops.prims.iota.default(8, start = 2746, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_158 = torch.ops.prims.iota.default(8, start = 2770, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_159 = torch.ops.prims.iota.default(8, start = 2778, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_160 = torch.ops.prims.iota.default(8, start = 2794, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_161 = torch.ops.prims.iota.default(8, start = 2802, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_162 = torch.ops.prims.iota.default(9, start = 2825, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_163 = torch.ops.prims.iota.default(11, start = 2834, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_164 = torch.ops.prims.iota.default(8, start = 2845, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_165 = torch.ops.prims.iota.default(11, start = 2857, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_166 = torch.ops.prims.iota.default(11, start = 2868, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_167 = torch.ops.prims.iota.default(8, start = 2879, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_168 = torch.ops.prims.iota.default(11, start = 2894, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_169 = torch.ops.prims.iota.default(7, start = 2937, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_170 = torch.ops.prims.iota.default(7, start = 2953, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_171 = torch.ops.prims.iota.default(8, start = 2971, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_172 = torch.ops.prims.iota.default(7, start = 2979, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_173 = torch.ops.prims.iota.default(11, start = 2998, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_174 = torch.ops.prims.iota.default(8, start = 3009, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        cat_3 = torch.ops.aten.cat.default([iota, iota_1, iota_2, iota_3, iota_4, iota_5, iota_6, iota_7, iota_8, iota_9, iota_10, iota_11, iota_12, iota_13, iota_14, iota_15, iota_16, iota_17, iota_18, iota_19, iota_20, iota_21, iota_22, iota_23, iota_24, iota_25, iota_26, iota_27, iota_28, iota_29, iota_30, iota_31, iota_32, iota_33, iota_34, iota_35, iota_36, iota_37, iota_38, iota_39, iota_40, iota_41, iota_42, iota_43, iota_44, iota_45, iota_46, iota_47, iota_48, iota_49, iota_50, iota_51, iota_52, iota_53, iota_54, iota_55, iota_56, iota_57, iota_58, iota_59, iota_60, iota_61, iota_62, iota_63, iota_64, iota_65, iota_66, iota_67, iota_68, iota_69, iota_70, iota_71, iota_72, iota_73, iota_74, iota_75, iota_76, iota_77, iota_78, iota_79, iota_80, iota_81, iota_82, iota_83, iota_84, iota_85, iota_86, iota_87, iota_88, iota_89, iota_90, iota_91, iota_92, iota_93, iota_94, iota_95, iota_96, iota_97, iota_98, iota_99, iota_100, iota_101, iota_102, iota_103, iota_104, iota_105, iota_106, iota_107, iota_108, iota_109, iota_110, iota_111, iota_112, iota_113, iota_114, iota_115, iota_116, iota_117, iota_118, iota_119, iota_120, iota_121, iota_122, iota_123, iota_124, iota_125, iota_126, iota_127, iota_128, iota_129, iota_130, iota_131, iota_132, iota_133, iota_134, iota_135, iota_136, iota_137, iota_138, iota_139, iota_140, iota_141, iota_142, iota_143, iota_144, iota_145, iota_146, iota_147, iota_148, iota_149, iota_150, iota_151, iota_152, iota_153, iota_154, iota_155, iota_156, iota_157, iota_158, iota_159, iota_160, iota_161, iota_162, iota_163, iota_164, iota_165, iota_166, iota_167, iota_168, iota_169, iota_170, iota_171, iota_172, iota_173, iota_174], -1)
        index_525 = torch.ops.aten.index.Tensor(iota, [index_350]);  iota = index_350 = None
        index_526 = torch.ops.aten.index.Tensor(iota_1, [index_351]);  iota_1 = index_351 = None
        index_527 = torch.ops.aten.index.Tensor(iota_2, [index_352]);  iota_2 = index_352 = None
        index_528 = torch.ops.aten.index.Tensor(iota_3, [index_353]);  iota_3 = index_353 = None
        index_529 = torch.ops.aten.index.Tensor(iota_4, [index_354]);  iota_4 = index_354 = None
        index_530 = torch.ops.aten.index.Tensor(iota_5, [index_355]);  iota_5 = index_355 = None
        index_531 = torch.ops.aten.index.Tensor(iota_6, [index_356]);  iota_6 = index_356 = None
        index_532 = torch.ops.aten.index.Tensor(iota_7, [index_357]);  iota_7 = index_357 = None
        index_533 = torch.ops.aten.index.Tensor(iota_8, [index_358]);  iota_8 = index_358 = None
        index_534 = torch.ops.aten.index.Tensor(iota_9, [index_359]);  iota_9 = index_359 = None
        index_535 = torch.ops.aten.index.Tensor(iota_10, [index_360]);  iota_10 = index_360 = None
        index_536 = torch.ops.aten.index.Tensor(iota_11, [index_361]);  iota_11 = index_361 = None
        index_537 = torch.ops.aten.index.Tensor(iota_12, [index_362]);  iota_12 = index_362 = None
        index_538 = torch.ops.aten.index.Tensor(iota_13, [index_363]);  iota_13 = index_363 = None
        index_539 = torch.ops.aten.index.Tensor(iota_14, [index_364]);  iota_14 = index_364 = None
        index_540 = torch.ops.aten.index.Tensor(iota_15, [index_365]);  iota_15 = index_365 = None
        index_541 = torch.ops.aten.index.Tensor(iota_16, [index_366]);  iota_16 = index_366 = None
        index_542 = torch.ops.aten.index.Tensor(iota_17, [index_367]);  iota_17 = index_367 = None
        index_543 = torch.ops.aten.index.Tensor(iota_18, [index_368]);  iota_18 = index_368 = None
        index_544 = torch.ops.aten.index.Tensor(iota_19, [index_369]);  iota_19 = index_369 = None
        index_545 = torch.ops.aten.index.Tensor(iota_20, [index_370]);  iota_20 = index_370 = None
        index_546 = torch.ops.aten.index.Tensor(iota_21, [index_371]);  iota_21 = index_371 = None
        index_547 = torch.ops.aten.index.Tensor(iota_22, [index_372]);  iota_22 = index_372 = None
        index_548 = torch.ops.aten.index.Tensor(iota_23, [index_373]);  iota_23 = index_373 = None
        index_549 = torch.ops.aten.index.Tensor(iota_24, [index_374]);  iota_24 = index_374 = None
        index_550 = torch.ops.aten.index.Tensor(iota_25, [index_375]);  iota_25 = index_375 = None
        index_551 = torch.ops.aten.index.Tensor(iota_26, [index_376]);  iota_26 = index_376 = None
        index_552 = torch.ops.aten.index.Tensor(iota_27, [index_377]);  iota_27 = index_377 = None
        index_553 = torch.ops.aten.index.Tensor(iota_28, [index_378]);  iota_28 = index_378 = None
        index_554 = torch.ops.aten.index.Tensor(iota_29, [index_379]);  iota_29 = index_379 = None
        index_555 = torch.ops.aten.index.Tensor(iota_30, [index_380]);  iota_30 = index_380 = None
        index_556 = torch.ops.aten.index.Tensor(iota_31, [index_381]);  iota_31 = index_381 = None
        index_557 = torch.ops.aten.index.Tensor(iota_32, [index_382]);  iota_32 = index_382 = None
        index_558 = torch.ops.aten.index.Tensor(iota_33, [index_383]);  iota_33 = index_383 = None
        index_559 = torch.ops.aten.index.Tensor(iota_34, [index_384]);  iota_34 = index_384 = None
        index_560 = torch.ops.aten.index.Tensor(iota_35, [index_385]);  iota_35 = index_385 = None
        index_561 = torch.ops.aten.index.Tensor(iota_36, [index_386]);  iota_36 = index_386 = None
        index_562 = torch.ops.aten.index.Tensor(iota_37, [index_387]);  iota_37 = index_387 = None
        index_563 = torch.ops.aten.index.Tensor(iota_38, [index_388]);  iota_38 = index_388 = None
        index_564 = torch.ops.aten.index.Tensor(iota_39, [index_389]);  iota_39 = index_389 = None
        index_565 = torch.ops.aten.index.Tensor(iota_40, [index_390]);  iota_40 = index_390 = None
        index_566 = torch.ops.aten.index.Tensor(iota_41, [index_391]);  iota_41 = index_391 = None
        index_567 = torch.ops.aten.index.Tensor(iota_42, [index_392]);  iota_42 = index_392 = None
        index_568 = torch.ops.aten.index.Tensor(iota_43, [index_393]);  iota_43 = index_393 = None
        index_569 = torch.ops.aten.index.Tensor(iota_44, [index_394]);  iota_44 = index_394 = None
        index_570 = torch.ops.aten.index.Tensor(iota_45, [index_395]);  iota_45 = index_395 = None
        index_571 = torch.ops.aten.index.Tensor(iota_46, [index_396]);  iota_46 = index_396 = None
        index_572 = torch.ops.aten.index.Tensor(iota_47, [index_397]);  iota_47 = index_397 = None
        index_573 = torch.ops.aten.index.Tensor(iota_48, [index_398]);  iota_48 = index_398 = None
        index_574 = torch.ops.aten.index.Tensor(iota_49, [index_399]);  iota_49 = index_399 = None
        index_575 = torch.ops.aten.index.Tensor(iota_50, [index_400]);  iota_50 = index_400 = None
        index_576 = torch.ops.aten.index.Tensor(iota_51, [index_401]);  iota_51 = index_401 = None
        index_577 = torch.ops.aten.index.Tensor(iota_52, [index_402]);  iota_52 = index_402 = None
        index_578 = torch.ops.aten.index.Tensor(iota_53, [index_403]);  iota_53 = index_403 = None
        index_579 = torch.ops.aten.index.Tensor(iota_54, [index_404]);  iota_54 = index_404 = None
        index_580 = torch.ops.aten.index.Tensor(iota_55, [index_405]);  iota_55 = index_405 = None
        index_581 = torch.ops.aten.index.Tensor(iota_56, [index_406]);  iota_56 = index_406 = None
        index_582 = torch.ops.aten.index.Tensor(iota_57, [index_407]);  iota_57 = index_407 = None
        index_583 = torch.ops.aten.index.Tensor(iota_58, [index_408]);  iota_58 = index_408 = None
        index_584 = torch.ops.aten.index.Tensor(iota_59, [index_409]);  iota_59 = index_409 = None
        index_585 = torch.ops.aten.index.Tensor(iota_60, [index_410]);  iota_60 = index_410 = None
        index_586 = torch.ops.aten.index.Tensor(iota_61, [index_411]);  iota_61 = index_411 = None
        index_587 = torch.ops.aten.index.Tensor(iota_62, [index_412]);  iota_62 = index_412 = None
        index_588 = torch.ops.aten.index.Tensor(iota_63, [index_413]);  iota_63 = index_413 = None
        index_589 = torch.ops.aten.index.Tensor(iota_64, [index_414]);  iota_64 = index_414 = None
        index_590 = torch.ops.aten.index.Tensor(iota_65, [index_415]);  iota_65 = index_415 = None
        index_591 = torch.ops.aten.index.Tensor(iota_66, [index_416]);  iota_66 = index_416 = None
        index_592 = torch.ops.aten.index.Tensor(iota_67, [index_417]);  iota_67 = index_417 = None
        index_593 = torch.ops.aten.index.Tensor(iota_68, [index_418]);  iota_68 = index_418 = None
        index_594 = torch.ops.aten.index.Tensor(iota_69, [index_419]);  iota_69 = index_419 = None
        index_595 = torch.ops.aten.index.Tensor(iota_70, [index_420]);  iota_70 = index_420 = None
        index_596 = torch.ops.aten.index.Tensor(iota_71, [index_421]);  iota_71 = index_421 = None
        index_597 = torch.ops.aten.index.Tensor(iota_72, [index_422]);  iota_72 = index_422 = None
        index_598 = torch.ops.aten.index.Tensor(iota_73, [index_423]);  iota_73 = index_423 = None
        index_599 = torch.ops.aten.index.Tensor(iota_74, [index_424]);  iota_74 = index_424 = None
        index_600 = torch.ops.aten.index.Tensor(iota_75, [index_425]);  iota_75 = index_425 = None
        index_601 = torch.ops.aten.index.Tensor(iota_76, [index_426]);  iota_76 = index_426 = None
        index_602 = torch.ops.aten.index.Tensor(iota_77, [index_427]);  iota_77 = index_427 = None
        index_603 = torch.ops.aten.index.Tensor(iota_78, [index_428]);  iota_78 = index_428 = None
        index_604 = torch.ops.aten.index.Tensor(iota_79, [index_429]);  iota_79 = index_429 = None
        index_605 = torch.ops.aten.index.Tensor(iota_80, [index_430]);  iota_80 = index_430 = None
        index_606 = torch.ops.aten.index.Tensor(iota_81, [index_431]);  iota_81 = index_431 = None
        index_607 = torch.ops.aten.index.Tensor(iota_82, [index_432]);  iota_82 = index_432 = None
        index_608 = torch.ops.aten.index.Tensor(iota_83, [index_433]);  iota_83 = index_433 = None
        index_609 = torch.ops.aten.index.Tensor(iota_84, [index_434]);  iota_84 = index_434 = None
        index_610 = torch.ops.aten.index.Tensor(iota_85, [index_435]);  iota_85 = index_435 = None
        index_611 = torch.ops.aten.index.Tensor(iota_86, [index_436]);  iota_86 = index_436 = None
        index_612 = torch.ops.aten.index.Tensor(iota_87, [index_437]);  iota_87 = index_437 = None
        index_613 = torch.ops.aten.index.Tensor(iota_88, [index_438]);  iota_88 = index_438 = None
        index_614 = torch.ops.aten.index.Tensor(iota_89, [index_439]);  iota_89 = index_439 = None
        index_615 = torch.ops.aten.index.Tensor(iota_90, [index_440]);  iota_90 = index_440 = None
        index_616 = torch.ops.aten.index.Tensor(iota_91, [index_441]);  iota_91 = index_441 = None
        index_617 = torch.ops.aten.index.Tensor(iota_92, [index_442]);  iota_92 = index_442 = None
        index_618 = torch.ops.aten.index.Tensor(iota_93, [index_443]);  iota_93 = index_443 = None
        index_619 = torch.ops.aten.index.Tensor(iota_94, [index_444]);  iota_94 = index_444 = None
        index_620 = torch.ops.aten.index.Tensor(iota_95, [index_445]);  iota_95 = index_445 = None
        index_621 = torch.ops.aten.index.Tensor(iota_96, [index_446]);  iota_96 = index_446 = None
        index_622 = torch.ops.aten.index.Tensor(iota_97, [index_447]);  iota_97 = index_447 = None
        index_623 = torch.ops.aten.index.Tensor(iota_98, [index_448]);  iota_98 = index_448 = None
        index_624 = torch.ops.aten.index.Tensor(iota_99, [index_449]);  iota_99 = index_449 = None
        index_625 = torch.ops.aten.index.Tensor(iota_100, [index_450]);  iota_100 = index_450 = None
        index_626 = torch.ops.aten.index.Tensor(iota_101, [index_451]);  iota_101 = index_451 = None
        index_627 = torch.ops.aten.index.Tensor(iota_102, [index_452]);  iota_102 = index_452 = None
        index_628 = torch.ops.aten.index.Tensor(iota_103, [index_453]);  iota_103 = index_453 = None
        index_629 = torch.ops.aten.index.Tensor(iota_104, [index_454]);  iota_104 = index_454 = None
        index_630 = torch.ops.aten.index.Tensor(iota_105, [index_455]);  iota_105 = index_455 = None
        index_631 = torch.ops.aten.index.Tensor(iota_106, [index_456]);  iota_106 = index_456 = None
        index_632 = torch.ops.aten.index.Tensor(iota_107, [index_457]);  iota_107 = index_457 = None
        index_633 = torch.ops.aten.index.Tensor(iota_108, [index_458]);  iota_108 = index_458 = None
        index_634 = torch.ops.aten.index.Tensor(iota_109, [index_459]);  iota_109 = index_459 = None
        index_635 = torch.ops.aten.index.Tensor(iota_110, [index_460]);  iota_110 = index_460 = None
        index_636 = torch.ops.aten.index.Tensor(iota_111, [index_461]);  iota_111 = index_461 = None
        index_637 = torch.ops.aten.index.Tensor(iota_112, [index_462]);  iota_112 = index_462 = None
        index_638 = torch.ops.aten.index.Tensor(iota_113, [index_463]);  iota_113 = index_463 = None
        index_639 = torch.ops.aten.index.Tensor(iota_114, [index_464]);  iota_114 = index_464 = None
        index_640 = torch.ops.aten.index.Tensor(iota_115, [index_465]);  iota_115 = index_465 = None
        index_641 = torch.ops.aten.index.Tensor(iota_116, [index_466]);  iota_116 = index_466 = None
        index_642 = torch.ops.aten.index.Tensor(iota_117, [index_467]);  iota_117 = index_467 = None
        index_643 = torch.ops.aten.index.Tensor(iota_118, [index_468]);  iota_118 = index_468 = None
        index_644 = torch.ops.aten.index.Tensor(iota_119, [index_469]);  iota_119 = index_469 = None
        index_645 = torch.ops.aten.index.Tensor(iota_120, [index_470]);  iota_120 = index_470 = None
        index_646 = torch.ops.aten.index.Tensor(iota_121, [index_471]);  iota_121 = index_471 = None
        index_647 = torch.ops.aten.index.Tensor(iota_122, [index_472]);  iota_122 = index_472 = None
        index_648 = torch.ops.aten.index.Tensor(iota_123, [index_473]);  iota_123 = index_473 = None
        index_649 = torch.ops.aten.index.Tensor(iota_124, [index_474]);  iota_124 = index_474 = None
        index_650 = torch.ops.aten.index.Tensor(iota_125, [index_475]);  iota_125 = index_475 = None
        index_651 = torch.ops.aten.index.Tensor(iota_126, [index_476]);  iota_126 = index_476 = None
        index_652 = torch.ops.aten.index.Tensor(iota_127, [index_477]);  iota_127 = index_477 = None
        index_653 = torch.ops.aten.index.Tensor(iota_128, [index_478]);  iota_128 = index_478 = None
        index_654 = torch.ops.aten.index.Tensor(iota_129, [index_479]);  iota_129 = index_479 = None
        index_655 = torch.ops.aten.index.Tensor(iota_130, [index_480]);  iota_130 = index_480 = None
        index_656 = torch.ops.aten.index.Tensor(iota_131, [index_481]);  iota_131 = index_481 = None
        index_657 = torch.ops.aten.index.Tensor(iota_132, [index_482]);  iota_132 = index_482 = None
        index_658 = torch.ops.aten.index.Tensor(iota_133, [index_483]);  iota_133 = index_483 = None
        index_659 = torch.ops.aten.index.Tensor(iota_134, [index_484]);  iota_134 = index_484 = None
        index_660 = torch.ops.aten.index.Tensor(iota_135, [index_485]);  iota_135 = index_485 = None
        index_661 = torch.ops.aten.index.Tensor(iota_136, [index_486]);  iota_136 = index_486 = None
        index_662 = torch.ops.aten.index.Tensor(iota_137, [index_487]);  iota_137 = index_487 = None
        index_663 = torch.ops.aten.index.Tensor(iota_138, [index_488]);  iota_138 = index_488 = None
        index_664 = torch.ops.aten.index.Tensor(iota_139, [index_489]);  iota_139 = index_489 = None
        index_665 = torch.ops.aten.index.Tensor(iota_140, [index_490]);  iota_140 = index_490 = None
        index_666 = torch.ops.aten.index.Tensor(iota_141, [index_491]);  iota_141 = index_491 = None
        index_667 = torch.ops.aten.index.Tensor(iota_142, [index_492]);  iota_142 = index_492 = None
        index_668 = torch.ops.aten.index.Tensor(iota_143, [index_493]);  iota_143 = index_493 = None
        index_669 = torch.ops.aten.index.Tensor(iota_144, [index_494]);  iota_144 = index_494 = None
        index_670 = torch.ops.aten.index.Tensor(iota_145, [index_495]);  iota_145 = index_495 = None
        index_671 = torch.ops.aten.index.Tensor(iota_146, [index_496]);  iota_146 = index_496 = None
        index_672 = torch.ops.aten.index.Tensor(iota_147, [index_497]);  iota_147 = index_497 = None
        index_673 = torch.ops.aten.index.Tensor(iota_148, [index_498]);  iota_148 = index_498 = None
        index_674 = torch.ops.aten.index.Tensor(iota_149, [index_499]);  iota_149 = index_499 = None
        index_675 = torch.ops.aten.index.Tensor(iota_150, [index_500]);  iota_150 = index_500 = None
        index_676 = torch.ops.aten.index.Tensor(iota_151, [index_501]);  iota_151 = index_501 = None
        index_677 = torch.ops.aten.index.Tensor(iota_152, [index_502]);  iota_152 = index_502 = None
        index_678 = torch.ops.aten.index.Tensor(iota_153, [index_503]);  iota_153 = index_503 = None
        index_679 = torch.ops.aten.index.Tensor(iota_154, [index_504]);  iota_154 = index_504 = None
        index_680 = torch.ops.aten.index.Tensor(iota_155, [index_505]);  iota_155 = index_505 = None
        index_681 = torch.ops.aten.index.Tensor(iota_156, [index_506]);  iota_156 = index_506 = None
        index_682 = torch.ops.aten.index.Tensor(iota_157, [index_507]);  iota_157 = index_507 = None
        index_683 = torch.ops.aten.index.Tensor(iota_158, [index_508]);  iota_158 = index_508 = None
        index_684 = torch.ops.aten.index.Tensor(iota_159, [index_509]);  iota_159 = index_509 = None
        index_685 = torch.ops.aten.index.Tensor(iota_160, [index_510]);  iota_160 = index_510 = None
        index_686 = torch.ops.aten.index.Tensor(iota_161, [index_511]);  iota_161 = index_511 = None
        index_687 = torch.ops.aten.index.Tensor(iota_162, [index_512]);  iota_162 = index_512 = None
        index_688 = torch.ops.aten.index.Tensor(iota_163, [index_513]);  iota_163 = index_513 = None
        index_689 = torch.ops.aten.index.Tensor(iota_164, [index_514]);  iota_164 = index_514 = None
        index_690 = torch.ops.aten.index.Tensor(iota_165, [index_515]);  iota_165 = index_515 = None
        index_691 = torch.ops.aten.index.Tensor(iota_166, [index_516]);  iota_166 = index_516 = None
        index_692 = torch.ops.aten.index.Tensor(iota_167, [index_517]);  iota_167 = index_517 = None
        index_693 = torch.ops.aten.index.Tensor(iota_168, [index_518]);  iota_168 = index_518 = None
        index_694 = torch.ops.aten.index.Tensor(iota_169, [index_519]);  iota_169 = index_519 = None
        index_695 = torch.ops.aten.index.Tensor(iota_170, [index_520]);  iota_170 = index_520 = None
        index_696 = torch.ops.aten.index.Tensor(iota_171, [index_521]);  iota_171 = index_521 = None
        index_697 = torch.ops.aten.index.Tensor(iota_172, [index_522]);  iota_172 = index_522 = None
        index_698 = torch.ops.aten.index.Tensor(iota_173, [index_523]);  iota_173 = index_523 = None
        index_699 = torch.ops.aten.index.Tensor(iota_174, [index_524]);  iota_174 = index_524 = None
        cat_4 = torch.ops.aten.cat.default([index_525, index_526, index_527, index_528, index_529, index_530, index_531, index_532, index_533, index_534, index_535, index_536, index_537, index_538, index_539, index_540, index_541, index_542, index_543, index_544, index_545, index_546, index_547, index_548, index_549, index_550, index_551, index_552, index_553, index_554, index_555, index_556, index_557, index_558, index_559, index_560, index_561, index_562, index_563, index_564, index_565, index_566, index_567, index_568, index_569, index_570, index_571, index_572, index_573, index_574, index_575, index_576, index_577, index_578, index_579, index_580, index_581, index_582, index_583, index_584, index_585, index_586, index_587, index_588, index_589, index_590, index_591, index_592, index_593, index_594, index_595, index_596, index_597, index_598, index_599, index_600, index_601, index_602, index_603, index_604, index_605, index_606, index_607, index_608, index_609, index_610, index_611, index_612, index_613, index_614, index_615, index_616, index_617, index_618, index_619, index_620, index_621, index_622, index_623, index_624, index_625, index_626, index_627, index_628, index_629, index_630, index_631, index_632, index_633, index_634, index_635, index_636, index_637, index_638, index_639, index_640, index_641, index_642, index_643, index_644, index_645, index_646, index_647, index_648, index_649, index_650, index_651, index_652, index_653, index_654, index_655, index_656, index_657, index_658, index_659, index_660, index_661, index_662, index_663, index_664, index_665, index_666, index_667, index_668, index_669, index_670, index_671, index_672, index_673, index_674, index_675, index_676, index_677, index_678, index_679, index_680, index_681, index_682, index_683, index_684, index_685, index_686, index_687, index_688, index_689, index_690, index_691, index_692, index_693, index_694, index_695, index_696, index_697, index_698, index_699], -1);  index_525 = index_526 = index_527 = index_528 = index_529 = index_530 = index_531 = index_532 = index_533 = index_534 = index_535 = index_536 = index_537 = index_538 = index_539 = index_540 = index_541 = index_542 = index_543 = index_544 = index_545 = index_546 = index_547 = index_548 = index_549 = index_550 = index_551 = index_552 = index_553 = index_554 = index_555 = index_556 = index_557 = index_558 = index_559 = index_560 = index_561 = index_562 = index_563 = index_564 = index_565 = index_566 = index_567 = index_568 = index_569 = index_570 = index_571 = index_572 = index_573 = index_574 = index_575 = index_576 = index_577 = index_578 = index_579 = index_580 = index_581 = index_582 = index_583 = index_584 = index_585 = index_586 = index_587 = index_588 = index_589 = index_590 = index_591 = index_592 = index_593 = index_594 = index_595 = index_596 = index_597 = index_598 = index_599 = index_600 = index_601 = index_602 = index_603 = index_604 = index_605 = index_606 = index_607 = index_608 = index_609 = index_610 = index_611 = index_612 = index_613 = index_614 = index_615 = index_616 = index_617 = index_618 = index_619 = index_620 = index_621 = index_622 = index_623 = index_624 = index_625 = index_626 = index_627 = index_628 = index_629 = index_630 = index_631 = index_632 = index_633 = index_634 = index_635 = index_636 = index_637 = index_638 = index_639 = index_640 = index_641 = index_642 = index_643 = index_644 = index_645 = index_646 = index_647 = index_648 = index_649 = index_650 = index_651 = index_652 = index_653 = index_654 = index_655 = index_656 = index_657 = index_658 = index_659 = index_660 = index_661 = index_662 = index_663 = index_664 = index_665 = index_666 = index_667 = index_668 = index_669 = index_670 = index_671 = index_672 = index_673 = index_674 = index_675 = index_676 = index_677 = index_678 = index_679 = index_680 = index_681 = index_682 = index_683 = index_684 = index_685 = index_686 = index_687 = index_688 = index_689 = index_690 = index_691 = index_692 = index_693 = index_694 = index_695 = index_696 = index_697 = index_698 = index_699 = None
        index_put = torch.ops.aten.index_put.default(arg526_1, [None, cat_3], cat_4);  cat_3 = cat_4 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(gt, 1);  gt = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(gt_1, 1);  gt_1 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(gt_2, 1);  gt_2 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(gt_3, 1);  gt_3 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(gt_4, 1);  gt_4 = None
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(gt_5, 1);  gt_5 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(gt_6, 1);  gt_6 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(gt_7, 1);  gt_7 = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(gt_8, 1);  gt_8 = None
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(gt_9, 1);  gt_9 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(gt_10, 1);  gt_10 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(gt_11, 1);  gt_11 = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(gt_12, 1);  gt_12 = None
        unsqueeze_17 = torch.ops.aten.unsqueeze.default(gt_13, 1);  gt_13 = None
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(gt_14, 1);  gt_14 = None
        unsqueeze_19 = torch.ops.aten.unsqueeze.default(gt_15, 1);  gt_15 = None
        unsqueeze_20 = torch.ops.aten.unsqueeze.default(gt_16, 1);  gt_16 = None
        unsqueeze_21 = torch.ops.aten.unsqueeze.default(gt_17, 1);  gt_17 = None
        unsqueeze_22 = torch.ops.aten.unsqueeze.default(gt_18, 1);  gt_18 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(gt_19, 1);  gt_19 = None
        unsqueeze_24 = torch.ops.aten.unsqueeze.default(gt_20, 1);  gt_20 = None
        unsqueeze_25 = torch.ops.aten.unsqueeze.default(gt_21, 1);  gt_21 = None
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(gt_22, 1);  gt_22 = None
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(gt_23, 1);  gt_23 = None
        unsqueeze_28 = torch.ops.aten.unsqueeze.default(gt_24, 1);  gt_24 = None
        unsqueeze_29 = torch.ops.aten.unsqueeze.default(gt_25, 1);  gt_25 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(gt_26, 1);  gt_26 = None
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(gt_27, 1);  gt_27 = None
        unsqueeze_32 = torch.ops.aten.unsqueeze.default(gt_28, 1);  gt_28 = None
        unsqueeze_33 = torch.ops.aten.unsqueeze.default(gt_29, 1);  gt_29 = None
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(gt_30, 1);  gt_30 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(gt_31, 1);  gt_31 = None
        unsqueeze_36 = torch.ops.aten.unsqueeze.default(gt_32, 1);  gt_32 = None
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(gt_33, 1);  gt_33 = None
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(gt_34, 1);  gt_34 = None
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(gt_35, 1);  gt_35 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(gt_36, 1);  gt_36 = None
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(gt_37, 1);  gt_37 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(gt_38, 1);  gt_38 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(gt_39, 1);  gt_39 = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(gt_40, 1);  gt_40 = None
        unsqueeze_45 = torch.ops.aten.unsqueeze.default(gt_41, 1);  gt_41 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(gt_42, 1);  gt_42 = None
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(gt_43, 1);  gt_43 = None
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(gt_44, 1);  gt_44 = None
        unsqueeze_49 = torch.ops.aten.unsqueeze.default(gt_45, 1);  gt_45 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(gt_46, 1);  gt_46 = None
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(gt_47, 1);  gt_47 = None
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(gt_48, 1);  gt_48 = None
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(gt_49, 1);  gt_49 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(gt_50, 1);  gt_50 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(gt_51, 1);  gt_51 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(gt_52, 1);  gt_52 = None
        unsqueeze_57 = torch.ops.aten.unsqueeze.default(gt_53, 1);  gt_53 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(gt_54, 1);  gt_54 = None
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(gt_55, 1);  gt_55 = None
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(gt_56, 1);  gt_56 = None
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(gt_57, 1);  gt_57 = None
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(gt_58, 1);  gt_58 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(gt_59, 1);  gt_59 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(gt_60, 1);  gt_60 = None
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(gt_61, 1);  gt_61 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(gt_62, 1);  gt_62 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(gt_63, 1);  gt_63 = None
        unsqueeze_68 = torch.ops.aten.unsqueeze.default(gt_64, 1);  gt_64 = None
        unsqueeze_69 = torch.ops.aten.unsqueeze.default(gt_65, 1);  gt_65 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(gt_66, 1);  gt_66 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(gt_67, 1);  gt_67 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(gt_68, 1);  gt_68 = None
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(gt_69, 1);  gt_69 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(gt_70, 1);  gt_70 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(gt_71, 1);  gt_71 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(gt_72, 1);  gt_72 = None
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(gt_73, 1);  gt_73 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(gt_74, 1);  gt_74 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(gt_75, 1);  gt_75 = None
        unsqueeze_80 = torch.ops.aten.unsqueeze.default(gt_76, 1);  gt_76 = None
        unsqueeze_81 = torch.ops.aten.unsqueeze.default(gt_77, 1);  gt_77 = None
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(gt_78, 1);  gt_78 = None
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(gt_79, 1);  gt_79 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(gt_80, 1);  gt_80 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(gt_81, 1);  gt_81 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(gt_82, 1);  gt_82 = None
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(gt_83, 1);  gt_83 = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(gt_84, 1);  gt_84 = None
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(gt_85, 1);  gt_85 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(gt_86, 1);  gt_86 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(gt_87, 1);  gt_87 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(gt_88, 1);  gt_88 = None
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(gt_89, 1);  gt_89 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(gt_90, 1);  gt_90 = None
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(gt_91, 1);  gt_91 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(gt_92, 1);  gt_92 = None
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(gt_93, 1);  gt_93 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(gt_94, 1);  gt_94 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(gt_95, 1);  gt_95 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(gt_96, 1);  gt_96 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(gt_97, 1);  gt_97 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(gt_98, 1);  gt_98 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(gt_99, 1);  gt_99 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(gt_100, 1);  gt_100 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(gt_101, 1);  gt_101 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(gt_102, 1);  gt_102 = None
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(gt_103, 1);  gt_103 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(gt_104, 1);  gt_104 = None
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(gt_105, 1);  gt_105 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(gt_106, 1);  gt_106 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(gt_107, 1);  gt_107 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(gt_108, 1);  gt_108 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(gt_109, 1);  gt_109 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(gt_110, 1);  gt_110 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(gt_111, 1);  gt_111 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(gt_112, 1);  gt_112 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(gt_113, 1);  gt_113 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(gt_114, 1);  gt_114 = None
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(gt_115, 1);  gt_115 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(gt_116, 1);  gt_116 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(gt_117, 1);  gt_117 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(gt_118, 1);  gt_118 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(gt_119, 1);  gt_119 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(gt_120, 1);  gt_120 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(gt_121, 1);  gt_121 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(gt_122, 1);  gt_122 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(gt_123, 1);  gt_123 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(gt_124, 1);  gt_124 = None
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(gt_125, 1);  gt_125 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(gt_126, 1);  gt_126 = None
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(gt_127, 1);  gt_127 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(gt_128, 1);  gt_128 = None
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(gt_129, 1);  gt_129 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(gt_130, 1);  gt_130 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(gt_131, 1);  gt_131 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(gt_132, 1);  gt_132 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(gt_133, 1);  gt_133 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(gt_134, 1);  gt_134 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(gt_135, 1);  gt_135 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(gt_136, 1);  gt_136 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(gt_137, 1);  gt_137 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(gt_138, 1);  gt_138 = None
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(gt_139, 1);  gt_139 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(gt_140, 1);  gt_140 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(gt_141, 1);  gt_141 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(gt_142, 1);  gt_142 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(gt_143, 1);  gt_143 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(gt_144, 1);  gt_144 = None
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(gt_145, 1);  gt_145 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(gt_146, 1);  gt_146 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(gt_147, 1);  gt_147 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(gt_148, 1);  gt_148 = None
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(gt_149, 1);  gt_149 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(gt_150, 1);  gt_150 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(gt_151, 1);  gt_151 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(gt_152, 1);  gt_152 = None
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(gt_153, 1);  gt_153 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(gt_154, 1);  gt_154 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(gt_155, 1);  gt_155 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(gt_156, 1);  gt_156 = None
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(gt_157, 1);  gt_157 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(gt_158, 1);  gt_158 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(gt_159, 1);  gt_159 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(gt_160, 1);  gt_160 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(gt_161, 1);  gt_161 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(gt_162, 1);  gt_162 = None
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(gt_163, 1);  gt_163 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(gt_164, 1);  gt_164 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(gt_165, 1);  gt_165 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(gt_166, 1);  gt_166 = None
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(gt_167, 1);  gt_167 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(gt_168, 1);  gt_168 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(gt_169, 1);  gt_169 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(gt_170, 1);  gt_170 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(gt_171, 1);  gt_171 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(gt_172, 1);  gt_172 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(gt_173, 1);  gt_173 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(gt_174, 1);  gt_174 = None
        cat_5 = torch.ops.aten.cat.default([unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8, unsqueeze_9, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71, unsqueeze_72, unsqueeze_73, unsqueeze_74, unsqueeze_75, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83, unsqueeze_84, unsqueeze_85, unsqueeze_86, unsqueeze_87, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95, unsqueeze_96, unsqueeze_97, unsqueeze_98, unsqueeze_99, unsqueeze_100, unsqueeze_101, unsqueeze_102, unsqueeze_103, unsqueeze_104, unsqueeze_105, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, unsqueeze_142, unsqueeze_143, unsqueeze_144, unsqueeze_145, unsqueeze_146, unsqueeze_147, unsqueeze_148, unsqueeze_149, unsqueeze_150, unsqueeze_151, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, unsqueeze_156, unsqueeze_157, unsqueeze_158, unsqueeze_159, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163, unsqueeze_164, unsqueeze_165, unsqueeze_166, unsqueeze_167, unsqueeze_168, unsqueeze_169, unsqueeze_170, unsqueeze_171, unsqueeze_172, unsqueeze_173, unsqueeze_174, unsqueeze_175, unsqueeze_176, unsqueeze_177, unsqueeze_178], -1);  unsqueeze_4 = unsqueeze_5 = unsqueeze_6 = unsqueeze_7 = unsqueeze_8 = unsqueeze_9 = unsqueeze_10 = unsqueeze_11 = unsqueeze_12 = unsqueeze_13 = unsqueeze_14 = unsqueeze_15 = unsqueeze_16 = unsqueeze_17 = unsqueeze_18 = unsqueeze_19 = unsqueeze_20 = unsqueeze_21 = unsqueeze_22 = unsqueeze_23 = unsqueeze_24 = unsqueeze_25 = unsqueeze_26 = unsqueeze_27 = unsqueeze_28 = unsqueeze_29 = unsqueeze_30 = unsqueeze_31 = unsqueeze_32 = unsqueeze_33 = unsqueeze_34 = unsqueeze_35 = unsqueeze_36 = unsqueeze_37 = unsqueeze_38 = unsqueeze_39 = unsqueeze_40 = unsqueeze_41 = unsqueeze_42 = unsqueeze_43 = unsqueeze_44 = unsqueeze_45 = unsqueeze_46 = unsqueeze_47 = unsqueeze_48 = unsqueeze_49 = unsqueeze_50 = unsqueeze_51 = unsqueeze_52 = unsqueeze_53 = unsqueeze_54 = unsqueeze_55 = unsqueeze_56 = unsqueeze_57 = unsqueeze_58 = unsqueeze_59 = unsqueeze_60 = unsqueeze_61 = unsqueeze_62 = unsqueeze_63 = unsqueeze_64 = unsqueeze_65 = unsqueeze_66 = unsqueeze_67 = unsqueeze_68 = unsqueeze_69 = unsqueeze_70 = unsqueeze_71 = unsqueeze_72 = unsqueeze_73 = unsqueeze_74 = unsqueeze_75 = unsqueeze_76 = unsqueeze_77 = unsqueeze_78 = unsqueeze_79 = unsqueeze_80 = unsqueeze_81 = unsqueeze_82 = unsqueeze_83 = unsqueeze_84 = unsqueeze_85 = unsqueeze_86 = unsqueeze_87 = unsqueeze_88 = unsqueeze_89 = unsqueeze_90 = unsqueeze_91 = unsqueeze_92 = unsqueeze_93 = unsqueeze_94 = unsqueeze_95 = unsqueeze_96 = unsqueeze_97 = unsqueeze_98 = unsqueeze_99 = unsqueeze_100 = unsqueeze_101 = unsqueeze_102 = unsqueeze_103 = unsqueeze_104 = unsqueeze_105 = unsqueeze_106 = unsqueeze_107 = unsqueeze_108 = unsqueeze_109 = unsqueeze_110 = unsqueeze_111 = unsqueeze_112 = unsqueeze_113 = unsqueeze_114 = unsqueeze_115 = unsqueeze_116 = unsqueeze_117 = unsqueeze_118 = unsqueeze_119 = unsqueeze_120 = unsqueeze_121 = unsqueeze_122 = unsqueeze_123 = unsqueeze_124 = unsqueeze_125 = unsqueeze_126 = unsqueeze_127 = unsqueeze_128 = unsqueeze_129 = unsqueeze_130 = unsqueeze_131 = unsqueeze_132 = unsqueeze_133 = unsqueeze_134 = unsqueeze_135 = unsqueeze_136 = unsqueeze_137 = unsqueeze_138 = unsqueeze_139 = unsqueeze_140 = unsqueeze_141 = unsqueeze_142 = unsqueeze_143 = unsqueeze_144 = unsqueeze_145 = unsqueeze_146 = unsqueeze_147 = unsqueeze_148 = unsqueeze_149 = unsqueeze_150 = unsqueeze_151 = unsqueeze_152 = unsqueeze_153 = unsqueeze_154 = unsqueeze_155 = unsqueeze_156 = unsqueeze_157 = unsqueeze_158 = unsqueeze_159 = unsqueeze_160 = unsqueeze_161 = unsqueeze_162 = unsqueeze_163 = unsqueeze_164 = unsqueeze_165 = unsqueeze_166 = unsqueeze_167 = unsqueeze_168 = unsqueeze_169 = unsqueeze_170 = unsqueeze_171 = unsqueeze_172 = unsqueeze_173 = unsqueeze_174 = unsqueeze_175 = unsqueeze_176 = unsqueeze_177 = unsqueeze_178 = None
        convert_element_type = torch.ops.prims.convert_element_type.default(cat_5, torch.float32);  cat_5 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(convert_element_type, [-1])
        mean = torch.ops.aten.mean.default(sum_3);  sum_3 = None
        copy_ = torch.ops.aten.copy_.default(arg526_1, index_put);  arg526_1 = index_put = copy_ = None
        return (mean, convert_element_type)
        
def load_args(reader):
    buf0 = reader.storage(None, 36288, device=device(type='cuda', index=0))
    reader.tensor(buf0, (8, 3), storage_offset=15, is_leaf=True)  # arg0_1
    reader.tensor(buf0, (11, 3), storage_offset=66, is_leaf=True)  # arg1_1
    reader.tensor(buf0, (7, 3), storage_offset=99, is_leaf=True)  # arg2_1
    reader.tensor(buf0, (9, 3), storage_offset=132, is_leaf=True)  # arg3_1
    reader.tensor(buf0, (11, 3), storage_offset=159, is_leaf=True)  # arg4_1
    reader.tensor(buf0, (11, 3), storage_offset=204, is_leaf=True)  # arg5_1
    reader.tensor(buf0, (11, 3), storage_offset=237, is_leaf=True)  # arg6_1
    reader.tensor(buf0, (11, 3), storage_offset=297, is_leaf=True)  # arg7_1
    reader.tensor(buf0, (11, 3), storage_offset=330, is_leaf=True)  # arg8_1
    reader.tensor(buf0, (7, 3), storage_offset=363, is_leaf=True)  # arg9_1
    reader.tensor(buf0, (11, 3), storage_offset=384, is_leaf=True)  # arg10_1
    reader.tensor(buf0, (8, 3), storage_offset=417, is_leaf=True)  # arg11_1
    reader.tensor(buf0, (8, 3), storage_offset=441, is_leaf=True)  # arg12_1
    reader.tensor(buf0, (8, 3), storage_offset=465, is_leaf=True)  # arg13_1
    reader.tensor(buf0, (8, 3), storage_offset=507, is_leaf=True)  # arg14_1
    reader.tensor(buf0, (7, 3), storage_offset=564, is_leaf=True)  # arg15_1
    reader.tensor(buf0, (11, 3), storage_offset=606, is_leaf=True)  # arg16_1
    reader.tensor(buf0, (11, 3), storage_offset=654, is_leaf=True)  # arg17_1
    reader.tensor(buf0, (8, 3), storage_offset=687, is_leaf=True)  # arg18_1
    reader.tensor(buf0, (11, 3), storage_offset=711, is_leaf=True)  # arg19_1
    reader.tensor(buf0, (7, 3), storage_offset=744, is_leaf=True)  # arg20_1
    reader.tensor(buf0, (7, 3), storage_offset=777, is_leaf=True)  # arg21_1
    reader.tensor(buf0, (7, 3), storage_offset=798, is_leaf=True)  # arg22_1
    reader.tensor(buf0, (11, 3), storage_offset=819, is_leaf=True)  # arg23_1
    reader.tensor(buf0, (8, 3), storage_offset=852, is_leaf=True)  # arg24_1
    reader.tensor(buf0, (8, 3), storage_offset=957, is_leaf=True)  # arg25_1
    reader.tensor(buf0, (12, 3), storage_offset=1011, is_leaf=True)  # arg26_1
    reader.tensor(buf0, (11, 3), storage_offset=1107, is_leaf=True)  # arg27_1
    reader.tensor(buf0, (8, 3), storage_offset=1236, is_leaf=True)  # arg28_1
    reader.tensor(buf0, (9, 3), storage_offset=1275, is_leaf=True)  # arg29_1
    reader.tensor(buf0, (11, 3), storage_offset=1302, is_leaf=True)  # arg30_1
    reader.tensor(buf0, (9, 3), storage_offset=1446, is_leaf=True)  # arg31_1
    reader.tensor(buf0, (9, 3), storage_offset=1473, is_leaf=True)  # arg32_1
    reader.tensor(buf0, (9, 3), storage_offset=1500, is_leaf=True)  # arg33_1
    reader.tensor(buf0, (11, 3), storage_offset=1593, is_leaf=True)  # arg34_1
    reader.tensor(buf0, (11, 3), storage_offset=1659, is_leaf=True)  # arg35_1
    reader.tensor(buf0, (11, 3), storage_offset=1737, is_leaf=True)  # arg36_1
    reader.tensor(buf0, (12, 3), storage_offset=1770, is_leaf=True)  # arg37_1
    reader.tensor(buf0, (8, 3), storage_offset=1806, is_leaf=True)  # arg38_1
    reader.tensor(buf0, (8, 3), storage_offset=1830, is_leaf=True)  # arg39_1
    reader.tensor(buf0, (9, 3), storage_offset=1854, is_leaf=True)  # arg40_1
    reader.tensor(buf0, (8, 3), storage_offset=1935, is_leaf=True)  # arg41_1
    reader.tensor(buf0, (11, 3), storage_offset=1989, is_leaf=True)  # arg42_1
    reader.tensor(buf0, (11, 3), storage_offset=2067, is_leaf=True)  # arg43_1
    reader.tensor(buf0, (8, 3), storage_offset=2154, is_leaf=True)  # arg44_1
    reader.tensor(buf0, (7, 3), storage_offset=2178, is_leaf=True)  # arg45_1
    reader.tensor(buf0, (11, 3), storage_offset=2238, is_leaf=True)  # arg46_1
    reader.tensor(buf0, (11, 3), storage_offset=2337, is_leaf=True)  # arg47_1
    reader.tensor(buf0, (12, 3), storage_offset=2370, is_leaf=True)  # arg48_1
    reader.tensor(buf0, (7, 3), storage_offset=2556, is_leaf=True)  # arg49_1
    reader.tensor(buf0, (9, 3), storage_offset=2595, is_leaf=True)  # arg50_1
    reader.tensor(buf0, (11, 3), storage_offset=2622, is_leaf=True)  # arg51_1
    reader.tensor(buf0, (8, 3), storage_offset=2655, is_leaf=True)  # arg52_1
    reader.tensor(buf0, (8, 3), storage_offset=2679, is_leaf=True)  # arg53_1
    reader.tensor(buf0, (7, 3), storage_offset=2703, is_leaf=True)  # arg54_1
    reader.tensor(buf0, (7, 3), storage_offset=2742, is_leaf=True)  # arg55_1
    reader.tensor(buf0, (8, 3), storage_offset=2868, is_leaf=True)  # arg56_1
    reader.tensor(buf0, (8, 3), storage_offset=2892, is_leaf=True)  # arg57_1
    reader.tensor(buf0, (8, 3), storage_offset=2916, is_leaf=True)  # arg58_1
    reader.tensor(buf0, (8, 3), storage_offset=3027, is_leaf=True)  # arg59_1
    reader.tensor(buf0, (8, 3), storage_offset=3075, is_leaf=True)  # arg60_1
    reader.tensor(buf0, (11, 3), storage_offset=3111, is_leaf=True)  # arg61_1
    reader.tensor(buf0, (8, 3), storage_offset=3144, is_leaf=True)  # arg62_1
    reader.tensor(buf0, (11, 3), storage_offset=3216, is_leaf=True)  # arg63_1
    reader.tensor(buf0, (8, 3), storage_offset=3270, is_leaf=True)  # arg64_1
    reader.tensor(buf0, (12, 3), storage_offset=3306, is_leaf=True)  # arg65_1
    reader.tensor(buf0, (8, 3), storage_offset=3372, is_leaf=True)  # arg66_1
    reader.tensor(buf0, (11, 3), storage_offset=3396, is_leaf=True)  # arg67_1
    reader.tensor(buf0, (12, 3), storage_offset=3429, is_leaf=True)  # arg68_1
    reader.tensor(buf0, (11, 3), storage_offset=3477, is_leaf=True)  # arg69_1
    reader.tensor(buf0, (7, 3), storage_offset=3534, is_leaf=True)  # arg70_1
    reader.tensor(buf0, (12, 3), storage_offset=3579, is_leaf=True)  # arg71_1
    reader.tensor(buf0, (8, 3), storage_offset=3615, is_leaf=True)  # arg72_1
    reader.tensor(buf0, (8, 3), storage_offset=3639, is_leaf=True)  # arg73_1
    reader.tensor(buf0, (8, 3), storage_offset=3699, is_leaf=True)  # arg74_1
    reader.tensor(buf0, (7, 3), storage_offset=3735, is_leaf=True)  # arg75_1
    reader.tensor(buf0, (7, 3), storage_offset=3768, is_leaf=True)  # arg76_1
    reader.tensor(buf0, (7, 3), storage_offset=3822, is_leaf=True)  # arg77_1
    reader.tensor(buf0, (7, 3), storage_offset=3843, is_leaf=True)  # arg78_1
    reader.tensor(buf0, (7, 3), storage_offset=3864, is_leaf=True)  # arg79_1
    reader.tensor(buf0, (11, 3), storage_offset=3900, is_leaf=True)  # arg80_1
    reader.tensor(buf0, (11, 3), storage_offset=3993, is_leaf=True)  # arg81_1
    reader.tensor(buf0, (7, 3), storage_offset=4047, is_leaf=True)  # arg82_1
    reader.tensor(buf0, (11, 3), storage_offset=4068, is_leaf=True)  # arg83_1
    reader.tensor(buf0, (7, 3), storage_offset=4101, is_leaf=True)  # arg84_1
    reader.tensor(buf0, (11, 3), storage_offset=4146, is_leaf=True)  # arg85_1
    reader.tensor(buf0, (11, 3), storage_offset=4179, is_leaf=True)  # arg86_1
    reader.tensor(buf0, (11, 3), storage_offset=4212, is_leaf=True)  # arg87_1
    reader.tensor(buf0, (8, 3), storage_offset=4245, is_leaf=True)  # arg88_1
    reader.tensor(buf0, (7, 3), storage_offset=4308, is_leaf=True)  # arg89_1
    reader.tensor(buf0, (11, 3), storage_offset=4329, is_leaf=True)  # arg90_1
    reader.tensor(buf0, (12, 3), storage_offset=4539, is_leaf=True)  # arg91_1
    reader.tensor(buf0, (7, 3), storage_offset=4575, is_leaf=True)  # arg92_1
    reader.tensor(buf0, (7, 3), storage_offset=4620, is_leaf=True)  # arg93_1
    reader.tensor(buf0, (9, 3), storage_offset=4662, is_leaf=True)  # arg94_1
    reader.tensor(buf0, (7, 3), storage_offset=4713, is_leaf=True)  # arg95_1
    reader.tensor(buf0, (11, 3), storage_offset=4818, is_leaf=True)  # arg96_1
    reader.tensor(buf0, (11, 3), storage_offset=4851, is_leaf=True)  # arg97_1
    reader.tensor(buf0, (7, 3), storage_offset=4908, is_leaf=True)  # arg98_1
    reader.tensor(buf0, (7, 3), storage_offset=4965, is_leaf=True)  # arg99_1
    reader.tensor(buf0, (11, 3), storage_offset=5061, is_leaf=True)  # arg100_1
    reader.tensor(buf0, (11, 3), storage_offset=5094, is_leaf=True)  # arg101_1
    reader.tensor(buf0, (8, 3), storage_offset=5148, is_leaf=True)  # arg102_1
    reader.tensor(buf0, (8, 3), storage_offset=5256, is_leaf=True)  # arg103_1
    reader.tensor(buf0, (12, 3), storage_offset=5352, is_leaf=True)  # arg104_1
    reader.tensor(buf0, (11, 3), storage_offset=5388, is_leaf=True)  # arg105_1
    reader.tensor(buf0, (8, 3), storage_offset=5622, is_leaf=True)  # arg106_1
    reader.tensor(buf0, (8, 3), storage_offset=5706, is_leaf=True)  # arg107_1
    reader.tensor(buf0, (11, 3), storage_offset=5769, is_leaf=True)  # arg108_1
    reader.tensor(buf0, (8, 3), storage_offset=5802, is_leaf=True)  # arg109_1
    reader.tensor(buf0, (11, 3), storage_offset=5826, is_leaf=True)  # arg110_1
    reader.tensor(buf0, (8, 3), storage_offset=5859, is_leaf=True)  # arg111_1
    reader.tensor(buf0, (8, 3), storage_offset=5883, is_leaf=True)  # arg112_1
    reader.tensor(buf0, (12, 3), storage_offset=5907, is_leaf=True)  # arg113_1
    reader.tensor(buf0, (12, 3), storage_offset=5943, is_leaf=True)  # arg114_1
    reader.tensor(buf0, (7, 3), storage_offset=6021, is_leaf=True)  # arg115_1
    reader.tensor(buf0, (7, 3), storage_offset=6042, is_leaf=True)  # arg116_1
    reader.tensor(buf0, (9, 3), storage_offset=6084, is_leaf=True)  # arg117_1
    reader.tensor(buf0, (11, 3), storage_offset=6150, is_leaf=True)  # arg118_1
    reader.tensor(buf0, (8, 3), storage_offset=6225, is_leaf=True)  # arg119_1
    reader.tensor(buf0, (11, 3), storage_offset=6294, is_leaf=True)  # arg120_1
    reader.tensor(buf0, (8, 3), storage_offset=6393, is_leaf=True)  # arg121_1
    reader.tensor(buf0, (8, 3), storage_offset=6459, is_leaf=True)  # arg122_1
    reader.tensor(buf0, (8, 3), storage_offset=6534, is_leaf=True)  # arg123_1
    reader.tensor(buf0, (11, 3), storage_offset=6558, is_leaf=True)  # arg124_1
    reader.tensor(buf0, (11, 3), storage_offset=6591, is_leaf=True)  # arg125_1
    reader.tensor(buf0, (7, 3), storage_offset=6744, is_leaf=True)  # arg126_1
    reader.tensor(buf0, (8, 3), storage_offset=6786, is_leaf=True)  # arg127_1
    reader.tensor(buf0, (9, 3), storage_offset=6810, is_leaf=True)  # arg128_1
    reader.tensor(buf0, (9, 3), storage_offset=6837, is_leaf=True)  # arg129_1
    reader.tensor(buf0, (7, 3), storage_offset=6864, is_leaf=True)  # arg130_1
    reader.tensor(buf0, (11, 3), storage_offset=6966, is_leaf=True)  # arg131_1
    reader.tensor(buf0, (8, 3), storage_offset=6999, is_leaf=True)  # arg132_1
    reader.tensor(buf0, (8, 3), storage_offset=7023, is_leaf=True)  # arg133_1
    reader.tensor(buf0, (8, 3), storage_offset=7047, is_leaf=True)  # arg134_1
    reader.tensor(buf0, (7, 3), storage_offset=7071, is_leaf=True)  # arg135_1
    reader.tensor(buf0, (11, 3), storage_offset=7092, is_leaf=True)  # arg136_1
    reader.tensor(buf0, (11, 3), storage_offset=7218, is_leaf=True)  # arg137_1
    reader.tensor(buf0, (8, 3), storage_offset=7317, is_leaf=True)  # arg138_1
    reader.tensor(buf0, (8, 3), storage_offset=7365, is_leaf=True)  # arg139_1
    reader.tensor(buf0, (11, 3), storage_offset=7413, is_leaf=True)  # arg140_1
    reader.tensor(buf0, (11, 3), storage_offset=7503, is_leaf=True)  # arg141_1
    reader.tensor(buf0, (7, 3), storage_offset=7590, is_leaf=True)  # arg142_1
    reader.tensor(buf0, (7, 3), storage_offset=7611, is_leaf=True)  # arg143_1
    reader.tensor(buf0, (12, 3), storage_offset=7632, is_leaf=True)  # arg144_1
    reader.tensor(buf0, (8, 3), storage_offset=7707, is_leaf=True)  # arg145_1
    reader.tensor(buf0, (7, 3), storage_offset=7731, is_leaf=True)  # arg146_1
    reader.tensor(buf0, (11, 3), storage_offset=7776, is_leaf=True)  # arg147_1
    reader.tensor(buf0, (8, 3), storage_offset=7809, is_leaf=True)  # arg148_1
    reader.tensor(buf0, (8, 3), storage_offset=7941, is_leaf=True)  # arg149_1
    reader.tensor(buf0, (12, 3), storage_offset=7965, is_leaf=True)  # arg150_1
    reader.tensor(buf0, (8, 3), storage_offset=8025, is_leaf=True)  # arg151_1
    reader.tensor(buf0, (11, 3), storage_offset=8049, is_leaf=True)  # arg152_1
    reader.tensor(buf0, (11, 3), storage_offset=8082, is_leaf=True)  # arg153_1
    reader.tensor(buf0, (7, 3), storage_offset=8169, is_leaf=True)  # arg154_1
    reader.tensor(buf0, (7, 3), storage_offset=8190, is_leaf=True)  # arg155_1
    reader.tensor(buf0, (9, 3), storage_offset=8211, is_leaf=True)  # arg156_1
    reader.tensor(buf0, (8, 3), storage_offset=8238, is_leaf=True)  # arg157_1
    reader.tensor(buf0, (8, 3), storage_offset=8310, is_leaf=True)  # arg158_1
    reader.tensor(buf0, (8, 3), storage_offset=8334, is_leaf=True)  # arg159_1
    reader.tensor(buf0, (8, 3), storage_offset=8382, is_leaf=True)  # arg160_1
    reader.tensor(buf0, (8, 3), storage_offset=8406, is_leaf=True)  # arg161_1
    reader.tensor(buf0, (9, 3), storage_offset=8475, is_leaf=True)  # arg162_1
    reader.tensor(buf0, (11, 3), storage_offset=8502, is_leaf=True)  # arg163_1
    reader.tensor(buf0, (8, 3), storage_offset=8535, is_leaf=True)  # arg164_1
    reader.tensor(buf0, (11, 3), storage_offset=8571, is_leaf=True)  # arg165_1
    reader.tensor(buf0, (11, 3), storage_offset=8604, is_leaf=True)  # arg166_1
    reader.tensor(buf0, (8, 3), storage_offset=8637, is_leaf=True)  # arg167_1
    reader.tensor(buf0, (11, 3), storage_offset=8682, is_leaf=True)  # arg168_1
    reader.tensor(buf0, (7, 3), storage_offset=8811, is_leaf=True)  # arg169_1
    reader.tensor(buf0, (7, 3), storage_offset=8859, is_leaf=True)  # arg170_1
    reader.tensor(buf0, (8, 3), storage_offset=8913, is_leaf=True)  # arg171_1
    reader.tensor(buf0, (7, 3), storage_offset=8937, is_leaf=True)  # arg172_1
    reader.tensor(buf0, (11, 3), storage_offset=8994, is_leaf=True)  # arg173_1
    reader.tensor(buf0, (8, 3), storage_offset=9027, is_leaf=True)  # arg174_1
    buf1 = reader.storage(None, 1778112, device=device(type='cuda', index=0))
    reader.tensor(buf1, (49, 3024, 3), is_leaf=True)  # arg175_1
    buf2 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf2, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg176_1
    buf3 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf3, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg177_1
    buf4 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf4, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg178_1
    buf5 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf5, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg179_1
    buf6 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf6, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg180_1
    buf7 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf7, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg181_1
    buf8 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf8, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg182_1
    buf9 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf9, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg183_1
    buf10 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf10, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg184_1
    buf11 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf11, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg185_1
    buf12 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf12, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg186_1
    buf13 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf13, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg187_1
    buf14 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf14, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg188_1
    buf15 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf15, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg189_1
    buf16 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf16, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg190_1
    buf17 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf17, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg191_1
    buf18 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf18, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg192_1
    buf19 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf19, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg193_1
    buf20 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf20, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg194_1
    buf21 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf21, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg195_1
    buf22 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf22, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg196_1
    buf23 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf23, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg197_1
    buf24 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf24, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg198_1
    buf25 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf25, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg199_1
    buf26 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf26, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg200_1
    buf27 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf27, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg201_1
    buf28 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf28, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg202_1
    buf29 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf29, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg203_1
    buf30 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf30, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg204_1
    buf31 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf31, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg205_1
    buf32 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf32, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg206_1
    buf33 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf33, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg207_1
    buf34 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf34, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg208_1
    buf35 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf35, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg209_1
    buf36 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf36, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg210_1
    buf37 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf37, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg211_1
    buf38 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf38, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg212_1
    buf39 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf39, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg213_1
    buf40 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf40, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg214_1
    buf41 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf41, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg215_1
    buf42 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf42, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg216_1
    buf43 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf43, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg217_1
    buf44 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf44, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg218_1
    buf45 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf45, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg219_1
    buf46 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf46, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg220_1
    buf47 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf47, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg221_1
    buf48 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf48, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg222_1
    buf49 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf49, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg223_1
    buf50 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf50, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg224_1
    buf51 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf51, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg225_1
    buf52 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf52, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg226_1
    buf53 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf53, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg227_1
    buf54 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf54, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg228_1
    buf55 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf55, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg229_1
    buf56 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf56, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg230_1
    buf57 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf57, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg231_1
    buf58 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf58, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg232_1
    buf59 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf59, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg233_1
    buf60 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf60, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg234_1
    buf61 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf61, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg235_1
    buf62 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf62, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg236_1
    buf63 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf63, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg237_1
    buf64 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf64, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg238_1
    buf65 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf65, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg239_1
    buf66 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf66, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg240_1
    buf67 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf67, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg241_1
    buf68 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf68, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg242_1
    buf69 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf69, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg243_1
    buf70 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf70, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg244_1
    buf71 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf71, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg245_1
    buf72 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf72, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg246_1
    buf73 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf73, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg247_1
    buf74 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf74, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg248_1
    buf75 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf75, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg249_1
    buf76 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf76, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg250_1
    buf77 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf77, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg251_1
    buf78 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf78, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg252_1
    buf79 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf79, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg253_1
    buf80 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf80, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg254_1
    buf81 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf81, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg255_1
    buf82 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf82, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg256_1
    buf83 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf83, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg257_1
    buf84 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf84, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg258_1
    buf85 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf85, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg259_1
    buf86 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf86, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg260_1
    buf87 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf87, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg261_1
    buf88 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf88, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg262_1
    buf89 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf89, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg263_1
    buf90 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf90, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg264_1
    buf91 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf91, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg265_1
    buf92 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf92, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg266_1
    buf93 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf93, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg267_1
    buf94 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf94, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg268_1
    buf95 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf95, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg269_1
    buf96 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf96, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg270_1
    buf97 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf97, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg271_1
    buf98 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf98, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg272_1
    buf99 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf99, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg273_1
    buf100 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf100, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg274_1
    buf101 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf101, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg275_1
    buf102 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf102, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg276_1
    buf103 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf103, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg277_1
    buf104 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf104, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg278_1
    buf105 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf105, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg279_1
    buf106 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf106, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg280_1
    buf107 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf107, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg281_1
    buf108 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf108, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg282_1
    buf109 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf109, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg283_1
    buf110 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf110, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg284_1
    buf111 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf111, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg285_1
    buf112 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf112, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg286_1
    buf113 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf113, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg287_1
    buf114 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf114, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg288_1
    buf115 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf115, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg289_1
    buf116 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf116, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg290_1
    buf117 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf117, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg291_1
    buf118 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf118, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg292_1
    buf119 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf119, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg293_1
    buf120 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf120, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg294_1
    buf121 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf121, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg295_1
    buf122 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf122, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg296_1
    buf123 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf123, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg297_1
    buf124 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf124, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg298_1
    buf125 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf125, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg299_1
    buf126 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf126, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg300_1
    buf127 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf127, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg301_1
    buf128 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf128, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg302_1
    buf129 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf129, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg303_1
    buf130 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf130, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg304_1
    buf131 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf131, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg305_1
    buf132 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf132, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg306_1
    buf133 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf133, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg307_1
    buf134 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf134, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg308_1
    buf135 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf135, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg309_1
    buf136 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf136, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg310_1
    buf137 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf137, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg311_1
    buf138 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf138, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg312_1
    buf139 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf139, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg313_1
    buf140 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf140, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg314_1
    buf141 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf141, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg315_1
    buf142 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf142, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg316_1
    buf143 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf143, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg317_1
    buf144 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf144, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg318_1
    buf145 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf145, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg319_1
    buf146 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf146, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg320_1
    buf147 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf147, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg321_1
    buf148 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf148, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg322_1
    buf149 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf149, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg323_1
    buf150 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf150, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg324_1
    buf151 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf151, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg325_1
    buf152 = reader.storage(None, 192, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf152, (2, 12), (1, 2), dtype=torch.int64, is_leaf=True)  # arg326_1
    buf153 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf153, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg327_1
    buf154 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf154, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg328_1
    buf155 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf155, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg329_1
    buf156 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf156, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg330_1
    buf157 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf157, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg331_1
    buf158 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf158, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg332_1
    buf159 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf159, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg333_1
    buf160 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf160, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg334_1
    buf161 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf161, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg335_1
    buf162 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf162, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg336_1
    buf163 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf163, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg337_1
    buf164 = reader.storage(None, 144, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf164, (2, 9), (1, 2), dtype=torch.int64, is_leaf=True)  # arg338_1
    buf165 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf165, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg339_1
    buf166 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf166, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg340_1
    buf167 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf167, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg341_1
    buf168 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf168, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg342_1
    buf169 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf169, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg343_1
    buf170 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf170, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg344_1
    buf171 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf171, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg345_1
    buf172 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf172, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg346_1
    buf173 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf173, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg347_1
    buf174 = reader.storage(None, 112, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf174, (2, 7), (1, 2), dtype=torch.int64, is_leaf=True)  # arg348_1
    buf175 = reader.storage(None, 176, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf175, (2, 11), (1, 2), dtype=torch.int64, is_leaf=True)  # arg349_1
    buf176 = reader.storage(None, 128, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf176, (2, 8), (1, 2), dtype=torch.int64, is_leaf=True)  # arg350_1
    buf177 = reader.storage(None, 3024, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=5, is_leaf=True)  # arg351_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=22, is_leaf=True)  # arg352_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=33, is_leaf=True)  # arg353_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=44, is_leaf=True)  # arg354_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=53, is_leaf=True)  # arg355_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=68, is_leaf=True)  # arg356_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=79, is_leaf=True)  # arg357_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=99, is_leaf=True)  # arg358_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=110, is_leaf=True)  # arg359_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=121, is_leaf=True)  # arg360_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=128, is_leaf=True)  # arg361_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=139, is_leaf=True)  # arg362_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=147, is_leaf=True)  # arg363_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=155, is_leaf=True)  # arg364_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=169, is_leaf=True)  # arg365_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=188, is_leaf=True)  # arg366_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=202, is_leaf=True)  # arg367_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=218, is_leaf=True)  # arg368_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=229, is_leaf=True)  # arg369_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=237, is_leaf=True)  # arg370_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=248, is_leaf=True)  # arg371_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=259, is_leaf=True)  # arg372_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=266, is_leaf=True)  # arg373_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=273, is_leaf=True)  # arg374_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=284, is_leaf=True)  # arg375_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=319, is_leaf=True)  # arg376_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=337, is_leaf=True)  # arg377_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=369, is_leaf=True)  # arg378_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=412, is_leaf=True)  # arg379_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=425, is_leaf=True)  # arg380_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=434, is_leaf=True)  # arg381_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=482, is_leaf=True)  # arg382_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=491, is_leaf=True)  # arg383_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=500, is_leaf=True)  # arg384_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=531, is_leaf=True)  # arg385_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=553, is_leaf=True)  # arg386_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=579, is_leaf=True)  # arg387_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=590, is_leaf=True)  # arg388_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=602, is_leaf=True)  # arg389_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=610, is_leaf=True)  # arg390_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=618, is_leaf=True)  # arg391_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=645, is_leaf=True)  # arg392_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=663, is_leaf=True)  # arg393_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=689, is_leaf=True)  # arg394_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=718, is_leaf=True)  # arg395_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=726, is_leaf=True)  # arg396_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=746, is_leaf=True)  # arg397_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=779, is_leaf=True)  # arg398_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=790, is_leaf=True)  # arg399_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=852, is_leaf=True)  # arg400_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=865, is_leaf=True)  # arg401_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=874, is_leaf=True)  # arg402_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=885, is_leaf=True)  # arg403_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=893, is_leaf=True)  # arg404_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=901, is_leaf=True)  # arg405_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=914, is_leaf=True)  # arg406_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=956, is_leaf=True)  # arg407_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=964, is_leaf=True)  # arg408_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=972, is_leaf=True)  # arg409_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1009, is_leaf=True)  # arg410_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1025, is_leaf=True)  # arg411_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1037, is_leaf=True)  # arg412_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1048, is_leaf=True)  # arg413_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1072, is_leaf=True)  # arg414_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1090, is_leaf=True)  # arg415_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=1102, is_leaf=True)  # arg416_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1124, is_leaf=True)  # arg417_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1132, is_leaf=True)  # arg418_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=1143, is_leaf=True)  # arg419_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1159, is_leaf=True)  # arg420_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1178, is_leaf=True)  # arg421_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=1193, is_leaf=True)  # arg422_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1205, is_leaf=True)  # arg423_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1213, is_leaf=True)  # arg424_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1233, is_leaf=True)  # arg425_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1245, is_leaf=True)  # arg426_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1256, is_leaf=True)  # arg427_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1274, is_leaf=True)  # arg428_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1281, is_leaf=True)  # arg429_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1288, is_leaf=True)  # arg430_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1300, is_leaf=True)  # arg431_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1331, is_leaf=True)  # arg432_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1349, is_leaf=True)  # arg433_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1356, is_leaf=True)  # arg434_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1367, is_leaf=True)  # arg435_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1382, is_leaf=True)  # arg436_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1393, is_leaf=True)  # arg437_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1404, is_leaf=True)  # arg438_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1415, is_leaf=True)  # arg439_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1436, is_leaf=True)  # arg440_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1443, is_leaf=True)  # arg441_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=1513, is_leaf=True)  # arg442_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1525, is_leaf=True)  # arg443_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1540, is_leaf=True)  # arg444_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=1554, is_leaf=True)  # arg445_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1571, is_leaf=True)  # arg446_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1606, is_leaf=True)  # arg447_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1617, is_leaf=True)  # arg448_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1636, is_leaf=True)  # arg449_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=1655, is_leaf=True)  # arg450_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1687, is_leaf=True)  # arg451_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1698, is_leaf=True)  # arg452_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1716, is_leaf=True)  # arg453_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1752, is_leaf=True)  # arg454_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=1784, is_leaf=True)  # arg455_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1796, is_leaf=True)  # arg456_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1874, is_leaf=True)  # arg457_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1902, is_leaf=True)  # arg458_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1923, is_leaf=True)  # arg459_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1934, is_leaf=True)  # arg460_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=1942, is_leaf=True)  # arg461_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1953, is_leaf=True)  # arg462_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=1961, is_leaf=True)  # arg463_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=1969, is_leaf=True)  # arg464_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=1981, is_leaf=True)  # arg465_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2007, is_leaf=True)  # arg466_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2014, is_leaf=True)  # arg467_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=2028, is_leaf=True)  # arg468_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2050, is_leaf=True)  # arg469_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2075, is_leaf=True)  # arg470_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2098, is_leaf=True)  # arg471_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2131, is_leaf=True)  # arg472_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2153, is_leaf=True)  # arg473_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2178, is_leaf=True)  # arg474_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2186, is_leaf=True)  # arg475_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2197, is_leaf=True)  # arg476_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2248, is_leaf=True)  # arg477_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2262, is_leaf=True)  # arg478_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=2270, is_leaf=True)  # arg479_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=2279, is_leaf=True)  # arg480_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2288, is_leaf=True)  # arg481_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2322, is_leaf=True)  # arg482_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2333, is_leaf=True)  # arg483_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2341, is_leaf=True)  # arg484_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2349, is_leaf=True)  # arg485_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2357, is_leaf=True)  # arg486_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2364, is_leaf=True)  # arg487_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2406, is_leaf=True)  # arg488_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2439, is_leaf=True)  # arg489_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2455, is_leaf=True)  # arg490_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2471, is_leaf=True)  # arg491_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2501, is_leaf=True)  # arg492_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2530, is_leaf=True)  # arg493_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2537, is_leaf=True)  # arg494_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=2544, is_leaf=True)  # arg495_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2569, is_leaf=True)  # arg496_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2577, is_leaf=True)  # arg497_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2592, is_leaf=True)  # arg498_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2603, is_leaf=True)  # arg499_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2647, is_leaf=True)  # arg500_1
    reader.tensor(buf177, (12,), dtype=torch.bool, storage_offset=2655, is_leaf=True)  # arg501_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2675, is_leaf=True)  # arg502_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2683, is_leaf=True)  # arg503_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2694, is_leaf=True)  # arg504_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2723, is_leaf=True)  # arg505_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2730, is_leaf=True)  # arg506_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=2737, is_leaf=True)  # arg507_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2746, is_leaf=True)  # arg508_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2770, is_leaf=True)  # arg509_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2778, is_leaf=True)  # arg510_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2794, is_leaf=True)  # arg511_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2802, is_leaf=True)  # arg512_1
    reader.tensor(buf177, (9,), dtype=torch.bool, storage_offset=2825, is_leaf=True)  # arg513_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2834, is_leaf=True)  # arg514_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2845, is_leaf=True)  # arg515_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2857, is_leaf=True)  # arg516_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2868, is_leaf=True)  # arg517_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2879, is_leaf=True)  # arg518_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2894, is_leaf=True)  # arg519_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2937, is_leaf=True)  # arg520_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2953, is_leaf=True)  # arg521_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=2971, is_leaf=True)  # arg522_1
    reader.tensor(buf177, (7,), dtype=torch.bool, storage_offset=2979, is_leaf=True)  # arg523_1
    reader.tensor(buf177, (11,), dtype=torch.bool, storage_offset=2998, is_leaf=True)  # arg524_1
    reader.tensor(buf177, (8,), dtype=torch.bool, storage_offset=3009, is_leaf=True)  # arg525_1
    buf178 = reader.storage(None, 1185408, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf178, (49, 3024), dtype=torch.int64, is_leaf=True)  # arg526_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)