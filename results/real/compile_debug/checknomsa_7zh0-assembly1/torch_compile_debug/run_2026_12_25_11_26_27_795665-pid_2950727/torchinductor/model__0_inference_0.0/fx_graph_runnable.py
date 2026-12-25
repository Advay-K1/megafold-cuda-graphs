
import os
os.environ['TORCH_COMPILE_DEBUG_DIR'] = 'profiling/results/real/compile_debug/checknomsa_7zh0-assembly1'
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
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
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
torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.constant_args={0: {'X_row_stride': 16, 'Mean_row_stride': 1, 'RSTD_row_stride': 1, 'K': 16, 'eps': 1e-05, 'BLOCK_SIZE': 16}}

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    
    
    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1):
        ge = torch.ops.aten.ge.Scalar(arg0_1, 0)
        bitwise_not = torch.ops.aten.bitwise_not.default(ge)
        full_default = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(bitwise_not, full_default, arg0_1);  bitwise_not = full_default = arg0_1 = None
        bitwise_and = torch.ops.aten.bitwise_and.Scalar(ge, 0)
        ge_1 = torch.ops.aten.ge.Tensor(arg1_1, bitwise_and);  bitwise_and = None
        bitwise_not_1 = torch.ops.aten.bitwise_not.default(ge_1)
        full_default_1 = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1 = torch.ops.aten.where.self(bitwise_not_1, full_default_1, arg1_1);  bitwise_not_1 = full_default_1 = arg1_1 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Scalar(ge, 0)
        ge_2 = torch.ops.aten.ge.Tensor(arg2_1, bitwise_and_1);  bitwise_and_1 = None
        bitwise_not_2 = torch.ops.aten.bitwise_not.default(ge_2)
        full_default_2 = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2 = torch.ops.aten.where.self(bitwise_not_2, full_default_2, arg2_1);  bitwise_not_2 = full_default_2 = arg2_1 = None
        full = torch.ops.aten.full.default([1, 384], 1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  full = None
        full_default_3 = torch.ops.aten.full.default([1, 384], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ge_3 = torch.ops.aten.ge.Scalar(arg3_1, 0)
        logical_not = torch.ops.aten.logical_not.default(ge_3);  ge_3 = None
        any_1 = torch.ops.aten.any.dim(logical_not, -1);  logical_not = None
        logical_not_1 = torch.ops.aten.logical_not.default(any_1);  any_1 = None
        bitwise_and_2 = torch.ops.aten.bitwise_and.Tensor(full_default_3, logical_not_1);  full_default_3 = logical_not_1 = None
        bitwise_and_3 = torch.ops.aten.bitwise_and.Tensor(bitwise_and_2, ge);  bitwise_and_2 = ge = None
        unsqueeze = torch.ops.aten.unsqueeze.default(bitwise_and_3, -1)
        bitwise_not_3 = torch.ops.aten.bitwise_not.default(unsqueeze);  unsqueeze = None
        full_default_4 = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_3 = torch.ops.aten.where.self(bitwise_not_3, full_default_4, arg3_1);  bitwise_not_3 = full_default_4 = arg3_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(where, [-1])
        iota = torch.ops.prims.iota.default(3024, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(sum_1, -1);  sum_1 = None
        lt = torch.ops.aten.lt.Tensor(unsqueeze_1, unsqueeze_2);  unsqueeze_1 = unsqueeze_2 = None
        bitwise_not_4 = torch.ops.aten.bitwise_not.default(arg4_1);  arg4_1 = None
        bitwise_and_4 = torch.ops.aten.bitwise_and.Tensor(lt, bitwise_not_4);  lt = bitwise_not_4 = None
        return (where, bitwise_and_4, where_3, bitwise_and_3, where_2, where_1, ge_1, ge_2)
        
def load_args(reader):
    buf0 = reader.storage(None, 3072, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (1, 384), dtype=torch.int64, is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 3072, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf1, (1, 384), dtype=torch.int64, is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 3072, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf2, (1, 384), dtype=torch.int64, is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 9216, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf3, (1, 384, 3), dtype=torch.int64, is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 3024, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf4, (1, 3024), dtype=torch.bool, is_leaf=True)  # arg4_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)