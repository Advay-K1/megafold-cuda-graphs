# AOT ID: ['123_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /tmp/mf_real_inductor_3855572/ou/couqs7zovlzlx7jdb4upux7g6gr73xl3wibv6nw6thgg5hvr43uq.py
# Topologically Sorted Source Nodes: [getitem, invert, true_coords, getitem_1, invert_1, pred_coords, sub, square, sq_diff], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill, aten.sub, aten.pow, aten.sum]
# Source node to ATen node mapping:
#   getitem => unsqueeze
#   getitem_1 => unsqueeze_1
#   invert => bitwise_not
#   invert_1 => bitwise_not_1
#   pred_coords => full_default_1, where_1
#   sq_diff => sum_1
#   square => pow_1
#   sub => sub
#   true_coords => full_default, where
# Graph fragment:
#   %arg2_1 : Tensor "b8[49, 2891][2891, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %unsqueeze : Tensor "b8[49, 2891, 1][2891, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, 2), kwargs = {})
#   %bitwise_not : Tensor "b8[49, 2891, 1][2891, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze,), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %arg1_1), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[49, 2891, 1][2891, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, 2), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[49, 2891, 1][2891, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_1,), kwargs = {})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not_1, %full_default_1, %arg0_1), kwargs = {})
#   %sub : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where, %where_1), kwargs = {})
#   %pow_1 : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub, 2), kwargs = {})
#   %sum_1 : Tensor "f32[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1, -2]), kwargs = {})
#   return %buf0
triton_red_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_0 = async_compile.triton('triton_red_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 128, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 784, 'r0_': 3541475}}
)
@triton.jit
def triton_red_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 98
    r0_numel = 4337
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 2)
    x1 = xindex // 2
    _tmp15 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = r0_2 + 4337*x0
        tmp1 = tl.full([1, 1], 8673, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (2891*x1 + ((((r0_2 + 4337*x0) // 3) % 2891))), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
        tmp4 = tmp3 == 0
        tmp5 = tl.load(in_ptr1 + (8673*x1 + (((r0_2 + 4337*x0) % 8673))), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
        tmp6 = 0.0
        tmp7 = tl.where(tmp4, tmp6, tmp5)
        tmp8 = tl.load(in_ptr2 + (8673*x1 + (((r0_2 + 4337*x0) % 8673))), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
        tmp9 = tl.where(tmp4, tmp6, tmp8)
        tmp10 = tmp7 - tmp9
        tmp11 = tmp10 * tmp10
        tmp12 = tl.full(tmp11.shape, 0, tmp11.dtype)
        tmp13 = tl.where(tmp2, tmp11, tmp12)
        tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
        tmp16 = _tmp15 + tmp14
        _tmp15 = tl.where(r0_mask & xmask, tmp16, _tmp15)
    tmp15 = tl.sum(_tmp15, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp15, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/dl/cdlgrln3iwfqogmgnizoualqcnrtbgumh3qkuyi3yillytwyv6l2.py
# Topologically Sorted Source Nodes: [getitem, invert, true_coords, getitem_1, invert_1, pred_coords, sub, square, sq_diff], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill, aten.sub, aten.pow, aten.sum]
# Source node to ATen node mapping:
#   getitem => unsqueeze
#   getitem_1 => unsqueeze_1
#   invert => bitwise_not
#   invert_1 => bitwise_not_1
#   pred_coords => full_default_1, where_1
#   sq_diff => sum_1
#   square => pow_1
#   sub => sub
#   true_coords => full_default, where
# Graph fragment:
#   %buf0 : Tensor "f32[49, 2][2, 1]cuda:0" = PlaceHolder[target=buf0]
#   %unsqueeze : Tensor "b8[49, 2891, 1][2891, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, 2), kwargs = {})
#   %bitwise_not : Tensor "b8[49, 2891, 1][2891, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze,), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %arg1_1), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[49, 2891, 1][2891, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, 2), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[49, 2891, 1][2891, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_1,), kwargs = {})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not_1, %full_default_1, %arg0_1), kwargs = {})
#   %sub : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where, %where_1), kwargs = {})
#   %pow_1 : Tensor "f32[49, 2891, 3][8673, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub, 2), kwargs = {})
#   %sum_1 : Tensor "f32[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1, -2]), kwargs = {})
#   return %sum_1
triton_per_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_1 = async_compile.triton('triton_per_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 2},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 392, 'r0_': 98}}
)
@triton.jit
def triton_per_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 2*x0), xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/y2/cy2lburnv64dxk2bjxnw6a6a3mobtfms6mns5j4ec6sddxekuwnb.py
# Topologically Sorted Source Nodes: [sum_2, msd, msd_1, add, sqrt], Original ATen: [aten.sum, aten.div, aten.nan_to_num, aten.add, aten.sqrt]
# Source node to ATen node mapping:
#   add => add
#   msd => div
#   msd_1 => eq, eq_1, full_default_2, full_default_3, full_default_4, isnan, where_2, where_3, where_4
#   sqrt => sqrt
#   sum_2 => sum_2
# Graph fragment:
#   %arg2_1 : Tensor "b8[49, 2891][2891, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %sum_1 : Tensor "f32[49][1]cuda:0" = PlaceHolder[target=sum_1]
#   %sum_2 : Tensor "i64[49][1]cuda:0" = PlaceHolder[target=sum_2]
#   %sum_2 : Tensor "i64[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%arg2_1, [-1]), kwargs = {})
#   %div : Tensor "f32[49][1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, %sum_2), kwargs = {})
#   %eq_1 : Tensor "b8[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%div, inf), kwargs = {})
#   %full_default_4 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq : Tensor "b8[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%div, -inf), kwargs = {})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : Tensor "b8[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%div,), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 100000000.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "f32[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_2, %div), kwargs = {})
#   %where_3 : Tensor "f32[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq, %full_default_3, %where_2), kwargs = {})
#   %where_4 : Tensor "f32[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_1, %full_default_4, %where_3), kwargs = {})
#   %add : Tensor "f32[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%where_4, 1e-06), kwargs = {})
#   %sqrt : Tensor "f32[49][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%add,), kwargs = {})
#   return %sum_2,%sqrt
triton_red_fused_add_div_nan_to_num_sqrt_sum_2 = async_compile.triton('triton_red_fused_add_div_nan_to_num_sqrt_sum_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 4096},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_div_nan_to_num_sqrt_sum_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 588, 'r0_': 141659}}
)
@triton.jit
def triton_red_fused_add_div_nan_to_num_sqrt_sum_2(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 2891
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.int64)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 2891*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.int1)
        tmp1 = tmp0.to(tl.int64)
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask & xmask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tmp5 = tl.load(in_out_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tmp3.to(tl.float32)
    tmp7 = (tmp5 / tmp6)
    tmp8 = float("inf")
    tmp9 = tmp7 == tmp8
    tmp10 = float("-inf")
    tmp11 = tmp7 == tmp10
    tmp12 = libdevice.isnan(tmp7).to(tl.int1)
    tmp13 = 100000000.0
    tmp14 = tl.where(tmp12, tmp13, tmp7)
    tmp15 = -3.4028234663852886e+38
    tmp16 = tl.where(tmp11, tmp15, tmp14)
    tmp17 = 3.4028234663852886e+38
    tmp18 = tl.where(tmp9, tmp17, tmp16)
    tmp19 = 1e-06
    tmp20 = tmp18 + tmp19
    tmp21 = tl.sqrt_rn(tmp20)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp21, xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1 = args
        args.clear()
        assert_size_stride(arg0_1, (49, 2891, 3), (8673, 3, 1))
        assert_size_stride(arg1_1, (49, 2891, 3), (8673, 3, 1))
        assert_size_stride(arg2_1, (49, 2891), (2891, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((49, 2), (2, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, invert, true_coords, getitem_1, invert_1, pred_coords, sub, square, sq_diff], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill, aten.sub, aten.pow, aten.sum]
            # [Provenance debug handles] triton_red_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_0:1
            stream0 = get_raw_stream(0)
            triton_red_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_0.run(arg2_1, arg1_1, arg0_1, buf0, 98, 4337, stream=stream0)
            del arg1_1
            buf1 = empty_strided_cuda((49, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, invert, true_coords, getitem_1, invert_1, pred_coords, sub, square, sq_diff], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill, aten.sub, aten.pow, aten.sum]
            # [Provenance debug handles] triton_per_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_1:2
            stream0 = get_raw_stream(0)
            triton_per_fused_bitwise_not_masked_fill_pow_sub_sum_unsqueeze_1.run(buf0, buf1, 49, 2, stream=stream0)
            del buf0
            buf3 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [sum_2, msd, msd_1, add, sqrt], Original ATen: [aten.sum, aten.div, aten.nan_to_num, aten.add, aten.sqrt]
            # [Provenance debug handles] triton_red_fused_add_div_nan_to_num_sqrt_sum_2:3
            stream0 = get_raw_stream(0)
            triton_red_fused_add_div_nan_to_num_sqrt_sum_2.run(buf3, arg2_1, 49, 2891, stream=stream0)
            del arg2_1
        return (buf3, arg0_1, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((49, 2891, 3), (8673, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((49, 2891, 3), (8673, 3, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((49, 2891), (2891, 1), device='cuda:0', dtype=torch.bool)
    fn = lambda: call([arg0_1, arg1_1, arg2_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
