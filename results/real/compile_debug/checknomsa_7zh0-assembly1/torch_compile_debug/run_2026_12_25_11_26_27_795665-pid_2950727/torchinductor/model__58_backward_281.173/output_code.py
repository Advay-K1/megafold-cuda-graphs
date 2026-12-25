# AOT ID: ['58_backward']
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


# kernel path: /tmp/mf_real_inductor_3857048/n7/cn7gjyemnbhf2m4qbgwb3hxgpjav27iatu6jsnzcjs7sgs7yenrb.py
# Topologically Sorted Source Nodes: [single_repr_1], Original ATen: [aten.native_layer_norm]
# Source node to ATen node mapping:
#   single_repr_1 => add_1, mul, mul_1, sub
# Graph fragment:
#   %cat : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=cat]
#   %getitem_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_3 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_4 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_4]
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_3), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_4), kwargs = {})
#   return %add_1
triton_poi_fused_native_layer_norm_0 = async_compile.triton('triton_poi_fused_native_layer_norm_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_native_layer_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3697416}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 307584
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 801
    x0 = (xindex % 801)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tl.store(out_ptr0 + (x2), tmp8, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/dv/cdvbgooelozc6i7jthieqbx6iol6qu4w3khn2mgfqm7ccmskhimq.py
# Topologically Sorted Source Nodes: [view_20, permute_8, ], Original ATen: [aten.view, aten.t, aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_3
#   permute_8 => permute_8
#   view_20 => view_20
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %view_20 : Tensor "f32[1536, 801][801, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%tangents_1, [1536, 801]), kwargs = {})
#   %permute_8 : Tensor "f32[801, 1536][1, 801]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_20, [1, 0]), kwargs = {})
#   %constant_pad_nd_default_3 : Tensor "f32[804, 1536][1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_8, [0, 0, 0, 3]), kwargs = {})
#   return %constant_pad_nd_default_3
triton_poi_fused_mm_t_view_1 = async_compile.triton('triton_poi_fused_mm_t_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_t_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 14800896}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_t_view_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1234944
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 804)
    x1 = xindex // 804
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 801, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x0 + 801*x1), tmp2 & xmask, other=0.0)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/h4/ch46he4ardtgbp6vr36t4ldrnd7c63526dpq45ez2z3zksdvbk7x.py
# Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_4
# Graph fragment:
#   %getitem_9 : Tensor "f32[1536, 1602][1602, 1]cuda:0" = PlaceHolder[target=getitem_9]
#   %constant_pad_nd_default_4 : Tensor "f32[1536, 1604][1604, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%getitem_9, [0, 2, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default_4
triton_poi_fused_mm_2 = async_compile.triton('triton_poi_fused_mm_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 29552640}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2463744
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 1604)
    x1 = xindex // 1604
    tmp0 = x0
    tmp1 = tl.full([1], 1602, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x0 + 1602*x1), tmp2 & xmask, other=0.0)
    tl.store(out_ptr0 + (x0 + 1632*x1), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/zn/cznmoytflr4aqvac2vaydxunrm6xm6moqabyucojvnndohbhenbv.py
# Topologically Sorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
#    => triton_kernel_wrapper_mutation_1
# Graph fragment:
#   %mm_default_3 : Tensor "f32[1536, 3204][3232, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %triton_kernel_wrapper_mutation_1 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 57, constant_args_idx: 53, grid: [(1536, 1, 1)], tma_descriptor_metadata: {}, kwargs: {dy_ptr: %mm_6, x_ptr: %mm_default_3, dx_ptr: %empty_2}})
#   return %buf5
triton_poi_fused_3 = async_compile.triton('triton_poi_fused_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 59056128}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4921344
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3204)
    x1 = xindex // 3204
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3232*x1), xmask)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# Original path: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:133
_swiglu_backward_kernel_0 = async_compile.triton('_swiglu_backward_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[{'num_warps': 8, 'num_stages': 3}],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'kernel_name': '_swiglu_backward_kernel_0', 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'dy_ptr': '*fp32', 'x_ptr': '*fp32', 'dx_ptr': '*fp32', 'stride': 'i32', 'D': 'constexpr', 'BLOCK_SIZE': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'D': 1602, 'BLOCK_SIZE': 2048}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    filename=__file__,
    custom_kernel=True,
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
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/7f/c7fjd3gw6wuantkh3nnxpw3k77lygyzcf2zx52m5l2xpvzp5ubk6.py
# Topologically Sorted Source Nodes: [view_28, mul_16, sum_3, sum_4], Original ATen: [aten.view, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   mul_16 => mul_16
#   sum_3 => sum_3
#   sum_4 => sum_4
#   view_28 => view_28
# Graph fragment:
#   %mm_8 : Tensor "f32[1536, 801][801, 1]cuda:0" = PlaceHolder[target=mm_8]
#   %mul_8 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=mul_8]
#   %view_28 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [4, 384, 801]), kwargs = {})
#   %mul_16 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_28, %mul_8), kwargs = {})
#   %sum_3 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_16, [0, 1]), kwargs = {})
#   %sum_4 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_28, [0, 1]), kwargs = {})
#   return %buf11,%buf13
triton_red_fused_native_layer_norm_backward_view_4 = async_compile.triton('triton_red_fused_native_layer_norm_backward_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_native_layer_norm_backward_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 9996480, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_native_layer_norm_backward_view_4(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 9612
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 801)
    x1 = xindex // 801
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 801*r0_2 + 102528*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (x0 + 801*r0_2 + 102528*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tmp0 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
        tmp6 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp4, xmask)
    tl.store(out_ptr1 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/dh/cdhknp4ixm55wiaqrjfb3xtk2ppakxldknuknigl2zml4tnp4vjx.py
# Topologically Sorted Source Nodes: [view_28, mul_11, mul_12, sum_1, mul_13, sum_2, mul_14, sub_5, sub_6, mul_15, add_11], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.add]
# Source node to ATen node mapping:
#   add_11 => add_11
#   mul_11 => mul_11
#   mul_12 => mul_12
#   mul_13 => mul_13
#   mul_14 => mul_14
#   mul_15 => mul_15
#   sub_5 => sub_5
#   sub_6 => sub_6
#   sum_1 => sum_1
#   sum_2 => sum_2
#   view_28 => view_28
# Graph fragment:
#   %mm_8 : Tensor "f32[1536, 801][801, 1]cuda:0" = PlaceHolder[target=mm_8]
#   %primals_15 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_15]
#   %mul_8 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=mul_8]
#   %tangents_1 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %div_1 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=div_1]
#   %sum_1 : Tensor "f32[4, 384, 1][384, 1, 1536]cuda:0" = PlaceHolder[target=sum_1]
#   %sum_2 : Tensor "f32[4, 384, 1][384, 1, 1536]cuda:0" = PlaceHolder[target=sum_2]
#   %view_28 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [4, 384, 801]), kwargs = {})
#   %mul_11 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_28, %primals_15), kwargs = {})
#   %mul_12 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, 801), kwargs = {})
#   %sum_1 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_11, [2], True), kwargs = {})
#   %mul_13 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, %mul_8), kwargs = {})
#   %sum_2 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_13, [2], True), kwargs = {})
#   %mul_14 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %sum_2), kwargs = {})
#   %sub_5 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_12, %sum_1), kwargs = {})
#   %sub_6 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_5, %mul_14), kwargs = {})
#   %mul_15 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, %sub_6), kwargs = {})
#   %add_11 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_1, %mul_15), kwargs = {})
#   return %sum_1,%sum_2,%add_11
triton_per_fused_add_native_layer_norm_backward_view_5 = async_compile.triton('triton_per_fused_add_native_layer_norm_backward_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_native_layer_norm_backward_view_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6144, 'r0_': 24609924}}
)
@triton.jit
def triton_per_fused_add_native_layer_norm_backward_view_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1536
    r0_numel = 801
    R0_BLOCK: tl.constexpr = 1024
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr1 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp13 = tl.load(in_ptr2 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp14 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp2 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp15 = 801.0
    tmp16 = tmp2 * tmp15
    tmp17 = tmp16 - tmp6
    tmp18 = tmp7 * tmp12
    tmp19 = tmp17 - tmp18
    tmp20 = tmp14 * tmp19
    tmp21 = tmp13 + tmp20
    tl.store(in_out_ptr0 + (r0_1 + 801*x0), tmp21, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/6a/c6aogwbgzajsmjgohamn4w6phi2szq7orxp56u2dyzammjujnn2b.py
# Topologically Sorted Source Nodes: [view_28, mul_16, sum_3], Original ATen: [aten.view, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   mul_16 => mul_16
#   sum_3 => sum_3
#   view_28 => view_28
# Graph fragment:
#   %buf11 : Tensor "f32[801, 12][1, 801]cuda:0" = PlaceHolder[target=buf11]
#   %view_28 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [4, 384, 801]), kwargs = {})
#   %mul_16 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_28, %mul_8), kwargs = {})
#   %sum_3 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_16, [0, 1]), kwargs = {})
#   return %sum_3
triton_per_fused_native_layer_norm_backward_view_6 = async_compile.triton('triton_per_fused_native_layer_norm_backward_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 16},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_native_layer_norm_backward_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 44856, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_native_layer_norm_backward_view_6(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 801
    r0_numel = 12
    R0_BLOCK: tl.constexpr = 16
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 801*r0_1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/pc/cpcozz5j4jgqkp3zajha6ahj323sfjedrugqbav7miinyebfz4kd.py
# Topologically Sorted Source Nodes: [view_37, mul_18, mul_19, sum_5, single_repr_1, , rearrange_1, single_repr_2, layer_norm_2, mul_20, sum_6, mul_21, sub_8, sub_9, div_2, mul_22, add_12], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.native_layer_norm, aten.mm, aten.add]
# Source node to ATen node mapping:
#    => slice_tensor_5
#   add_12 => add_12
#   div_2 => div_2
#   layer_norm_2 => mul_6, sub_2
#   mul_18 => mul_18
#   mul_19 => mul_19
#   mul_20 => mul_20
#   mul_21 => mul_21
#   mul_22 => mul_22
#   rearrange_1 => view_1
#   single_repr_1 => add_1, mul, mul_1, sub
#   single_repr_2 => add_4
#   sub_8 => sub_8
#   sub_9 => sub_9
#   sum_5 => sum_5
#   sum_6 => sum_6
#   view_37 => view_37
# Graph fragment:
#   %mm_12 : Tensor "f32[1536, 801][801, 1]cuda:0" = PlaceHolder[target=mm_12]
#   %primals_11 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_11]
#   %mm_default_5 : Tensor "f32[4, 804][804, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_1]
#   %getitem_5 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_5]
#   %rsqrt_2 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt_2]
#   %add_11 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_11]
#   %sum_5 : Tensor "f32[4, 384, 1][384, 1, 1536]cuda:0" = PlaceHolder[target=sum_5]
#   %sum_6 : Tensor "f32[4, 384, 1][384, 1, 1536]cuda:0" = PlaceHolder[target=sum_6]
#   %view_37 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_12, [4, 384, 801]), kwargs = {})
#   %mul_18 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_37, %primals_11), kwargs = {})
#   %mul_19 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, 801), kwargs = {})
#   %sum_5 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_18, [2], True), kwargs = {})
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_3), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_4), kwargs = {})
#   %slice_tensor_5 : Tensor "f32[4, 801][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default_5, 1, 0, -3), kwargs = {})
#   %view_1 : Tensor "f32[4, 1, 801][804, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor_5, [4, 1, 801]), kwargs = {})
#   %add_4 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %add_1), kwargs = {})
#   %sub_2 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_4, %getitem_5), kwargs = {})
#   %mul_6 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_20 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %mul_6), kwargs = {})
#   %sum_6 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_20, [2], True), kwargs = {})
#   %mul_21 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %sum_6), kwargs = {})
#   %sub_8 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_19, %sum_5), kwargs = {})
#   %sub_9 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_8, %mul_21), kwargs = {})
#   %div_2 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_2, 801), kwargs = {})
#   %mul_22 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_2, %sub_9), kwargs = {})
#   %add_12 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_11, %mul_22), kwargs = {})
#   return %sum_5,%sum_6,%add_12
triton_per_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_7 = async_compile.triton('triton_per_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 12288, 'r0_': 20931732}}
)
@triton.jit
def triton_per_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1536
    r0_numel = 801
    R0_BLOCK: tl.constexpr = 1024
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    x3 = xindex // 384
    x2 = (xindex % 384)
    tmp0 = tl.load(in_ptr0 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (r0_1 + 804*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr3 + (r0_1 + 801*x2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_out_ptr0 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp9 = tmp7 + tmp8
    tmp11 = tmp9 - tmp10
    tmp13 = tmp11 * tmp12
    tmp14 = tmp2 * tmp13
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp17 = tl.where(r0_mask & xmask, tmp15, 0)
    tmp18 = tl.sum(tmp17, 1)[:, None].to(tl.float32)
    tmp20 = 0.0012484394506866417
    tmp21 = tmp12 * tmp20
    tmp22 = 801.0
    tmp23 = tmp2 * tmp22
    tmp24 = tmp23 - tmp6
    tmp25 = tmp13 * tmp18
    tmp26 = tmp24 - tmp25
    tmp27 = tmp21 * tmp26
    tmp28 = tmp19 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 801*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/k6/ck6ynlyfcldljpba4mfmyytamihgots56dljdcj7h7z3xs5qvsak.py
# Topologically Sorted Source Nodes: [view_37, single_repr_1, , rearrange_1, single_repr_2, layer_norm_2, mul_23, sum_7, sum_8], Original ATen: [aten.view, aten.native_layer_norm, aten.mm, aten.add, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#    => slice_tensor_5
#   layer_norm_2 => mul_6, sub_2
#   mul_23 => mul_23
#   rearrange_1 => view_1
#   single_repr_1 => add_1, mul, mul_1, sub
#   single_repr_2 => add_4
#   sum_7 => sum_7
#   sum_8 => sum_8
#   view_37 => view_37
# Graph fragment:
#   %mm_12 : Tensor "f32[1536, 801][801, 1]cuda:0" = PlaceHolder[target=mm_12]
#   %mm_default_5 : Tensor "f32[4, 804][804, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_1]
#   %getitem_5 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_5]
#   %rsqrt_2 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt_2]
#   %view_37 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_12, [4, 384, 801]), kwargs = {})
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_3), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_4), kwargs = {})
#   %slice_tensor_5 : Tensor "f32[4, 801][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default_5, 1, 0, -3), kwargs = {})
#   %view_1 : Tensor "f32[4, 1, 801][804, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor_5, [4, 1, 801]), kwargs = {})
#   %add_4 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %add_1), kwargs = {})
#   %sub_2 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_4, %getitem_5), kwargs = {})
#   %mul_6 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_23 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_37, %mul_6), kwargs = {})
#   %sum_7 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_23, [0, 1]), kwargs = {})
#   %sum_8 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_37, [0, 1]), kwargs = {})
#   return %buf28,%buf30
triton_red_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_8 = async_compile.triton('triton_red_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6318336, 'r0_': 12288}}
)
@triton.jit
def triton_red_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 9612
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 801)
    x1 = xindex // 801
    _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    _tmp13 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 801*r0_2 + 102528*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (x0 + 804*((r0_2 + 128*x1) // 384)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr2 + (x0 + 801*(((r0_2 + 128*x1) % 384))), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr3 + (r0_2 + 128*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp6 = tl.load(in_ptr4 + (r0_2 + 128*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp5 = tmp3 - tmp4
        tmp7 = tmp5 * tmp6
        tmp8 = tmp0 * tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
        tmp12 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp14 = _tmp13 + tmp12
        _tmp13 = tl.where(r0_mask & xmask, tmp14, _tmp13)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tmp13 = tl.sum(_tmp13, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp10, xmask)
    tl.store(out_ptr1 + (x3), tmp13, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/g5/cg5cyjmxv6bwkuys5a7o54wygusly5fzlnfdzm5o5vkthoynxjdb.py
# Topologically Sorted Source Nodes: [single_repr_1, sum_10, mul_36, sum_17, sum_18], Original ATen: [aten.native_layer_norm, aten.sum, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   mul_36 => mul_36
#   single_repr_1 => mul, sub
#   sum_10 => sum_10
#   sum_17 => sum_17
#   sum_18 => sum_18
# Graph fragment:
#   %add_12 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_12]
#   %cat : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=cat]
#   %getitem_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %sum_10 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_12, [0], True), kwargs = {})
#   %mul_36 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_10, %mul), kwargs = {})
#   %sum_17 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_36, [0, 1]), kwargs = {})
#   %sum_18 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%sum_10, [0, 1]), kwargs = {})
#   return %buf44,%buf46
triton_red_fused_native_layer_norm_native_layer_norm_backward_sum_9 = async_compile.triton('triton_red_fused_native_layer_norm_native_layer_norm_backward_sum_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_native_layer_norm_native_layer_norm_backward_sum_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6190128, 'r0_': 3072}}
)
@triton.jit
def triton_red_fused_native_layer_norm_native_layer_norm_backward_sum_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 2403
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 801)
    x1 = xindex // 801
    _tmp14 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    _tmp17 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 801*r0_2 + 102528*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr0 + (307584 + x0 + 801*r0_2 + 102528*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr0 + (615168 + x0 + 801*r0_2 + 102528*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp5 = tl.load(in_ptr0 + (922752 + x0 + 801*r0_2 + 102528*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp7 = tl.load(in_ptr1 + (x0 + 801*r0_2 + 102528*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp8 = tl.load(in_ptr2 + (r0_2 + 128*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp10 = tl.load(in_ptr3 + (r0_2 + 128*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp6 = tmp4 + tmp5
        tmp9 = tmp7 - tmp8
        tmp11 = tmp9 * tmp10
        tmp12 = tmp6 * tmp11
        tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
        tmp15 = _tmp14 + tmp13
        _tmp14 = tl.where(r0_mask & xmask, tmp15, _tmp14)
        tmp16 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp18 = _tmp17 + tmp16
        _tmp17 = tl.where(r0_mask & xmask, tmp18, _tmp17)
    tmp14 = tl.sum(_tmp14, 1)[:, None]
    tmp17 = tl.sum(_tmp17, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp14, xmask)
    tl.store(out_ptr1 + (x3), tmp17, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/vy/cvyrqjbkxjeakb7f4kfderwd3ejd54qrfjzxc6pnlkja5mycnnue.py
# Topologically Sorted Source Nodes: [single_repr_1, sum_10, mul_36, sum_17], Original ATen: [aten.native_layer_norm, aten.sum, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   mul_36 => mul_36
#   single_repr_1 => mul, sub
#   sum_10 => sum_10
#   sum_17 => sum_17
# Graph fragment:
#   %buf44 : Tensor "f32[801, 3][1, 801]cuda:0" = PlaceHolder[target=buf44]
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %sum_10 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_12, [0], True), kwargs = {})
#   %mul_36 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_10, %mul), kwargs = {})
#   %sum_17 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_36, [0, 1]), kwargs = {})
#   return %sum_17
triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_10 = async_compile.triton('triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 16020, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_10(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 801
    r0_numel = 3
    R0_BLOCK: tl.constexpr = 4
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 801*r0_1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/7g/c7gpieu5yxrn5praajrnuq5kf7fv4gxxoe6so56wwmzmg6bsgyfx.py
# Topologically Sorted Source Nodes: [single_repr_1, sum_10, mul_31, mul_32, sum_15, mul_33, sum_16, mul_34, sub_14, sub_15, div_3, mul_35], Original ATen: [aten.native_layer_norm, aten.sum, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   div_3 => div_3
#   mul_31 => mul_31
#   mul_32 => mul_32
#   mul_33 => mul_33
#   mul_34 => mul_34
#   mul_35 => mul_35
#   single_repr_1 => mul, sub
#   sub_14 => sub_14
#   sub_15 => sub_15
#   sum_10 => sum_10
#   sum_15 => sum_15
#   sum_16 => sum_16
# Graph fragment:
#   %add_12 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_12]
#   %primals_3 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_3]
#   %mul_31 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=mul_31]
#   %cat : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=cat]
#   %getitem_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %sum_15 : Tensor "f32[1, 384, 1][384, 1, 384]cuda:0" = PlaceHolder[target=sum_15]
#   %sum_16 : Tensor "f32[1, 384, 1][384, 1, 384]cuda:0" = PlaceHolder[target=sum_16]
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %sum_10 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_12, [0], True), kwargs = {})
#   %mul_31 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_10, %primals_3), kwargs = {})
#   %mul_32 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, 801), kwargs = {})
#   %sum_15 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_31, [2], True), kwargs = {})
#   %mul_33 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, %mul), kwargs = {})
#   %sum_16 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_33, [2], True), kwargs = {})
#   %mul_34 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %sum_16), kwargs = {})
#   %sub_14 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_32, %sum_15), kwargs = {})
#   %sub_15 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_14, %mul_34), kwargs = {})
#   %div_3 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt, 801), kwargs = {})
#   %mul_35 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_3, %sub_15), kwargs = {})
#   return %mul_31,%sum_15,%sum_16,%mul_35
triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_11 = async_compile.triton('triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3072, 'r0_': 8615556}}
)
@triton.jit
def triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 384
    r0_numel = 801
    R0_BLOCK: tl.constexpr = 1024
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr0 + (307584 + r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp3 = tl.load(in_ptr0 + (615168 + r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp5 = tl.load(in_ptr0 + (922752 + r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp7 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.load(in_ptr2 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp14 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp15 = tmp13 - tmp14
    tmp17 = tmp15 * tmp16
    tmp18 = tmp8 * tmp17
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK, R0_BLOCK])
    tmp21 = tl.where(r0_mask & xmask, tmp19, 0)
    tmp22 = tl.sum(tmp21, 1)[:, None].to(tl.float32)
    tmp23 = 0.0012484394506866417
    tmp24 = tmp16 * tmp23
    tmp25 = 801.0
    tmp26 = tmp8 * tmp25
    tmp27 = tmp26 - tmp12
    tmp28 = tmp17 * tmp22
    tmp29 = tmp27 - tmp28
    tmp30 = tmp24 * tmp29
    tl.store(in_out_ptr0 + (r0_1 + 801*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/gp/cgp3wyvqml7csdjne5g3lshoyu6eknw5o4kbwdnk6nzuitj2dlga.py
# Topologically Sorted Source Nodes: [sum_9], Original ATen: [aten.sum]
# Source node to ATen node mapping:
#   sum_9 => sum_9
# Graph fragment:
#   %add_12 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_12]
#   %sum_9 : Tensor "f32[4, 1, 801][801, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_12, [1], True), kwargs = {})
#   return %buf33
triton_red_fused_sum_12 = async_compile.triton('triton_red_fused_sum_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_sum_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4998240, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_sum_12(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 9612
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 801)
    x4 = xindex // 801
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x2 = xindex // 2403
    x5 = (xindex % 2403)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 801*r0_3 + 102528*x4), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tl.store(out_ptr0 + (x5 + 2432*x2), tmp2, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/bg/cbgqvuszhx3jmwmitbxkidjyma6ei6r4r2ff64j3wb7z6ixazaux.py
# Topologically Sorted Source Nodes: [sum_9], Original ATen: [aten.sum]
# Source node to ATen node mapping:
#   sum_9 => sum_9
# Graph fragment:
#   %buf33 : Tensor "f32[4, 1, 801, 3][2432, 9728, 1, 801]cuda:0" = PlaceHolder[target=buf33]
#   %sum_9 : Tensor "f32[4, 1, 801][801, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_12, [1], True), kwargs = {})
#   return %sum_9
triton_per_fused_sum_13 = async_compile.triton('triton_per_fused_sum_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_sum_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 64080, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_sum_13(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3204
    r0_numel = 3
    R0_BLOCK: tl.constexpr = 4
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x0 = (xindex % 801)
    x1 = xindex // 801
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 801*r0_2 + 2432*x1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/gj/cgjel2tkf4iznne2iqyzs4kyht2pw66sybhqkmwjvvx6ajuiv62v.py
# Topologically Sorted Source Nodes: [mul_1, fourier_embed, normed_fourier, mul_29, sum_13, sum_14], Original ATen: [aten.mul, aten.cos, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   fourier_embed => cos
#   mul_1 => mul_3
#   mul_29 => mul_29
#   normed_fourier => mul_4, sub_1
#   sum_13 => sum_13
#   sum_14 => sum_14
# Graph fragment:
#   %mm_14 : Tensor "f32[4, 256][256, 1]cuda:0" = PlaceHolder[target=mm_14]
#   %addmm : Tensor "f32[4, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %getitem_3 : Tensor "f32[4, 1][1, 1]cuda:0" = PlaceHolder[target=getitem_3]
#   %rsqrt_1 : Tensor "f32[4, 1][1, 1]cuda:0" = PlaceHolder[target=rsqrt_1]
#   %mul_3 : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%addmm, 6.283185307179586), kwargs = {})
#   %cos : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%mul_3,), kwargs = {})
#   %sub_1 : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cos, %getitem_3), kwargs = {})
#   %mul_4 : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_29 : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mm_14, %mul_4), kwargs = {})
#   %sum_13 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_29, [0]), kwargs = {})
#   %sum_14 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mm_14, [0]), kwargs = {})
#   return %sum_13,%sum_14
triton_poi_fused_cos_mul_native_layer_norm_native_layer_norm_backward_14 = async_compile.triton('triton_poi_fused_cos_mul_native_layer_norm_native_layer_norm_backward_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cos_mul_native_layer_norm_native_layer_norm_backward_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 12288}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cos_mul_native_layer_norm_native_layer_norm_backward_14(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 256
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp8 = tl.load(in_ptr3 + (0))
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK])
    tmp12 = tl.load(in_ptr0 + (256 + x0), xmask)
    tmp13 = tl.load(in_ptr1 + (256 + x0), xmask)
    tmp16 = tl.load(in_ptr2 + (1))
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK])
    tmp19 = tl.load(in_ptr3 + (1))
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK])
    tmp24 = tl.load(in_ptr0 + (512 + x0), xmask)
    tmp25 = tl.load(in_ptr1 + (512 + x0), xmask)
    tmp28 = tl.load(in_ptr2 + (2))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp31 = tl.load(in_ptr3 + (2))
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK])
    tmp36 = tl.load(in_ptr0 + (768 + x0), xmask)
    tmp37 = tl.load(in_ptr1 + (768 + x0), xmask)
    tmp40 = tl.load(in_ptr2 + (3))
    tmp41 = tl.broadcast_to(tmp40, [XBLOCK])
    tmp43 = tl.load(in_ptr3 + (3))
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK])
    tmp2 = 6.283185307179586
    tmp3 = tmp1 * tmp2
    tmp4 = tl_math.cos(tmp3)
    tmp7 = tmp4 - tmp6
    tmp10 = tmp7 * tmp9
    tmp11 = tmp0 * tmp10
    tmp14 = tmp13 * tmp2
    tmp15 = tl_math.cos(tmp14)
    tmp18 = tmp15 - tmp17
    tmp21 = tmp18 * tmp20
    tmp22 = tmp12 * tmp21
    tmp23 = tmp11 + tmp22
    tmp26 = tmp25 * tmp2
    tmp27 = tl_math.cos(tmp26)
    tmp30 = tmp27 - tmp29
    tmp33 = tmp30 * tmp32
    tmp34 = tmp24 * tmp33
    tmp35 = tmp23 + tmp34
    tmp38 = tmp37 * tmp2
    tmp39 = tl_math.cos(tmp38)
    tmp42 = tmp39 - tmp41
    tmp45 = tmp42 * tmp44
    tmp46 = tmp36 * tmp45
    tmp47 = tmp35 + tmp46
    tmp48 = tmp0 + tmp12
    tmp49 = tmp48 + tmp24
    tmp50 = tmp49 + tmp36
    tl.store(out_ptr0 + (x0), tmp47, xmask)
    tl.store(out_ptr1 + (x0), tmp50, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/xo/cxojoe2pxvrzzds5h562eztmdmqhvjk43cjmklndapecado3yj7i.py
# Topologically Sorted Source Nodes: [view_38, permute_24, ], Original ATen: [aten.view, aten.t, aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default
#   permute_24 => permute_24
#   view_38 => view_38
# Graph fragment:
#   %sum_9 : Tensor "f32[4, 1, 801][801, 801, 1]cuda:0" = PlaceHolder[target=sum_9]
#   %view_38 : Tensor "f32[4, 801][801, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_9, [4, 801]), kwargs = {})
#   %permute_24 : Tensor "f32[801, 4][1, 801]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_38, [1, 0]), kwargs = {})
#   %constant_pad_nd_default : Tensor "f32[804, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_24, [0, 0, 0, 3]), kwargs = {})
#   return %constant_pad_nd_default
triton_poi_fused_mm_t_view_15 = async_compile.triton('triton_poi_fused_mm_t_view_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_t_view_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 38544}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_t_view_15(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3216
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 804)
    x1 = xindex // 804
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 801, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x0 + 801*x1), tmp2 & xmask, other=0.0)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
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
        primals_3, primals_4, primals_10, primals_11, primals_13, primals_14, primals_15, primals_17, primals_18, cat, getitem_1, rsqrt, addmm, getitem_3, rsqrt_1, add_3, mm_default_5, getitem_5, rsqrt_2, mm_default_4, getitem_6, mul_8, mm_default_3, getitem_9, permute_12, div_1, permute_20, tangents_1 = args
        args.clear()
        assert_size_stride(primals_3, (801, ), (1, ))
        assert_size_stride(primals_4, (801, ), (1, ))
        assert_size_stride(primals_10, (801, 256), (256, 1))
        assert_size_stride(primals_11, (801, ), (1, ))
        assert_size_stride(primals_13, (801, 3204), (3204, 1))
        assert_size_stride(primals_14, (801, 1602), (1602, 1))
        assert_size_stride(primals_15, (801, ), (1, ))
        assert_size_stride(primals_17, (801, 3204), (3204, 1))
        assert_size_stride(primals_18, (801, 1602), (1602, 1))
        assert_size_stride(cat, (1, 384, 801), (307584, 801, 1))
        assert_size_stride(getitem_1, (1, 384, 1), (384, 1, 1))
        assert_size_stride(rsqrt, (1, 384, 1), (384, 1, 1))
        assert_size_stride(addmm, (4, 256), (256, 1))
        assert_size_stride(getitem_3, (4, 1), (1, 1))
        assert_size_stride(rsqrt_1, (4, 1), (1, 1))
        assert_size_stride(add_3, (4, 256), (256, 1))
        assert_size_stride(mm_default_5, (4, 804), (804, 1))
        assert_size_stride(getitem_5, (4, 384, 1), (384, 1, 1))
        assert_size_stride(rsqrt_2, (4, 384, 1), (384, 1, 1))
        assert_size_stride(mm_default_4, (1536, 3204), (3232, 1))
        assert_size_stride(getitem_6, (1536, 1602), (1602, 1))
        assert_size_stride(mul_8, (4, 384, 801), (307584, 801, 1))
        assert_size_stride(mm_default_3, (1536, 3204), (3232, 1))
        assert_size_stride(getitem_9, (1536, 1602), (1602, 1))
        assert_size_stride(permute_12, (801, 1536), (1, 801))
        assert_size_stride(div_1, (4, 384, 1), (384, 1, 1))
        assert_size_stride(permute_20, (801, 1536), (1, 801))
        assert_size_stride(tangents_1, (4, 384, 801), (307584, 801, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf26 = empty_strided_cuda((1, 384, 801), (307584, 801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [single_repr_1], Original ATen: [aten.native_layer_norm]
            # [Provenance debug handles] triton_poi_fused_native_layer_norm_0:187
            stream0 = get_raw_stream(0)
            triton_poi_fused_native_layer_norm_0.run(cat, getitem_1, rsqrt, primals_3, primals_4, buf26, 307584, stream=stream0)
            del primals_4
            buf0 = empty_strided_cuda((804, 1536), (1, 804), torch.float32)
            # Topologically Sorted Source Nodes: [view_20, permute_8, ], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_t_view_1:188
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_t_view_1.run(tangents_1, buf0, 1234944, stream=stream0)
            buf3 = empty_strided_cuda((1536, 1602), (1602, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_20, input_6, permute_10, view_22], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:189
            extern_kernels.mm(reinterpret_tensor(tangents_1, (1536, 801), (801, 1), 0), primals_18, out=buf3)
            del primals_18
            buf1 = empty_strided_cuda((1536, 1604), (1632, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_2:190
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_2.run(getitem_9, buf1, 2463744, stream=stream0)
            del getitem_9
            buf2 = empty_strided_cuda((804, 1604), (1604, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_20, permute_8, ], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:191
            extern_kernels.mm(buf0, buf1, out=buf2)
            del buf0
            buf17 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_2:192
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_2.run(getitem_6, buf17, 2463744, stream=stream0)
            del getitem_6
            buf5 = empty_strided_cuda((1536, 3204), (3204, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] triton_poi_fused_3:193
            stream0 = get_raw_stream(0)
            triton_poi_fused_3.run(mm_default_3, buf5, 4921344, stream=stream0)
            del mm_default_3
            buf21 = empty_strided_cuda((1536, 3204), (3204, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] triton_poi_fused_3:194
            stream0 = get_raw_stream(0)
            triton_poi_fused_3.run(mm_default_4, buf21, 4921344, stream=stream0)
            del mm_default_4
            buf4 = empty_strided_cuda((1536, 3204), (3204, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] _swiglu_backward_kernel_0:195
            stream0 = get_raw_stream(0)
            _swiglu_backward_kernel_0.run(buf3, buf5, buf4, 1602, 1536, 1, 1, stream=stream0)
            del buf5
            buf8 = empty_strided_cuda((1536, 801), (801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_13, mm_8], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:196
            extern_kernels.mm(buf4, reinterpret_tensor(primals_17, (3204, 801), (1, 3204), 0), out=buf8)
            del primals_17
            buf7 = empty_strided_cuda((801, 3204), (3204, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_15], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:197
            extern_kernels.mm(permute_12, buf4, out=buf7)
            del permute_12
            buf11 = empty_strided_cuda((801, 12), (1, 801), torch.float32)
            buf13 = empty_strided_cuda((801, 12), (1, 801), torch.float32)
            # Topologically Sorted Source Nodes: [view_28, mul_16, sum_3, sum_4], Original ATen: [aten.view, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused_native_layer_norm_backward_view_4:198
            stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_backward_view_4.run(buf8, mul_8, buf11, buf13, 9612, 128, stream=stream0)
            buf15 = reinterpret_tensor(buf8, (4, 384, 801), (307584, 801, 1), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [view_28, mul_11, mul_12, sum_1, mul_13, sum_2, mul_14, sub_5, sub_6, mul_15, add_11], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.add]
            # [Provenance debug handles] triton_per_fused_add_native_layer_norm_backward_view_5:199
            stream0 = get_raw_stream(0)
            triton_per_fused_add_native_layer_norm_backward_view_5.run(buf15, primals_15, mul_8, tangents_1, div_1, 1536, 801, stream=stream0)
            del div_1
            del mul_8
            del primals_15
            del tangents_1
            buf12 = empty_strided_cuda((801, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_28, mul_16, sum_3], Original ATen: [aten.view, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused_native_layer_norm_backward_view_6:200
            stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_6.run(buf11, buf12, 801, 12, stream=stream0)
            buf14 = empty_strided_cuda((801, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_28, sum_4], Original ATen: [aten.view, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused_native_layer_norm_backward_view_6:201
            stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_6.run(buf13, buf14, 801, 12, stream=stream0)
            buf16 = empty_strided_cuda((804, 1536), (1, 804), torch.float32)
            # Topologically Sorted Source Nodes: [view_29, permute_16, ], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_t_view_1:202
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_t_view_1.run(buf15, buf16, 1234944, stream=stream0)
            buf18 = empty_strided_cuda((804, 1604), (1604, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_29, permute_16, ], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:203
            extern_kernels.mm(buf16, buf17, out=buf18)
            del buf16
            del buf17
            buf19 = buf3; del buf3  # reuse
            # Topologically Sorted Source Nodes: [view_29, input_3, permute_18, view_31], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:204
            extern_kernels.mm(reinterpret_tensor(buf15, (1536, 801), (801, 1), 0), primals_14, out=buf19)
            del primals_14
            buf20 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] _swiglu_backward_kernel_0:205
            stream0 = get_raw_stream(0)
            _swiglu_backward_kernel_0.run(buf19, buf21, buf20, 1602, 1536, 1, 1, stream=stream0)
            del buf19
            del buf21
            buf24 = empty_strided_cuda((1536, 801), (801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_21, mm_12], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:206
            extern_kernels.mm(buf20, reinterpret_tensor(primals_13, (3204, 801), (1, 3204), 0), out=buf24)
            del primals_13
            buf23 = empty_strided_cuda((801, 3204), (3204, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_23], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:207
            extern_kernels.mm(permute_20, buf20, out=buf23)
            del buf20
            del permute_20
            buf32 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [view_37, mul_18, mul_19, sum_5, single_repr_1, , rearrange_1, single_repr_2, layer_norm_2, mul_20, sum_6, mul_21, sub_8, sub_9, div_2, mul_22, add_12], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.native_layer_norm, aten.mm, aten.add]
            # [Provenance debug handles] triton_per_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_7:208
            stream0 = get_raw_stream(0)
            triton_per_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_7.run(buf32, buf24, primals_11, mm_default_5, buf26, getitem_5, rsqrt_2, 1536, 801, stream=stream0)
            del primals_11
            buf28 = buf13; del buf13  # reuse
            buf30 = buf11; del buf11  # reuse
            # Topologically Sorted Source Nodes: [view_37, single_repr_1, , rearrange_1, single_repr_2, layer_norm_2, mul_23, sum_7, sum_8], Original ATen: [aten.view, aten.native_layer_norm, aten.mm, aten.add, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_8:209
            stream0 = get_raw_stream(0)
            triton_red_fused_add_mm_native_layer_norm_native_layer_norm_backward_view_8.run(buf24, mm_default_5, buf26, getitem_5, rsqrt_2, buf28, buf30, 9612, 128, stream=stream0)
            del buf24
            del getitem_5
            del mm_default_5
            del rsqrt_2
            buf29 = empty_strided_cuda((801, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_37, single_repr_1, , rearrange_1, single_repr_2, layer_norm_2, mul_23, sum_7], Original ATen: [aten.view, aten.native_layer_norm, aten.mm, aten.add, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused_native_layer_norm_backward_view_6:210
            stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_6.run(buf28, buf29, 801, 12, stream=stream0)
            del buf28
            buf31 = empty_strided_cuda((801, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_37, sum_8], Original ATen: [aten.view, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused_native_layer_norm_backward_view_6:211
            stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_backward_view_6.run(buf30, buf31, 801, 12, stream=stream0)
            del buf30
            buf44 = empty_strided_cuda((801, 3), (1, 801), torch.float32)
            buf46 = empty_strided_cuda((801, 3), (1, 801), torch.float32)
            # Topologically Sorted Source Nodes: [single_repr_1, sum_10, mul_36, sum_17, sum_18], Original ATen: [aten.native_layer_norm, aten.sum, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused_native_layer_norm_native_layer_norm_backward_sum_9:212
            stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_native_layer_norm_backward_sum_9.run(buf32, cat, getitem_1, rsqrt, buf44, buf46, 2403, 128, stream=stream0)
            buf45 = empty_strided_cuda((801, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [single_repr_1, sum_10, mul_36, sum_17], Original ATen: [aten.native_layer_norm, aten.sum, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_10:213
            stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_10.run(buf44, buf45, 801, 3, stream=stream0)
            del buf44
            buf47 = empty_strided_cuda((801, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [sum_10, sum_18], Original ATen: [aten.sum, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_10:214
            stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_10.run(buf46, buf47, 801, 3, stream=stream0)
            del buf46
            buf40 = buf26; del buf26  # reuse
            buf43 = buf40; del buf40  # reuse
            # Topologically Sorted Source Nodes: [single_repr_1, sum_10, mul_31, mul_32, sum_15, mul_33, sum_16, mul_34, sub_14, sub_15, div_3, mul_35], Original ATen: [aten.native_layer_norm, aten.sum, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_11:215
            stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_native_layer_norm_backward_sum_11.run(buf43, buf32, primals_3, cat, getitem_1, rsqrt, 384, 801, stream=stream0)
            del cat
            del getitem_1
            del primals_3
            del rsqrt
            buf33 = empty_strided_cuda((4, 1, 801, 3), (2432, 9728, 1, 801), torch.float32)
            # Topologically Sorted Source Nodes: [sum_9], Original ATen: [aten.sum]
            # [Provenance debug handles] triton_red_fused_sum_12:216
            stream0 = get_raw_stream(0)
            triton_red_fused_sum_12.run(buf32, buf33, 9612, 128, stream=stream0)
            del buf32
            buf34 = empty_strided_cuda((4, 1, 801), (801, 801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [sum_9], Original ATen: [aten.sum]
            # [Provenance debug handles] triton_per_fused_sum_13:217
            stream0 = get_raw_stream(0)
            triton_per_fused_sum_13.run(buf33, buf34, 3204, 3, stream=stream0)
            del buf33
            buf37 = empty_strided_cuda((4, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_38, fourier_to_single, permute_26, mm_14], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:218
            extern_kernels.mm(reinterpret_tensor(buf34, (4, 801), (801, 1), 0), primals_10, out=buf37)
            del primals_10
            buf38 = empty_strided_cuda((256, ), (1, ), torch.float32)
            buf39 = empty_strided_cuda((256, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [mul_1, fourier_embed, normed_fourier, mul_29, sum_13, sum_14], Original ATen: [aten.mul, aten.cos, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_poi_fused_cos_mul_native_layer_norm_native_layer_norm_backward_14:219
            stream0 = get_raw_stream(0)
            triton_poi_fused_cos_mul_native_layer_norm_native_layer_norm_backward_14.run(buf37, addmm, getitem_3, rsqrt_1, buf38, buf39, 256, stream=stream0)
            del addmm
            del buf37
            del getitem_3
            del rsqrt_1
            buf35 = empty_strided_cuda((804, 4), (1, 804), torch.float32)
            # Topologically Sorted Source Nodes: [view_38, permute_24, ], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_t_view_15:220
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_t_view_15.run(buf34, buf35, 3216, stream=stream0)
            del buf34
            buf36 = empty_strided_cuda((804, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_38, permute_24, ], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:221
            extern_kernels.mm(buf35, add_3, out=buf36)
            del add_3
            del buf35
        return (reinterpret_tensor(buf43, (1, 384, 384), (307584, 801, 1), 0), reinterpret_tensor(buf43, (1, 384, 417), (307584, 801, 1), 384), buf45, buf47, None, None, None, buf38, buf39, reinterpret_tensor(buf36, (801, 256), (256, 1), 0), buf29, buf31, buf23, reinterpret_tensor(buf18, (801, 1602), (1604, 1), 0), buf12, buf14, buf7, reinterpret_tensor(buf2, (801, 1602), (1604, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_3 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((801, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    primals_11 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_13 = rand_strided((801, 3204), (3204, 1), device='cuda:0', dtype=torch.float32)
    primals_14 = rand_strided((801, 1602), (1602, 1), device='cuda:0', dtype=torch.float32)
    primals_15 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_17 = rand_strided((801, 3204), (3204, 1), device='cuda:0', dtype=torch.float32)
    primals_18 = rand_strided((801, 1602), (1602, 1), device='cuda:0', dtype=torch.float32)
    cat = rand_strided((1, 384, 801), (307584, 801, 1), device='cuda:0', dtype=torch.float32)
    getitem_1 = rand_strided((1, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt = rand_strided((1, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.float32)
    addmm = rand_strided((4, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    getitem_3 = rand_strided((4, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt_1 = rand_strided((4, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    add_3 = rand_strided((4, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    mm_default_5 = rand_strided((4, 804), (804, 1), device='cuda:0', dtype=torch.float32)
    getitem_5 = rand_strided((4, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt_2 = rand_strided((4, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.float32)
    mm_default_4 = rand_strided((1536, 3204), (3232, 1), device='cuda:0', dtype=torch.float32)
    getitem_6 = rand_strided((1536, 1602), (1602, 1), device='cuda:0', dtype=torch.float32)
    mul_8 = rand_strided((4, 384, 801), (307584, 801, 1), device='cuda:0', dtype=torch.float32)
    mm_default_3 = rand_strided((1536, 3204), (3232, 1), device='cuda:0', dtype=torch.float32)
    getitem_9 = rand_strided((1536, 1602), (1602, 1), device='cuda:0', dtype=torch.float32)
    permute_12 = rand_strided((801, 1536), (1, 801), device='cuda:0', dtype=torch.float32)
    div_1 = rand_strided((4, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.float32)
    permute_20 = rand_strided((801, 1536), (1, 801), device='cuda:0', dtype=torch.float32)
    tangents_1 = rand_strided((4, 384, 801), (307584, 801, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_3, primals_4, primals_10, primals_11, primals_13, primals_14, primals_15, primals_17, primals_18, cat, getitem_1, rsqrt, addmm, getitem_3, rsqrt_1, add_3, mm_default_5, getitem_5, rsqrt_2, mm_default_4, getitem_6, mul_8, mm_default_3, getitem_9, permute_12, div_1, permute_20, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
