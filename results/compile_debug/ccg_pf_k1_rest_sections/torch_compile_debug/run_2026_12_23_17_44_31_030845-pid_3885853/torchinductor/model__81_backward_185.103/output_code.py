# AOT ID: ['81_backward']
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


# kernel path: /tmp/mf_prof_inductor_3844005/r7/cr7lstljditp4p6ugyi2zvgjya56mxtsidfzswefuct32vfuhack.py
# Topologically Sorted Source Nodes: [sum_3], Original ATen: [aten.sum]
# Source node to ATen node mapping:
#   sum_3 => sum_3
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 129, 27, 54, 16][3009312, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %sum_3 : Tensor "f32[4, 129, 27, 1, 16][55728, 432, 16, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [3], True), kwargs = {})
#   return %sum_3
triton_per_fused_sum_0 = async_compile.triton('triton_per_fused_sum_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 262144, 'r0_': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_sum_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 49932288, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_sum_0(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 222912
    r0_numel = 54
    R0_BLOCK: tl.constexpr = 64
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
    r0_3 = r0_index
    x0 = (xindex % 16)
    x4 = xindex // 16
    x2 = xindex // 55728
    x5 = (xindex % 55728)
    tmp0 = tl.load(in_ptr0 + (x0 + 16*r0_3 + 864*x4), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x5 + 55744*x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/oo/cookdv5oas5l3dzl5u2iw54mzfbe6blctggk6odjha2vyilov6go.py
# Topologically Sorted Source Nodes: [sum_1], Original ATen: [aten.sum]
# Source node to ATen node mapping:
#   sum_1 => sum_1
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 129, 27, 54, 16][3009312, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %sum_1 : Tensor "f32[4, 129, 1, 54, 16][111456, 864, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [2], True), kwargs = {})
#   return %sum_1
triton_per_fused_sum_1 = async_compile.triton('triton_per_fused_sum_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 524288, 'r0_': 32},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_sum_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 51715584, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_sum_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 445824
    r0_numel = 27
    R0_BLOCK: tl.constexpr = 32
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
    x0 = (xindex % 864)
    x1 = xindex // 864
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 864*r0_2 + 23328*x1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/il/cilxu2yxrxe6aawczgug3ius2zhkjtr5lf32ept7x4h3tah6cmpn.py
# Topologically Sorted Source Nodes: [squeeze, squeeze_1, slice_3, slice_4, full, _generalized_scatter, _generalized_scatter_1, add_2, constant_pad_nd_2, cat_1, view_1, constant_pad_nd_3], Original ATen: [aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.cat, aten.view]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_2 => add_2
#   cat_1 => cat_1
#   constant_pad_nd_2 => constant_pad_nd_2
#   constant_pad_nd_3 => constant_pad_nd_3
#   full => full_default
#   slice_3 => slice_3
#   slice_4 => slice_4
#   squeeze => squeeze
#   squeeze_1 => squeeze_1
#   view_1 => view_1
# Graph fragment:
#   %sum_3 : Tensor "f32[4, 129, 27, 1, 16][55744, 432, 16, 222976, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %sum_1 : Tensor "f32[4, 129, 1, 54, 16][111456, 864, 864, 16, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %squeeze : Tensor "f32[4, 129, 54, 16][111456, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_1, 2), kwargs = {})
#   %squeeze_1 : Tensor "f32[4, 129, 27, 16][55728, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_3, 3), kwargs = {})
#   %slice_3 : Tensor "f32[4, 129, 27, 16][111456, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 2, 0, 27), kwargs = {})
#   %slice_4 : Tensor "f32[4, 129, 27, 16][111456, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 2, 27, 54), kwargs = {})
#   %full_default : Tensor "f32[4, 130, 27, 16][56160, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([4, 130, 27, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[4, 130, 27, 16][56160, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default, %slice_4, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[4, 130, 27, 16][56160, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default, %slice_3, 1, 0, -1), kwargs = {})
#   %add_2 : Tensor "f32[4, 130, 27, 16][56160, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %constant_pad_nd_2 : Tensor "f32[4, 129, 27, 16][55728, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_2, [0, 0, 0, 0, -1, 0]), kwargs = {})
#   %cat_1 : Tensor "f32[4, 129, 27, 32][111456, 864, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%squeeze_1, %constant_pad_nd_2], 3), kwargs = {})
#   %view_1 : Tensor "f32[4, 3483, 32][111456, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [4, 3483, 32]), kwargs = {})
#   %constant_pad_nd_3 : Tensor "f32[4, 3481, 32][111392, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_1, [0, 0, 0, -2]), kwargs = {})
#   return %constant_pad_nd_3
triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_view_2 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 8020736}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_view_2(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 445568
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 32) % 3481)
    x0 = (xindex % 32)
    x2 = xindex // 111392
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 3483, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = x0
    tmp4 = tl.full([1], 0, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tl.full([1], 16, tl.int64)
    tmp7 = tmp3 < tmp6
    tmp8 = tmp7 & tmp2
    tmp9 = tl.load(in_ptr0 + (16*x1 + 55744*x2 + (x0)), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tmp3 >= tmp6
    tmp11 = tl.full([1], 32, tl.int64)
    tmp12 = tmp3 < tmp11
    tmp13 = tmp10 & tmp2
    tmp14 = 1 + (x1 // 27)
    tmp15 = tl.full([1], 0, tl.int64)
    tmp16 = tmp14 >= tmp15
    tmp17 = tmp16 & tmp13
    tmp18 = 1 + (x1 // 27)
    tmp19 = tl.full([1], 1, tl.int64)
    tmp20 = tmp18 >= tmp19
    tmp21 = tmp20 & tmp17
    tmp22 = tl.load(in_ptr1 + (432 + 16*((x1 % 27)) + 864*(x1 // 27) + 111456*x2 + ((-16) + x0)), tmp21 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = 0.0
    tmp24 = tl.where(tmp20, tmp22, tmp23)
    tmp25 = tl.full([1], 129, tl.int64)
    tmp26 = tmp18 < tmp25
    tmp27 = tmp26 & tmp17
    tmp28 = tl.load(in_ptr1 + (864 + 16*((x1 % 27)) + 864*(x1 // 27) + 111456*x2 + ((-16) + x0)), tmp27 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.where(tmp26, tmp28, tmp23)
    tmp30 = tmp24 + tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp17, tmp30, tmp31)
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp13, tmp32, tmp33)
    tmp35 = tl.where(tmp7, tmp9, tmp34)
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp2, tmp35, tmp36)
    tl.store(out_ptr0 + (x3), tmp37, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/gn/cgnzeoum4gv5t3d4stq2mznqbzmhfnbaxa4tf4wzr5z6paeahnzw.py
# Topologically Sorted Source Nodes: [sum_2], Original ATen: [aten.sum]
# Source node to ATen node mapping:
#   sum_2 => sum_2
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 129, 27, 54, 16][3009312, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %sum_2 : Tensor "f32[1, 129, 27, 54, 16][3009312, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [0], True), kwargs = {})
#   return %sum_2
triton_poi_fused_sum_3 = async_compile.triton('triton_poi_fused_sum_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_sum_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 72223488}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_sum_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3009312
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (3009312 + x0), xmask)
    tmp3 = tl.load(in_ptr0 + (6018624 + x0), xmask)
    tmp5 = tl.load(in_ptr0 + (9027936 + x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tl.store(out_ptr0 + (x0), tmp6, xmask)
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
        tangents_1, = args
        args.clear()
        assert_size_stride(tangents_1, (4, 129, 27, 54, 16), (3009312, 23328, 864, 16, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf2 = empty_strided_cuda((4, 129, 27, 1, 16), (55744, 432, 16, 222976, 1), torch.float32)
            # Topologically Sorted Source Nodes: [sum_3], Original ATen: [aten.sum]
            # [Provenance debug handles] triton_per_fused_sum_0:47
            stream0 = get_raw_stream(0)
            triton_per_fused_sum_0.run(tangents_1, buf2, 222912, 54, stream=stream0)
            buf0 = empty_strided_cuda((4, 129, 1, 54, 16), (111456, 864, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [sum_1], Original ATen: [aten.sum]
            # [Provenance debug handles] triton_per_fused_sum_1:48
            stream0 = get_raw_stream(0)
            triton_per_fused_sum_1.run(tangents_1, buf0, 445824, 27, stream=stream0)
            buf3 = empty_strided_cuda((4, 3481, 32), (111392, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze, squeeze_1, slice_3, slice_4, full, _generalized_scatter, _generalized_scatter_1, add_2, constant_pad_nd_2, cat_1, view_1, constant_pad_nd_3], Original ATen: [aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.cat, aten.view]
            # [Provenance debug handles] triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_view_2:49
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_view_2.run(buf2, buf0, buf3, 445568, stream=stream0)
            del buf0
            del buf2
            buf1 = empty_strided_cuda((1, 129, 27, 54, 16), (3009312, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [sum_2], Original ATen: [aten.sum]
            # [Provenance debug handles] triton_poi_fused_sum_3:50
            stream0 = get_raw_stream(0)
            triton_poi_fused_sum_3.run(tangents_1, buf1, 3009312, stream=stream0)
            del tangents_1
        return (buf3, buf1, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    tangents_1 = rand_strided((4, 129, 27, 54, 16), (3009312, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
