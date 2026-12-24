# AOT ID: ['90_backward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/bg/cbgukongykcyw3jxsvn77vt2mzighwkwa6nurqgvcmrba67dr7u3.py
# Topologically Sorted Source Nodes: [permute_4, ], Original ATen: [aten.t, aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default
#   permute_4 => permute_4
# Graph fragment:
#   %primals_7 : Tensor "f32[801, 768][768, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %permute_4 : Tensor "f32[768, 801][1, 768]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%primals_7, [1, 0]), kwargs = {})
#   %constant_pad_nd_default : Tensor "f32[768, 804][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_4, [0, 3, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default
triton_poi_fused_mm_t_0 = async_compile.triton('triton_poi_fused_mm_t_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_t_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 7400448}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_t_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 617472
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 768
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 801, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/ra/cra2diajjkdrt563rum54w7xv2nrfjpxun6p6czw2r2nppuuo3q6.py
# Topologically Sorted Source Nodes: [, view_5, mul_3, mul_4, sum_2, layer_norm, mul_5, sum_3, mul_6, sub_3, sub_4, div_1, mul_7], Original ATen: [aten.mm, aten.view, aten.native_layer_norm_backward, aten.native_layer_norm]
# Source node to ATen node mapping:
#    => slice_tensor
#   div_1 => div_1
#   layer_norm => mul, sub_1
#   mul_3 => mul_3
#   mul_4 => mul_4
#   mul_5 => mul_5
#   mul_6 => mul_6
#   mul_7 => mul_7
#   sub_3 => sub_3
#   sub_4 => sub_4
#   sum_2 => sum_2
#   sum_3 => sum_3
#   view_5 => view_5
# Graph fragment:
#   %mm_default : Tensor "f32[384, 804][804, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %primals_5 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_5]
#   %primals_4 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %getitem_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %sum_2 : Tensor "f32[1, 384, 1][384, 1, 384]cuda:0" = PlaceHolder[target=sum_2]
#   %sum_3 : Tensor "f32[1, 384, 1][384, 1, 384]cuda:0" = PlaceHolder[target=sum_3]
#   %slice_tensor : Tensor "f32[384, 801][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default, 1, 0, -3), kwargs = {})
#   %view_5 : Tensor "f32[1, 384, 801][308736, 804, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor, [1, 384, 801]), kwargs = {})
#   %mul_3 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_5, %primals_5), kwargs = {})
#   %mul_4 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, 801), kwargs = {})
#   %sum_2 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_3, [2], True), kwargs = {})
#   %sub_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt), kwargs = {})
#   %mul_5 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %mul), kwargs = {})
#   %sum_3 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_5, [2], True), kwargs = {})
#   %mul_6 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %sum_3), kwargs = {})
#   %sub_3 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_4, %sum_2), kwargs = {})
#   %sub_4 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_3, %mul_6), kwargs = {})
#   %div_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt, 801), kwargs = {})
#   %mul_7 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, %sub_4), kwargs = {})
#   return %sum_2,%sum_3,%mul_7
triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_1 = async_compile.triton('triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_1', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3072, 'r0_': 4924548}}
)
@triton.jit
def triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 804*x0), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp8 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp9 = tmp7 - tmp8
    tmp11 = tmp9 * tmp10
    tmp12 = tmp2 * tmp11
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(r0_mask & xmask, tmp13, 0)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tmp17 = 0.0012484394506866417
    tmp18 = tmp10 * tmp17
    tmp19 = 801.0
    tmp20 = tmp2 * tmp19
    tmp21 = tmp20 - tmp6
    tmp22 = tmp11 * tmp16
    tmp23 = tmp21 - tmp22
    tmp24 = tmp18 * tmp23
    tl.store(out_ptr2 + (r0_1 + 801*x0), tmp24, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/6g/c6gflmsqbiqy3xbuls22ayf52v7mwmaxzmv6xvniedvima2d77mt.py
# Topologically Sorted Source Nodes: [, view_5, layer_norm, mul_8, sum_4, sum_5], Original ATen: [aten.mm, aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#    => slice_tensor
#   layer_norm => mul, sub_1
#   mul_8 => mul_8
#   sum_4 => sum_4
#   sum_5 => sum_5
#   view_5 => view_5
# Graph fragment:
#   %mm_default : Tensor "f32[384, 804][804, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %primals_4 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %getitem_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %slice_tensor : Tensor "f32[384, 801][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default, 1, 0, -3), kwargs = {})
#   %view_5 : Tensor "f32[1, 384, 801][308736, 804, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor, [1, 384, 801]), kwargs = {})
#   %sub_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt), kwargs = {})
#   %mul_8 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_5, %mul), kwargs = {})
#   %sum_4 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_8, [0, 1]), kwargs = {})
#   %sum_5 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_5, [0, 1]), kwargs = {})
#   return %buf6,%buf8
triton_red_fused_mm_native_layer_norm_native_layer_norm_backward_view_2 = async_compile.triton('triton_red_fused_mm_native_layer_norm_native_layer_norm_backward_view_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_mm_native_layer_norm_native_layer_norm_backward_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2499120, 'r0_': 3072}}
)
@triton.jit
def triton_red_fused_mm_native_layer_norm_native_layer_norm_backward_view_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    _tmp8 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    _tmp11 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 804*r0_2 + 102912*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (x0 + 801*r0_2 + 102528*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_2 + 128*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp4 = tl.load(in_ptr3 + (r0_2 + 128*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 - tmp2
        tmp5 = tmp3 * tmp4
        tmp6 = tmp0 * tmp5
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp9 = _tmp8 + tmp7
        _tmp8 = tl.where(r0_mask & xmask, tmp9, _tmp8)
        tmp10 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp12 = _tmp11 + tmp10
        _tmp11 = tl.where(r0_mask & xmask, tmp12, _tmp11)
    tmp8 = tl.sum(_tmp8, 1)[:, None]
    tmp11 = tl.sum(_tmp11, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp8, xmask)
    tl.store(out_ptr1 + (x3), tmp11, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/6q/c6qhmgqbhfjh3qxyf4urezw2cw5nxyusukh2nx7x2t4cavuxebp7.py
# Topologically Sorted Source Nodes: [, view_5, layer_norm, mul_8, sum_4], Original ATen: [aten.mm, aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#    => slice_tensor
#   layer_norm => mul, sub_1
#   mul_8 => mul_8
#   sum_4 => sum_4
#   view_5 => view_5
# Graph fragment:
#   %buf6 : Tensor "f32[801, 3][1, 801]cuda:0" = PlaceHolder[target=buf6]
#   %slice_tensor : Tensor "f32[384, 801][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default, 1, 0, -3), kwargs = {})
#   %view_5 : Tensor "f32[1, 384, 801][308736, 804, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor, [1, 384, 801]), kwargs = {})
#   %sub_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt), kwargs = {})
#   %mul_8 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_5, %mul), kwargs = {})
#   %sum_4 : Tensor "f32[801][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_8, [0, 1]), kwargs = {})
#   return %sum_4
triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_3 = async_compile.triton('triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 16020, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_3(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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


# kernel path: /tmp/mf_prof_inductor_3841183/se/csegv5gj7u4biujkwp7a6ixhg7relsnpzrdya3zpzgo6zyuizt2g.py
# Topologically Sorted Source Nodes: [avg_1, where_1, clamp, unsqueeze, div_2, neg, full, _generalized_scatter, _generalized_scatter_1, add_3, full_2, cumsum_indices_2, scatter_add], Original ATen: [aten.masked_fill, aten.clamp, aten.unsqueeze, aten.div, aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_3 => add_3
#   avg_1 => full_default
#   clamp => clamp_min
#   cumsum_indices_2 => expand, unsqueeze
#   div_2 => div_2
#   full => full_default_2
#   full_2 => full_default_4
#   neg => neg
#   scatter_add => scatter_add
#   unsqueeze => unsqueeze_1
#   where_1 => where_1
# Graph fragment:
#   %full_default : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %tangents_1), kwargs = {})
#   %clamp_min : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%primals_3, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, -1), kwargs = {})
#   %div_2 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_1, %unsqueeze_1), kwargs = {})
#   %neg : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %full_default_2 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 385, 768], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %neg, 1, 0, -1), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %div_2, 1, 1, 9223372036854775807), kwargs = {})
#   %add_3 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %full_default_4 : Tensor "f32[1, 3482, 768][2674176, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 3482, 768], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze : Tensor "i64[1, 385, 1][385, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%constant_pad_nd_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 385, 768][385, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 768]), kwargs = {})
#   %scatter_add : Tensor "f32[1, 3482, 768][2674176, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_4, -2, %expand, %add_3), kwargs = {})
#   return %scatter_add
triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_4 = async_compile.triton('triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 21393408}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_4(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2674176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/y3/cy3novpard2apyqazxzi5zdk7tabpuhjhtsyjxqtdvoly4srjebl.py
# Topologically Sorted Source Nodes: [avg_1, where_1, clamp, unsqueeze, div_2, neg, full, _generalized_scatter, _generalized_scatter_1, add_3, full_2, cumsum_indices_2, scatter_add], Original ATen: [aten.masked_fill, aten.clamp, aten.unsqueeze, aten.div, aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_3 => add_3
#   avg_1 => full_default
#   clamp => clamp_min
#   cumsum_indices_2 => expand, unsqueeze
#   div_2 => div_2
#   full => full_default_2
#   full_2 => full_default_4
#   neg => neg
#   scatter_add => scatter_add
#   unsqueeze => unsqueeze_1
#   where_1 => where_1
# Graph fragment:
#   %constant_pad_nd_1 : Tensor "i64[1, 385][385, 1]cuda:0" = PlaceHolder[target=constant_pad_nd_1]
#   %bitwise_not : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=bitwise_not]
#   %tangents_1 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %primals_3 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %scatter_add : Tensor "f32[1, 3482, 768][2674176, 768, 1]cuda:0" = PlaceHolder[target=scatter_add]
#   %full_default : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %tangents_1), kwargs = {})
#   %clamp_min : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%primals_3, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, -1), kwargs = {})
#   %div_2 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_1, %unsqueeze_1), kwargs = {})
#   %neg : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_2,), kwargs = {})
#   %full_default_2 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 385, 768], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %neg, 1, 0, -1), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %div_2, 1, 1, 9223372036854775807), kwargs = {})
#   %add_3 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %full_default_4 : Tensor "f32[1, 3482, 768][2674176, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 3482, 768], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze : Tensor "i64[1, 385, 1][385, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%constant_pad_nd_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 385, 768][385, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 768]), kwargs = {})
#   %scatter_add : Tensor "f32[1, 3482, 768][2674176, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_4, -2, %expand, %add_3), kwargs = {})
#   return %buf11
triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_5 = async_compile.triton('triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i1', 'in_ptr2': '*fp32', 'in_ptr3': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_5', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 295680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 768
    x2 = xindex
    x0 = (xindex % 768)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 3482)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 3482")
    tmp2 = x1
    tmp3 = tl.full([1], 384, tl.int64)
    tmp4 = tmp2 < tmp3
    tmp5 = tl.load(in_ptr1 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tmp6 = tl.load(in_ptr2 + (x2), tmp4 & xmask, other=0.0)
    tmp7 = 0.0
    tmp8 = tl.where(tmp5, tmp7, tmp6)
    tmp9 = tl.load(in_ptr3 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.full([1], 1, tl.int64)
    tmp11 = triton_helpers.maximum(tmp9, tmp10)
    tmp12 = tmp11.to(tl.float32)
    tmp13 = (tmp8 / tmp12)
    tmp14 = -tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp4, tmp14, tmp15)
    tmp17 = 0.0
    tmp18 = tl.where(tmp4, tmp16, tmp17)
    tmp19 = tl.full([1], 1, tl.int64)
    tmp20 = tmp2 >= tmp19
    tmp21 = tl.load(in_ptr1 + ((-1) + x1), tmp20 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tmp22 = tl.load(in_ptr2 + ((-768) + x2), tmp20 & xmask, other=0.0)
    tmp23 = 0.0
    tmp24 = tl.where(tmp21, tmp23, tmp22)
    tmp25 = tl.load(in_ptr3 + ((-1) + x1), tmp20 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tl.full([1], 1, tl.int64)
    tmp27 = triton_helpers.maximum(tmp25, tmp26)
    tmp28 = tmp27.to(tl.float32)
    tmp29 = (tmp24 / tmp28)
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp20, tmp29, tmp30)
    tmp32 = tl.where(tmp20, tmp31, tmp17)
    tmp33 = tmp18 + tmp32
    tl.atomic_add(out_ptr0 + (x0 + 768*tmp0), tmp33, xmask, sem='relaxed')
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/gn/cgnr64gbdeat5uc7lzkcl7lvcrw4il7nupwvilhux5qirq4pij73.py
# Topologically Sorted Source Nodes: [constant_pad_nd_2, rev, cumsum_2], Original ATen: [aten.constant_pad_nd, aten.flip, aten.cumsum]
# Source node to ATen node mapping:
#   constant_pad_nd_2 => constant_pad_nd_2
#   cumsum_2 => cumsum_2
#   rev => rev
# Graph fragment:
#   %buf11 : Tensor "f32[1, 3482, 768][2674176, 768, 1]cuda:0" = PlaceHolder[target=buf11]
#   %constant_pad_nd_2 : Tensor "f32[1, 3481, 768][2674176, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%scatter_add, [0, 0, -1, 0]), kwargs = {})
#   %rev : Tensor "f32[1, 3481, 768][2673408, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%constant_pad_nd_2, [1]), kwargs = {})
#   %cumsum_2 : Tensor "f32[1, 3481, 768][2673408, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cumsum.default](args = (%rev, 1), kwargs = {})
#   return %cumsum_2
triton_red_fused_constant_pad_nd_cumsum_flip_6 = async_compile.triton('triton_red_fused_constant_pad_nd_cumsum_flip_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton.jit
def _triton_helper_fn_add0(arg0_0, arg1_0):
    tmp0 = arg0_0 + arg1_0
    return tmp0

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 4096},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_constant_pad_nd_cumsum_flip_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 21387264, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_constant_pad_nd_cumsum_flip_6(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 768
    r0_numel = 3481
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp6 = tl.full([XBLOCK, 1], float('nan'), tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = 3481 + ((-1)*r0_1)
        tmp1 = tl.full([1, 1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = tl.load(in_ptr0 + (2673408 + x0 + ((-768)*r0_1)), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp7, = tl.associative_scan((tmp5,), 1, _triton_helper_fn_add0)
        tmp8 = triton_helpers.select_one((tmp7), rbase == (RBLOCK - 1), dim=-1, keep_dims=True)
        tmp9 = tmp6 + tmp8
        tmp10 = tmp6 + tmp7
        tmp11 = tl.where(roffset > 0, tmp10, tmp7)
        tmp6 = tl.where(roffset > 0, tmp9, tmp8)
        tl.store(out_ptr0 + (x0 + 768*r0_1), tmp11, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/yf/cyfocjv4pkinigwxufv25nuomsmjyqtmou4kfspdb5dbyfv2oxii.py
# Topologically Sorted Source Nodes: [avg_1, rev_1, where_2], Original ATen: [aten.masked_fill, aten.flip, aten.threshold_backward]
# Source node to ATen node mapping:
#   avg_1 => full_default
#   rev_1 => rev_1
#   where_2 => where_2
# Graph fragment:
#   %le_1 : Tensor "b8[1, 3481, 768][2673408, 768, 1]cuda:0" = PlaceHolder[target=le_1]
#   %cumsum_2 : Tensor "f32[1, 3481, 768][2673408, 768, 1]cuda:0" = PlaceHolder[target=cumsum_2]
#   %full_default : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %rev_1 : Tensor "f32[1, 3481, 768][2673408, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%cumsum_2, [1]), kwargs = {})
#   %where_2 : Tensor "f32[1, 3481, 768][2673408, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le_1, %full_default, %rev_1), kwargs = {})
#   return %where_2
triton_poi_fused_flip_masked_fill_threshold_backward_7 = async_compile.triton('triton_poi_fused_flip_masked_fill_threshold_backward_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_flip_masked_fill_threshold_backward_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 34754304}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_flip_masked_fill_threshold_backward_7(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2673408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 768)
    x1 = xindex // 768
    tmp0 = tl.load(in_ptr0 + (x2), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (2672640 + x0 + ((-768)*x1)), xmask)
    tmp2 = 0.0
    tmp3 = tl.where(tmp0, tmp2, tmp1)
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
        primals_1, primals_3, primals_4, primals_5, primals_7, view, constant_pad_nd_1, bitwise_not, getitem_1, rsqrt, permute_3, le_1, tangents_1 = args
        args.clear()
        assert_size_stride(primals_1, (768, 128), (128, 1))
        assert_size_stride(primals_3, (1, 384), (384, 1))
        assert_size_stride(primals_4, (1, 384, 801), (307584, 801, 1))
        assert_size_stride(primals_5, (801, ), (1, ))
        assert_size_stride(primals_7, (801, 768), (768, 1))
        assert_size_stride(view, (3481, 128), (128, 1))
        assert_size_stride(constant_pad_nd_1, (1, 385), (385, 1))
        assert_size_stride(bitwise_not, (1, 384, 1), (384, 1, 1))
        assert_size_stride(getitem_1, (1, 384, 1), (384, 1, 1))
        assert_size_stride(rsqrt, (1, 384, 1), (384, 1, 1))
        assert_size_stride(permute_3, (801, 384), (1, 801))
        assert_size_stride(le_1, (1, 3481, 768), (2673408, 768, 1))
        assert_size_stride(tangents_1, (1, 384, 768), (294912, 768, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((801, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_4, permute_6], Original ATen: [aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:55
            extern_kernels.mm(permute_3, reinterpret_tensor(tangents_1, (384, 768), (768, 1), 0), out=buf0)
            del permute_3
            buf1 = empty_strided_cuda((768, 804), (1, 768), torch.float32)
            # Topologically Sorted Source Nodes: [permute_4, ], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_t_0:56
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_t_0.run(primals_7, buf1, 617472, stream=stream0)
            del primals_7
            buf2 = empty_strided_cuda((384, 804), (804, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_4, permute_4, ], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:57
            extern_kernels.mm(reinterpret_tensor(tangents_1, (384, 768), (768, 1), 0), buf1, out=buf2)
            del buf1
            buf5 = empty_strided_cuda((1, 384, 801), (307584, 801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [, view_5, mul_3, mul_4, sum_2, layer_norm, mul_5, sum_3, mul_6, sub_3, sub_4, div_1, mul_7], Original ATen: [aten.mm, aten.view, aten.native_layer_norm_backward, aten.native_layer_norm]
            # [Provenance debug handles] triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_1:58
            stream0 = get_raw_stream(0)
            triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_1.run(buf2, primals_5, primals_4, getitem_1, rsqrt, buf5, 384, 801, stream=stream0)
            del primals_5
            buf6 = empty_strided_cuda((801, 3), (1, 801), torch.float32)
            buf8 = empty_strided_cuda((801, 3), (1, 801), torch.float32)
            # Topologically Sorted Source Nodes: [, view_5, layer_norm, mul_8, sum_4, sum_5], Original ATen: [aten.mm, aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused_mm_native_layer_norm_native_layer_norm_backward_view_2:59
            stream0 = get_raw_stream(0)
            triton_red_fused_mm_native_layer_norm_native_layer_norm_backward_view_2.run(buf2, primals_4, getitem_1, rsqrt, buf6, buf8, 2403, 128, stream=stream0)
            del buf2
            del getitem_1
            del primals_4
            del rsqrt
            buf7 = empty_strided_cuda((801, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [, view_5, layer_norm, mul_8, sum_4], Original ATen: [aten.mm, aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_3:60
            stream0 = get_raw_stream(0)
            triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_3.run(buf6, buf7, 801, 3, stream=stream0)
            del buf6
            buf9 = empty_strided_cuda((801, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [, view_5, sum_5], Original ATen: [aten.mm, aten.view, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_3:61
            stream0 = get_raw_stream(0)
            triton_per_fused_mm_native_layer_norm_native_layer_norm_backward_view_3.run(buf8, buf9, 801, 3, stream=stream0)
            del buf8
            buf10 = empty_strided_cuda((1, 3482, 768), (2674176, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [avg_1, where_1, clamp, unsqueeze, div_2, neg, full, _generalized_scatter, _generalized_scatter_1, add_3, full_2, cumsum_indices_2, scatter_add], Original ATen: [aten.masked_fill, aten.clamp, aten.unsqueeze, aten.div, aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_4:62
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_4.run(buf10, 2674176, stream=stream0)
            # Topologically Sorted Source Nodes: [avg_1, where_1, clamp, unsqueeze, div_2, neg, full, _generalized_scatter, _generalized_scatter_1, add_3, full_2, cumsum_indices_2, scatter_add], Original ATen: [aten.masked_fill, aten.clamp, aten.unsqueeze, aten.div, aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_5:63
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_5.run(constant_pad_nd_1, bitwise_not, tangents_1, primals_3, buf10, 295680, stream=stream0)
            del bitwise_not
            del constant_pad_nd_1
            del primals_3
            del tangents_1
            buf12 = empty_strided_cuda((1, 3481, 768), (2673408, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [constant_pad_nd_2, rev, cumsum_2], Original ATen: [aten.constant_pad_nd, aten.flip, aten.cumsum]
            # [Provenance debug handles] triton_red_fused_constant_pad_nd_cumsum_flip_6:64
            stream0 = get_raw_stream(0)
            triton_red_fused_constant_pad_nd_cumsum_flip_6.run(buf10, buf12, 768, 3481, stream=stream0)
            del buf10
            buf13 = empty_strided_cuda((1, 3481, 768), (2673408, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [avg_1, rev_1, where_2], Original ATen: [aten.masked_fill, aten.flip, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused_flip_masked_fill_threshold_backward_7:65
            stream0 = get_raw_stream(0)
            triton_poi_fused_flip_masked_fill_threshold_backward_7.run(le_1, buf12, buf13, 2673408, stream=stream0)
            del buf12
            del le_1
            buf14 = empty_strided_cuda((768, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [avg_1, rev_1, where_2, view_6, permute_7, permute_10], Original ATen: [aten.masked_fill, aten.flip, aten.threshold_backward, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:66
            extern_kernels.mm(reinterpret_tensor(buf13, (768, 3481), (1, 768), 0), view, out=buf14)
            del view
            buf15 = empty_strided_cuda((3481, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [avg_1, rev_1, where_2, view_6, input_1, permute_9, mm_5], Original ATen: [aten.masked_fill, aten.flip, aten.threshold_backward, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:67
            extern_kernels.mm(reinterpret_tensor(buf13, (3481, 768), (768, 1), 0), primals_1, out=buf15)
            del buf13
            del primals_1
        return (buf14, reinterpret_tensor(buf15, (1, 3481, 128), (445568, 128, 1), 0), None, buf5, buf7, buf9, buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((768, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    primals_4 = rand_strided((1, 384, 801), (307584, 801, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((801, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    view = rand_strided((3481, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    constant_pad_nd_1 = rand_strided((1, 385), (385, 1), device='cuda:0', dtype=torch.int64)
    bitwise_not = rand_strided((1, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.bool)
    getitem_1 = rand_strided((1, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt = rand_strided((1, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.float32)
    permute_3 = rand_strided((801, 384), (1, 801), device='cuda:0', dtype=torch.float32)
    le_1 = rand_strided((1, 3481, 768), (2673408, 768, 1), device='cuda:0', dtype=torch.bool)
    tangents_1 = rand_strided((1, 384, 768), (294912, 768, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_3, primals_4, primals_5, primals_7, view, constant_pad_nd_1, bitwise_not, getitem_1, rsqrt, permute_3, le_1, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
