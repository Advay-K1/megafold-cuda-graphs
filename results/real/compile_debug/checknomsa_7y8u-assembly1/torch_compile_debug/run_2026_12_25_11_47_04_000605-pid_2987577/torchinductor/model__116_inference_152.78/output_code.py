# AOT ID: ['116_inference']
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


# kernel path: /tmp/mf_real_inductor_3857048/wq/cwq335ya6vgqyn4dnyqlirtfpqhke3ftuhbt355vmlt3avbxiumj.py
# Topologically Sorted Source Nodes: [getitem_2, true_coords, weights_1, weights_2, mul_3, sum_1, getitem_1, pred_coords, mul_4, sum_3], Original ATen: [aten.unsqueeze, aten.mul, aten.view, aten.sum]
# Source node to ATen node mapping:
#   getitem_1 => unsqueeze
#   getitem_2 => unsqueeze_1
#   mul_3 => mul_3
#   mul_4 => mul_4
#   pred_coords => mul
#   sum_1 => sum_1
#   sum_3 => sum_3
#   true_coords => mul_1
#   weights_1 => convert_element_type_default
#   weights_2 => view
# Graph fragment:
#   %arg2_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "b8[49, 3136][0, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg0_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %unsqueeze_1 : Tensor "b8[49, 3136, 1][0, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg2_1, %unsqueeze_1), kwargs = {})
#   %convert_element_type_default : Tensor "f32[49, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float32), kwargs = {})
#   %view : Tensor "f32[49, 3136, 1][3136, 1, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_default, [49, 3136, 1]), kwargs = {})
#   %mul_3 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %view), kwargs = {})
#   %sum_1 : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_3, [1], True), kwargs = {})
#   %unsqueeze : Tensor "b8[49, 3136, 1][0, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %unsqueeze), kwargs = {})
#   %mul_4 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %view), kwargs = {})
#   %sum_3 : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_4, [1], True), kwargs = {})
#   return %buf0,%buf4
triton_red_fused_mul_sum_unsqueeze_view_0 = async_compile.triton('triton_red_fused_mul_sum_unsqueeze_view_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i1', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_mul_sum_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3746736, 'r0_': 3150}}
)
@triton.jit
def triton_red_fused_mul_sum_unsqueeze_view_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3675
    r0_numel = 126
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = ((xindex // 3) % 25)
    x0 = (xindex % 3)
    x2 = xindex // 75
    _tmp11 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x4 = xindex
    _tmp19 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        tmp0 = r0_3 + 126*x1
        tmp1 = tl.full([1, 1], 3136, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 3*r0_3 + 378*x1 + 9408*x2), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr1 + (r0_3 + 126*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tmp3 * tmp5
        tmp7 = tmp6 * tmp5
        tmp8 = tl.full(tmp7.shape, 0, tmp7.dtype)
        tmp9 = tl.where(tmp2, tmp7, tmp8)
        tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
        tmp12 = _tmp11 + tmp10
        _tmp11 = tl.where(r0_mask & xmask, tmp12, _tmp11)
        tmp13 = tl.load(in_ptr2 + (x0 + 3*r0_3 + 378*x1 + 9408*x2), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp14 = tmp13 * tmp5
        tmp15 = tmp14 * tmp5
        tmp16 = tl.full(tmp15.shape, 0, tmp15.dtype)
        tmp17 = tl.where(tmp2, tmp15, tmp16)
        tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
        tmp20 = _tmp19 + tmp18
        _tmp19 = tl.where(r0_mask & xmask, tmp20, _tmp19)
    tmp11 = tl.sum(_tmp11, 1)[:, None]
    tmp19 = tl.sum(_tmp19, 1)[:, None]
    tl.store(out_ptr0 + (x4), tmp11, xmask)
    tl.store(out_ptr1 + (x4), tmp19, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/tk/ctk3gxbkwd7zl4c4rutupzfrdkj7ndw2tsky5a5yuj3zqnwixcy7.py
# Topologically Sorted Source Nodes: [getitem_2, true_coords, weights_1, weights_2, mul_3, sum_1], Original ATen: [aten.unsqueeze, aten.mul, aten.view, aten.sum]
# Source node to ATen node mapping:
#   getitem_2 => unsqueeze_1
#   mul_3 => mul_3
#   sum_1 => sum_1
#   true_coords => mul_1
#   weights_1 => convert_element_type_default
#   weights_2 => view
# Graph fragment:
#   %buf0 : Tensor "f32[49, 1, 3, 25][75, 3680, 1, 3]cuda:0" = PlaceHolder[target=buf0]
#   %unsqueeze_1 : Tensor "b8[49, 3136, 1][0, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg2_1, %unsqueeze_1), kwargs = {})
#   %convert_element_type_default : Tensor "f32[49, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float32), kwargs = {})
#   %view : Tensor "f32[49, 3136, 1][3136, 1, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_default, [49, 3136, 1]), kwargs = {})
#   %mul_3 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %view), kwargs = {})
#   %sum_1 : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_3, [1], True), kwargs = {})
#   return %sum_1
triton_per_fused_mul_sum_unsqueeze_view_1 = async_compile.triton('triton_per_fused_mul_sum_unsqueeze_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mul_sum_unsqueeze_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 15876, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_mul_sum_unsqueeze_view_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 147
    r0_numel = 25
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
    x0 = (xindex % 3)
    x1 = xindex // 3
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*r0_2 + 75*x1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/4y/c4yj5zfqes7wd5fdtupw6o6x5m6a36tysm4tqlmmy6ugjjnchn72.py
# Topologically Sorted Source Nodes: [weights_1, weights_2, sum_2, sum_4], Original ATen: [aten.mul, aten.view, aten.sum]
# Source node to ATen node mapping:
#   sum_2 => sum_2
#   sum_4 => sum_4
#   weights_1 => convert_element_type_default
#   weights_2 => view
# Graph fragment:
#   %arg1_1 : Tensor "b8[49, 3136][0, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convert_element_type_default : Tensor "f32[49, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float32), kwargs = {})
#   %view : Tensor "f32[49, 3136, 1][3136, 1, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_default, [49, 3136, 1]), kwargs = {})
#   %sum_2 : Tensor "f32[49, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view, [1], True), kwargs = {})
#   %sum_4 : Tensor "f32[49, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view, [1], True), kwargs = {})
#   return %sum_2,%sum_4
triton_red_fused_mul_sum_view_2 = async_compile.triton('triton_red_fused_mul_sum_view_2', '''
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
    triton_meta={'signature': {'in_ptr0': '*i1', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_mul_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 784, 'r0_': 3136}}
)
@triton.jit
def triton_red_fused_mul_sum_view_2(in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 3136
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x0 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.int1)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask & xmask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp3, xmask)
    tl.store(out_ptr1 + (x0), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/zw/czwipfiqkaga7uzrku4fhowpyfyzp5jumrazwfqz5zk4hiosmnqk.py
# Topologically Sorted Source Nodes: [weights_1, weights_2, getitem_1, pred_coords, mul_4, sum_3, pred_centroid], Original ATen: [aten.mul, aten.view, aten.unsqueeze, aten.sum, aten.div]
# Source node to ATen node mapping:
#   getitem_1 => unsqueeze
#   mul_4 => mul_4
#   pred_centroid => div_1
#   pred_coords => mul
#   sum_3 => sum_3
#   weights_1 => convert_element_type_default
#   weights_2 => view
# Graph fragment:
#   %buf4 : Tensor "f32[49, 1, 3, 25][75, 3680, 1, 3]cuda:0" = PlaceHolder[target=buf4]
#   %sum_3 : Tensor "f32[49, 1, 3][3, 147, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %sum_4 : Tensor "f32[49, 1, 1][1, 49, 49]cuda:0" = PlaceHolder[target=sum_4]
#   %convert_element_type_default : Tensor "f32[49, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float32), kwargs = {})
#   %view : Tensor "f32[49, 3136, 1][3136, 1, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_default, [49, 3136, 1]), kwargs = {})
#   %unsqueeze : Tensor "b8[49, 3136, 1][0, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %unsqueeze), kwargs = {})
#   %mul_4 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %view), kwargs = {})
#   %sum_3 : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_4, [1], True), kwargs = {})
#   %div_1 : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_3, %sum_4), kwargs = {})
#   return %sum_3,%div_1
triton_per_fused_div_mul_sum_unsqueeze_view_3 = async_compile.triton('triton_per_fused_div_mul_sum_unsqueeze_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_div_mul_sum_unsqueeze_view_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 15876, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_div_mul_sum_unsqueeze_view_3(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 147
    r0_numel = 25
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
    x0 = (xindex % 3)
    x1 = xindex // 3
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*r0_2 + 75*x1), r0_mask & xmask, other=0.0)
    tmp5 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/v2/cv2ltw5izcmjq2rgvzzic2ch3ce6jvp3vgmwiuoolrtj54ili74m.py
# Topologically Sorted Source Nodes: [getitem_2, true_coords, weights_1, weights_2, true_centroid, true_coords_centered, mul_5, getitem_1, pred_coords, pred_coords_centered], Original ATen: [aten.unsqueeze, aten.mul, aten.view, aten.div, aten.sub]
# Source node to ATen node mapping:
#   getitem_1 => unsqueeze
#   getitem_2 => unsqueeze_1
#   mul_5 => mul_5
#   pred_coords => mul
#   pred_coords_centered => sub_1
#   true_centroid => div
#   true_coords => mul_1
#   true_coords_centered => sub
#   weights_1 => convert_element_type_default
#   weights_2 => view
# Graph fragment:
#   %arg2_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1_1 : Tensor "b8[49, 3136][0, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %sum_1 : Tensor "f32[49, 1, 3][3, 147, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %sum_2 : Tensor "f32[49, 1, 1][1, 49, 49]cuda:0" = PlaceHolder[target=sum_2]
#   %sub : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=sub]
#   %arg0_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %div_1 : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=div_1]
#   %unsqueeze_1 : Tensor "b8[49, 3136, 1][0, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg2_1, %unsqueeze_1), kwargs = {})
#   %convert_element_type_default : Tensor "f32[49, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float32), kwargs = {})
#   %view : Tensor "f32[49, 3136, 1][3136, 1, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_default, [49, 3136, 1]), kwargs = {})
#   %div : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, %sum_2), kwargs = {})
#   %sub : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_1, %div), kwargs = {})
#   %mul_5 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view, %sub), kwargs = {})
#   %unsqueeze : Tensor "b8[49, 3136, 1][0, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %unsqueeze), kwargs = {})
#   %sub_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul, %div_1), kwargs = {})
#   return %sub,%mul_5,%sub_1
triton_poi_fused_div_mul_sub_unsqueeze_view_4 = async_compile.triton('triton_poi_fused_div_mul_sub_unsqueeze_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i1', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_mul_sub_unsqueeze_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 3, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 14752920}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_mul_sub_unsqueeze_view_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 460992
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x1 = ((xindex // 3) % 3136)
    x0 = (xindex % 3)
    x2 = xindex // 9408
    tmp0 = tl.load(in_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x3), xmask)
    tmp11 = tl.load(in_ptr5 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 * tmp2
    tmp6 = (tmp4 / tmp5)
    tmp7 = tmp3 - tmp6
    tmp8 = tmp2 * tmp7
    tmp10 = tmp9 * tmp2
    tmp12 = tmp10 - tmp11
    tl.store(out_ptr0 + (x3), tmp7, xmask)
    tl.store(out_ptr1 + (x3), tmp8, xmask)
    tl.store(out_ptr2 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/t4/ct4hh3np3nwc7a37rdf34alz32ujlbwvwfonswx5mucfl7appxqv.py
# Topologically Sorted Source Nodes: [abs_1, le, any_1], Original ATen: [aten.abs, aten.le, aten.any]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   any_1 => any_1
#   le => le
# Graph fragment:
#   %getitem_1 : Tensor "f32[49, 3][3, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %abs_1 : Tensor "f32[49, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%getitem_1,), kwargs = {})
#   %le : Tensor "b8[49, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_1, 1e-15), kwargs = {})
#   %any_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.default](args = (%le,), kwargs = {})
#   return %any_1
triton_per_fused_abs_any_le_5 = async_compile.triton('triton_per_fused_abs_any_le_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*i1', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_abs_any_le_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 588}}
)
@triton.jit
def triton_per_fused_abs_any_le_5(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 147
    R0_BLOCK: tl.constexpr = 256
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, other=0.0)
    tmp1 = tl_math.abs(tmp0)
    tmp2 = 1e-15
    tmp3 = tmp1 <= tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask, tmp4, False)
    tmp7 = triton_helpers.any(tmp6, 1)[:, None].to(tl.int1)
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp7, None)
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
        assert_size_stride(arg0_1, (49, 3136, 3), (9408, 3, 1))
        assert_size_stride(arg1_1, (49, 3136), (0, 1))
        assert_size_stride(arg2_1, (49, 3136, 3), (9408, 3, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((49, 1, 3, 25), (75, 3680, 1, 3), torch.float32)
            buf4 = empty_strided_cuda((49, 1, 3, 25), (75, 3680, 1, 3), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_2, true_coords, weights_1, weights_2, mul_3, sum_1, getitem_1, pred_coords, mul_4, sum_3], Original ATen: [aten.unsqueeze, aten.mul, aten.view, aten.sum]
            # [Provenance debug handles] triton_red_fused_mul_sum_unsqueeze_view_0:1
            stream0 = get_raw_stream(0)
            triton_red_fused_mul_sum_unsqueeze_view_0.run(arg2_1, arg1_1, arg0_1, buf0, buf4, 3675, 126, stream=stream0)
            buf1 = empty_strided_cuda((49, 1, 3), (3, 147, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_2, true_coords, weights_1, weights_2, mul_3, sum_1], Original ATen: [aten.unsqueeze, aten.mul, aten.view, aten.sum]
            # [Provenance debug handles] triton_per_fused_mul_sum_unsqueeze_view_1:2
            stream0 = get_raw_stream(0)
            triton_per_fused_mul_sum_unsqueeze_view_1.run(buf0, buf1, 147, 25, stream=stream0)
            del buf0
            buf2 = empty_strided_cuda((49, 1, 1), (1, 49, 49), torch.float32)
            buf6 = empty_strided_cuda((49, 1, 1), (1, 49, 49), torch.float32)
            # Topologically Sorted Source Nodes: [weights_1, weights_2, sum_2, sum_4], Original ATen: [aten.mul, aten.view, aten.sum]
            # [Provenance debug handles] triton_red_fused_mul_sum_view_2:3
            stream0 = get_raw_stream(0)
            triton_red_fused_mul_sum_view_2.run(arg1_1, buf2, buf6, 49, 3136, stream=stream0)
            buf5 = empty_strided_cuda((49, 1, 3), (3, 147, 1), torch.float32)
            buf7 = reinterpret_tensor(buf5, (49, 1, 3), (3, 3, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [weights_1, weights_2, getitem_1, pred_coords, mul_4, sum_3, pred_centroid], Original ATen: [aten.mul, aten.view, aten.unsqueeze, aten.sum, aten.div]
            # [Provenance debug handles] triton_per_fused_div_mul_sum_unsqueeze_view_3:4
            stream0 = get_raw_stream(0)
            triton_per_fused_div_mul_sum_unsqueeze_view_3.run(buf7, buf4, buf6, 147, 25, stream=stream0)
            del buf4
            del buf6
            buf3 = empty_strided_cuda((49, 3136, 3), (9408, 3, 1), torch.float32)
            buf8 = empty_strided_cuda((49, 3136, 3), (9408, 3, 1), torch.float32)
            buf9 = empty_strided_cuda((49, 3136, 3), (9408, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_2, true_coords, weights_1, weights_2, true_centroid, true_coords_centered, mul_5, getitem_1, pred_coords, pred_coords_centered], Original ATen: [aten.unsqueeze, aten.mul, aten.view, aten.div, aten.sub]
            # [Provenance debug handles] triton_poi_fused_div_mul_sub_unsqueeze_view_4:5
            stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_sub_unsqueeze_view_4.run(arg2_1, arg1_1, buf1, buf2, arg0_1, buf7, buf3, buf8, buf9, 460992, stream=stream0)
            del arg0_1
            del arg1_1
            del arg2_1
            del buf1
            del buf2
            buf10 = empty_strided_cuda((49, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [weights_1, weights_2, mul_5, cov_matrix, getitem_1, pred_coords, pred_coords_centered], Original ATen: [aten.mul, aten.view, aten.unsqueeze, aten.permute, aten.sub, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:6
            extern_kernels.bmm(reinterpret_tensor(buf8, (49, 3, 3136), (9408, 1, 3), 0), buf9, out=buf10)
            del buf8
            del buf9
            # Topologically Sorted Source Nodes: [cov_matrix, svd], Original ATen: [aten.view, aten.permute, aten._linalg_svd]
            # [Provenance debug handles] torch.ops.aten._linalg_svd.default:7
            buf11 = torch.ops.aten._linalg_svd.default(buf10)
            del buf10
            buf12 = buf11[0]
            assert_size_stride(buf12, (49, 3, 3), (9, 1, 3), 'torch.ops.aten._linalg_svd.default')
            assert_alignment(buf12, 16, 'torch.ops.aten._linalg_svd.default')
            buf13 = buf11[1]
            assert_size_stride(buf13, (49, 3), (3, 1), 'torch.ops.aten._linalg_svd.default')
            assert_alignment(buf13, 16, 'torch.ops.aten._linalg_svd.default')
            buf14 = buf11[2]
            assert_size_stride(buf14, (49, 3, 3), (9, 3, 1), 'torch.ops.aten._linalg_svd.default')
            assert_alignment(buf14, 16, 'torch.ops.aten._linalg_svd.default')
            del buf11
            buf15 = empty_strided_cuda((), (), torch.bool)
            # Topologically Sorted Source Nodes: [abs_1, le, any_1], Original ATen: [aten.abs, aten.le, aten.any]
            # [Provenance debug handles] triton_per_fused_abs_any_le_5:8
            stream0 = get_raw_stream(0)
            triton_per_fused_abs_any_le_5.run(buf13, buf15, 1, 147, stream=stream0)
            del buf13
        return (buf15, buf7, buf3, reinterpret_tensor(buf14, (49, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf12, (49, 3, 3), (9, 3, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((49, 3136, 3), (9408, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((49, 3136), (0, 1), device='cuda:0', dtype=torch.bool)
    arg2_1 = rand_strided((49, 3136, 3), (9408, 3, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([arg0_1, arg1_1, arg2_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
