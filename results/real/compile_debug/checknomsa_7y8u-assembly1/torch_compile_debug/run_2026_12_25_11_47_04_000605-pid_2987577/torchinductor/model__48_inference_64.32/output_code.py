# AOT ID: ['48_inference']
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


# kernel path: /tmp/mf_real_inductor_3857048/cz/cczl4c6xidluoy7isvkusohpml6qwgzo37jxmwtmbfkftrb6cnoc.py
# Topologically Sorted Source Nodes: [frame_average_mask, points, num], Original ATen: [aten.view, aten.mul, aten.permute, aten.sum]
# Source node to ATen node mapping:
#   frame_average_mask => view
#   num => permute, sum_1
#   points => mul
# Graph fragment:
#   %arg0_1 : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %view : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%arg1_1, [1, 3136, 1]), kwargs = {})
#   %mul : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %view), kwargs = {})
#   %permute : Tensor "f32[1, 3, 3136][9408, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul, [0, 2, 1]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%permute, [2]), kwargs = {})
#   return %buf0
triton_red_fused_mul_permute_sum_view_0 = async_compile.triton('triton_red_fused_mul_permute_sum_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 128, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i1', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_mul_permute_sum_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 38232, 'r0_': 3136}}
)
@triton.jit
def triton_red_fused_mul_permute_sum_view_0(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 75
    r0_numel = 126
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 3
    x0 = (xindex % 3)
    _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = r0_2 + 126*x1
        tmp1 = tl.full([1, 1], 3136, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 3*r0_2 + 378*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr1 + (r0_2 + 126*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tmp3 * tmp5
        tmp7 = tl.full(tmp6.shape, 0, tmp6.dtype)
        tmp8 = tl.where(tmp2, tmp6, tmp7)
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/22/c22xn2flqi3cfza6pxswzvfb3mfpk7fqkqyu3f7cdovvovfoztfz.py
# Topologically Sorted Source Nodes: [frame_average_mask, points, num], Original ATen: [aten.view, aten.mul, aten.permute, aten.sum]
# Source node to ATen node mapping:
#   frame_average_mask => view
#   num => permute, sum_1
#   points => mul
# Graph fragment:
#   %buf0 : Tensor "f32[1, 3, 25][75, 1, 3]cuda:0" = PlaceHolder[target=buf0]
#   %view : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%arg1_1, [1, 3136, 1]), kwargs = {})
#   %mul : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %view), kwargs = {})
#   %permute : Tensor "f32[1, 3, 3136][9408, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul, [0, 2, 1]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%permute, [2]), kwargs = {})
#   return %sum_1
triton_per_fused_mul_permute_sum_view_1 = async_compile.triton('triton_per_fused_mul_permute_sum_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mul_permute_sum_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 121, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_mul_permute_sum_view_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*r0_1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/a6/ca6vjtemkrhnd2fwc4lx5laco6o3iazfdy67g4incr75nay4wrcz.py
# Topologically Sorted Source Nodes: [frame_average_mask, float_1, den], Original ATen: [aten.view, aten._to_copy, aten.sum]
# Source node to ATen node mapping:
#   den => sum_2, view_2
#   float_1 => convert_element_type
#   frame_average_mask => view
# Graph fragment:
#   %arg1_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %view : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%arg1_1, [1, 3136, 1]), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view, torch.float32), kwargs = {})
#   %view_2 : Tensor "f32[1, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type, [1, 3136]), kwargs = {})
#   %sum_2 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_2, [1]), kwargs = {})
#   return %sum_2
triton_red_fused__to_copy_sum_view_2 = async_compile.triton('triton_red_fused__to_copy_sum_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 4096},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'out_ptr0': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 3136}}
)
@triton.jit
def triton_red_fused__to_copy_sum_view_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 3136
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0).to(tl.int1)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp3, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/4p/c4p62ov3dlsdd3umqtndisupf3sczoargdoi3hqg2grfa6wib4p5.py
# Topologically Sorted Source Nodes: [frame_average_mask, points, num, den, clamp, centroid, centered_points, centered_points_1], Original ATen: [aten.view, aten.mul, aten.clamp, aten.div, aten.sub]
# Source node to ATen node mapping:
#   centered_points => sub
#   centered_points_1 => mul_1
#   centroid => div
#   clamp => clamp_min
#   den => view_3
#   frame_average_mask => view
#   num => view_1
#   points => mul
# Graph fragment:
#   %arg0_1 : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %sum_1 : Tensor "f32[1, 3][3, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %sum_2 : Tensor "f32[1][1]cuda:0" = PlaceHolder[target=sum_2]
#   %view : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%arg1_1, [1, 3136, 1]), kwargs = {})
#   %mul : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %view), kwargs = {})
#   %view_1 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_1, [1, 1, 3]), kwargs = {})
#   %view_3 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_2, [1, 1, 1]), kwargs = {})
#   %clamp_min : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%view_3, 1), kwargs = {})
#   %div : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_1, %clamp_min), kwargs = {})
#   %sub : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul, %div), kwargs = {})
#   %mul_1 : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %view), kwargs = {})
#   return %mul_1
triton_poi_fused_clamp_div_mul_sub_view_3 = async_compile.triton('triton_poi_fused_clamp_div_mul_sub_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i1', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clamp_div_mul_sub_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 112908}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_div_mul_sub_view_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 * tmp2
    tmp7 = 1.0
    tmp8 = triton_helpers.maximum(tmp6, tmp7)
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 - tmp9
    tmp11 = tmp10 * tmp2
    tl.store(out_ptr0 + (x2), tmp11, xmask)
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
        arg0_1, arg1_1 = args
        args.clear()
        assert_size_stride(arg0_1, (1, 3136, 3), (9408, 3, 1))
        assert_size_stride(arg1_1, (1, 3136), (3136, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 3, 25), (75, 1, 3), torch.float32)
            # Topologically Sorted Source Nodes: [frame_average_mask, points, num], Original ATen: [aten.view, aten.mul, aten.permute, aten.sum]
            # [Provenance debug handles] triton_red_fused_mul_permute_sum_view_0:1
            stream0 = get_raw_stream(0)
            triton_red_fused_mul_permute_sum_view_0.run(arg0_1, arg1_1, buf0, 75, 126, stream=stream0)
            buf1 = empty_strided_cuda((1, 3), (3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [frame_average_mask, points, num], Original ATen: [aten.view, aten.mul, aten.permute, aten.sum]
            # [Provenance debug handles] triton_per_fused_mul_permute_sum_view_1:2
            stream0 = get_raw_stream(0)
            triton_per_fused_mul_permute_sum_view_1.run(buf0, buf1, 3, 25, stream=stream0)
            del buf0
            buf2 = empty_strided_cuda((1, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [frame_average_mask, float_1, den], Original ATen: [aten.view, aten._to_copy, aten.sum]
            # [Provenance debug handles] triton_red_fused__to_copy_sum_view_2:3
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_sum_view_2.run(arg1_1, buf2, 1, 3136, stream=stream0)
            buf3 = empty_strided_cuda((1, 3136, 3), (9408, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [frame_average_mask, points, num, den, clamp, centroid, centered_points, centered_points_1], Original ATen: [aten.view, aten.mul, aten.clamp, aten.div, aten.sub]
            # [Provenance debug handles] triton_poi_fused_clamp_div_mul_sub_view_3:4
            stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_div_mul_sub_view_3.run(arg0_1, arg1_1, buf1, buf2, buf3, 9408, stream=stream0)
            del arg0_1
            del arg1_1
            del buf1
            del buf2
            buf4 = empty_strided_cuda((3, 3), (3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [covariance, ], Original ATen: [aten.unsqueeze, aten.permute, aten.view, aten.bmm]
            # [Provenance debug handles] extern_kernels.mm:5
            extern_kernels.mm(reinterpret_tensor(buf3, (3, 3136), (1, 3), 0), reinterpret_tensor(buf3, (3136, 3), (3, 1), 0), out=buf4)
            # Topologically Sorted Source Nodes: [, covariance, linalg_eigh], Original ATen: [aten.bmm, aten.view, aten.permute, aten._linalg_eigh]
            # [Provenance debug handles] torch.ops.aten._linalg_eigh.default:6
            buf5 = torch.ops.aten._linalg_eigh.default(reinterpret_tensor(buf4, (1, 3, 3), (9, 3, 1), 0))
            del buf4
            buf7 = buf5[1]
            assert_size_stride(buf7, (1, 3, 3), (9, 1, 3), 'torch.ops.aten._linalg_eigh.default')
            assert_alignment(buf7, 16, 'torch.ops.aten._linalg_eigh.default')
            del buf5
        return (buf3, buf7, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((1, 3136, 3), (9408, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 3136), (3136, 1), device='cuda:0', dtype=torch.bool)
    fn = lambda: call([arg0_1, arg1_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
