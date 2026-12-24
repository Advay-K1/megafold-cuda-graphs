# AOT ID: ['25_backward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/7u/c7uxulki43yl3qf52rfaoy3we3sxc5luvjzkwyio7mnvc3yomx6y.py
# Topologically Sorted Source Nodes: [input_2, getitem_3, out, mul_5, sum_3], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   getitem_3 => unsqueeze_6, unsqueeze_7, unsqueeze_8
#   input_2 => view_2
#   mul_5 => mul_5
#   out => mul_3
#   sum_3 => sum_3
# Graph fragment:
#   %tangents_1 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %mm : Tensor "bf16[147456, 128][128, 1]cuda:0" = PlaceHolder[target=mm]
#   %primals_6 : Tensor "b8[1][1]cuda:0" = PlaceHolder[target=primals_6]
#   %view_2 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 384, 384, 128]), kwargs = {})
#   %unsqueeze_6 : Tensor "b8[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_6, 1), kwargs = {})
#   %unsqueeze_7 : Tensor "b8[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "b8[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_7, 3), kwargs = {})
#   %mul_3 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_2, %unsqueeze_8), kwargs = {})
#   %mul_5 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %mul_3), kwargs = {})
#   %sum_3 : Tensor "f32[1, 1, 1, 128][128, 128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_5, [0, 1, 2], True), kwargs = {dtype: torch.float32})
#   return %buf0
triton_red_fused__unsafe_view_mul_sum_unsqueeze_0 = async_compile.triton('triton_red_fused__unsafe_view_mul_sum_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 131072, 'r0_': 256},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*bf16', 'in_ptr2': '*i1', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__unsafe_view_mul_sum_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 114294784, 'r0_': 0}}
)
@triton.jit
def triton_red_fused__unsafe_view_mul_sum_unsqueeze_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 131072
    r0_numel = 144
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 128)
    x1 = xindex // 128
    tmp2 = tl.load(in_ptr2 + (0)).to(tl.int1)
    tmp3 = tl.broadcast_to(tmp2, [1, 1])
    _tmp9 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_2 + 18432*x1), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (x0 + 128*r0_2 + 18432*x1), r0_mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tmp1 * tmp4
        tmp6 = tmp5.to(tl.float32)
        tmp7 = tmp0 * tmp6
        tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
        tmp10 = _tmp9 + tmp8
        _tmp9 = tl.where(r0_mask, tmp10, _tmp9)
    tmp9 = tl.sum(_tmp9, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp9, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/i5/ci5d57y4td2fvruirlhnam2vlsyo7euhpz47bxvs27rixaznmtxt.py
# Topologically Sorted Source Nodes: [input_2, getitem_3, out, mul_5, sum_3], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   getitem_3 => unsqueeze_6, unsqueeze_7, unsqueeze_8
#   input_2 => view_2
#   mul_5 => mul_5
#   out => mul_3
#   sum_3 => sum_3
# Graph fragment:
#   %buf0 : Tensor "f32[1, 1, 1, 128, 1024][131072, 131072, 131072, 1, 128]cuda:0" = PlaceHolder[target=buf0]
#   %view_2 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 384, 384, 128]), kwargs = {})
#   %unsqueeze_6 : Tensor "b8[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_6, 1), kwargs = {})
#   %unsqueeze_7 : Tensor "b8[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "b8[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_7, 3), kwargs = {})
#   %mul_3 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_2, %unsqueeze_8), kwargs = {})
#   %mul_5 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %mul_3), kwargs = {})
#   %sum_3 : Tensor "f32[1, 1, 1, 128][128, 128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_5, [0, 1, 2], True), kwargs = {dtype: torch.float32})
#   return %sum_3
triton_red_fused__unsafe_view_mul_sum_unsqueeze_1 = async_compile.triton('triton_red_fused__unsafe_view_mul_sum_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 128, 'r0_': 1024},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__unsafe_view_mul_sum_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 525312, 'r0_': 0}}
)
@triton.jit
def triton_red_fused__unsafe_view_mul_sum_unsqueeze_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 1024
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/hi/chimvk522sfdguo7ud4rwirdlepqj5occ3k24tr2rtjlnpmxzwzz.py
# Topologically Sorted Source Nodes: [getitem_3, mul_6, convert_element_type_6, mul_7], Original ATen: [aten.unsqueeze, aten.mul, aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_6 => convert_element_type_6
#   getitem_3 => unsqueeze_6, unsqueeze_7, unsqueeze_8
#   mul_6 => mul_6
#   mul_7 => mul_7
# Graph fragment:
#   %tangents_1 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %primals_7 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_7]
#   %primals_6 : Tensor "b8[1][1]cuda:0" = PlaceHolder[target=primals_6]
#   %unsqueeze_6 : Tensor "b8[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_6, 1), kwargs = {})
#   %unsqueeze_7 : Tensor "b8[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "b8[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_7, 3), kwargs = {})
#   %mul_6 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %primals_7), kwargs = {})
#   %convert_element_type_6 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_6, torch.bfloat16), kwargs = {})
#   %mul_7 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_6, %unsqueeze_8), kwargs = {})
#   return %mul_7
triton_poi_fused__to_copy_mul_unsqueeze_2 = async_compile.triton('triton_poi_fused__to_copy_mul_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*i1', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_mul_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 150995456}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_mul_unsqueeze_2(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18874368
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 128)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (0)).to(tl.int1)
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK])
    tmp2 = tmp0 * tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp6 = tmp5.to(tl.float32)
    tmp7 = tmp3 * tmp6
    tl.store(out_ptr0 + (x2), tmp7, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/k6/ck6inwwkm7c6nbmvno27ztrq6krtsvqozrjk6dntle4qmwx4j66e.py
# Topologically Sorted Source Nodes: [convert_element_type_11], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_11 => convert_element_type_11
# Graph fragment:
#   %mm_1 : Tensor "bf16[128, 64][64, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %convert_element_type_11 : Tensor "f32[128, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_1, torch.float32), kwargs = {})
#   return %convert_element_type_11
triton_poi_fused__to_copy_3 = async_compile.triton('triton_poi_fused__to_copy_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 81920}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/vv/cvvffb3x76cqew6yphqdaxqbqprdims5wbl5vzquwwrseluia5dg.py
# Topologically Sorted Source Nodes: [view_5, convert_element_type_12, templates, unpack, getitem_1, templates_1, num, type_1, den, getitem_2, clamp, avg_template_repr, input_1, le, scalar_tensor, where, div_1], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.unsqueeze, aten.mul, aten.permute, aten.sum, aten.clamp, aten.div, aten.relu, aten.threshold_backward]
# Source node to ATen node mapping:
#   avg_template_repr => div
#   clamp => clamp_min
#   convert_element_type_12 => convert_element_type_12
#   den => sum_2
#   div_1 => div_1
#   getitem_1 => unsqueeze, unsqueeze_1, unsqueeze_2
#   getitem_2 => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   input_1 => relu
#   le => le
#   num => permute, sum_1
#   scalar_tensor => full_default
#   templates => add_1, convert_element_type, mul, mul_1, sub
#   templates_1 => mul_2
#   type_1 => convert_element_type_1
#   unpack => view
#   view_5 => view_5
#   where => where
# Graph fragment:
#   %primals_3 : Tensor "bf16[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %getitem_1 : Tensor "f32[4, 384, 384, 1][147456, 384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[4, 384, 384, 1][147456, 384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_4 : Tensor "b8[1, 4][4, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %sum_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %mm_2 : Tensor "bf16[147456, 64][64, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %view_5 : Tensor "bf16[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 384, 384, 64]), kwargs = {})
#   %convert_element_type_12 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_5, torch.float32), kwargs = {})
#   %convert_element_type : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_3, torch.float32), kwargs = {})
#   %sub : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_1), kwargs = {})
#   %add_1 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_2), kwargs = {})
#   %view : Tensor "f32[1, 4, 384, 384, 64][37748736, 9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_1, [1, 4, 384, 384, 64]), kwargs = {})
#   %unsqueeze : Tensor "b8[1, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_4, 2), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 3), kwargs = {})
#   %unsqueeze_2 : Tensor "b8[1, 4, 1, 1, 1][4, 1, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 4), kwargs = {})
#   %mul_2 : Tensor "f32[1, 4, 384, 384, 64][37748736, 9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view, %unsqueeze_2), kwargs = {})
#   %permute : Tensor "f32[1, 384, 384, 64, 4][37748736, 24576, 64, 1, 9437184]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_2, [0, 2, 3, 4, 1]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%permute, [4]), kwargs = {dtype: torch.float32})
#   %convert_element_type_1 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_4, torch.float32), kwargs = {})
#   %sum_2 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type_1, [1]), kwargs = {dtype: torch.float32})
#   %unsqueeze_3 : Tensor "f32[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 2), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %clamp_min : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_5, 1e-05), kwargs = {})
#   %div : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, %clamp_min), kwargs = {})
#   %relu : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%div,), kwargs = {})
#   %le : Tensor "b8[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le, %full_default, %convert_element_type_12), kwargs = {})
#   %div_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where, %clamp_min), kwargs = {})
#   return %sum_1,%div_1
triton_poi_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_threshold_backward_unsqueeze_view_4 = async_compile.triton('triton_poi_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_threshold_backward_unsqueeze_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 262144, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*i1', 'in_ptr6': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid2DWithYZOverflow', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_threshold_backward_unsqueeze_view_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 19, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 4718592, 'x': 169869824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_threshold_backward_unsqueeze_view_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 147456
    xnumel = 64
    yoffset = (tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 64*y0), xmask & ymask, eviction_policy='evict_last').to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (y0), ymask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr5 + (0)).to(tl.int1)
    tmp11 = tl.broadcast_to(tmp10, [1, 1])
    tmp14 = tl.load(in_ptr0 + (9437184 + x1 + 64*y0), xmask & ymask, eviction_policy='evict_last').to(tl.float32)
    tmp16 = tl.load(in_ptr1 + (147456 + y0), ymask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr2 + (147456 + y0), ymask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr5 + (1)).to(tl.int1)
    tmp23 = tl.broadcast_to(tmp22, [1, 1])
    tmp27 = tl.load(in_ptr0 + (18874368 + x1 + 64*y0), xmask & ymask, eviction_policy='evict_last').to(tl.float32)
    tmp29 = tl.load(in_ptr1 + (294912 + y0), ymask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr2 + (294912 + y0), ymask, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr5 + (2)).to(tl.int1)
    tmp36 = tl.broadcast_to(tmp35, [1, 1])
    tmp40 = tl.load(in_ptr0 + (28311552 + x1 + 64*y0), xmask & ymask, eviction_policy='evict_last').to(tl.float32)
    tmp42 = tl.load(in_ptr1 + (442368 + y0), ymask, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr2 + (442368 + y0), ymask, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr5 + (3)).to(tl.int1)
    tmp49 = tl.broadcast_to(tmp48, [1, 1])
    tmp63 = tl.load(in_ptr6 + (x1 + 64*y0), xmask & ymask, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp1 - tmp2
    tmp5 = tmp3 * tmp4
    tmp7 = tmp5 * tmp6
    tmp9 = tmp7 + tmp8
    tmp12 = tmp11.to(tl.float32)
    tmp13 = tmp9 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp17 = tmp15 - tmp16
    tmp19 = tmp17 * tmp18
    tmp20 = tmp19 * tmp6
    tmp21 = tmp20 + tmp8
    tmp24 = tmp23.to(tl.float32)
    tmp25 = tmp21 * tmp24
    tmp26 = tmp13 + tmp25
    tmp28 = tmp27.to(tl.float32)
    tmp30 = tmp28 - tmp29
    tmp32 = tmp30 * tmp31
    tmp33 = tmp32 * tmp6
    tmp34 = tmp33 + tmp8
    tmp37 = tmp36.to(tl.float32)
    tmp38 = tmp34 * tmp37
    tmp39 = tmp26 + tmp38
    tmp41 = tmp40.to(tl.float32)
    tmp43 = tmp41 - tmp42
    tmp45 = tmp43 * tmp44
    tmp46 = tmp45 * tmp6
    tmp47 = tmp46 + tmp8
    tmp50 = tmp49.to(tl.float32)
    tmp51 = tmp47 * tmp50
    tmp52 = tmp39 + tmp51
    tmp53 = tmp12 + tmp24
    tmp54 = tmp53 + tmp37
    tmp55 = tmp54 + tmp50
    tmp56 = 1e-05
    tmp57 = triton_helpers.maximum(tmp55, tmp56)
    tmp58 = (tmp52 / tmp57)
    tmp59 = tl.full([1, 1], 0, tl.int32)
    tmp60 = triton_helpers.maximum(tmp59, tmp58)
    tmp61 = 0.0
    tmp62 = tmp60 <= tmp61
    tmp64 = tmp63.to(tl.float32)
    tmp65 = tl.where(tmp62, tmp61, tmp64)
    tmp66 = (tmp65 / tmp57)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x1 + 64*y0), tmp66, xmask & ymask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/sq/csqyivfyc72zwf5o4goyvw44fnfnxz67vom3gyuxrnx3xdtbnvhu.py
# Topologically Sorted Source Nodes: [view_5, convert_element_type_12, templates, getitem_1, type_1, den, getitem_2, clamp, avg_template_repr, input_1, le, scalar_tensor, where, div_1, unsqueeze_9, expand, permute_6, mul_8, view_6, mul_10, mul_11, sum_4, mul_12, sum_5, mul_13, sub_2, sub_3, div_2, mul_14, mul_15, sum_6, convert_element_type_13], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.unsqueeze, aten.sum, aten.clamp, aten.div, aten.relu, aten.threshold_backward, aten.expand, aten.permute, aten.mul, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   avg_template_repr => div
#   clamp => clamp_min
#   convert_element_type_12 => convert_element_type_12
#   convert_element_type_13 => convert_element_type_13
#   den => sum_2
#   div_1 => div_1
#   div_2 => div_2
#   expand => expand
#   getitem_1 => unsqueeze, unsqueeze_1, unsqueeze_2
#   getitem_2 => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   input_1 => relu
#   le => le
#   mul_10 => mul_10
#   mul_11 => mul_11
#   mul_12 => mul_12
#   mul_13 => mul_13
#   mul_14 => mul_14
#   mul_15 => mul_15
#   mul_8 => mul_8
#   permute_6 => permute_6
#   scalar_tensor => full_default
#   sub_2 => sub_2
#   sub_3 => sub_3
#   sum_4 => sum_4
#   sum_5 => sum_5
#   sum_6 => sum_6
#   templates => convert_element_type, mul, sub
#   type_1 => convert_element_type_1
#   unsqueeze_9 => unsqueeze_9
#   view_5 => view_5
#   view_6 => view_6
#   where => where
# Graph fragment:
#   %div_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0" = PlaceHolder[target=div_1]
#   %primals_4 : Tensor "b8[1, 4][4, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_3 : Tensor "bf16[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %getitem_1 : Tensor "f32[4, 384, 384, 1][147456, 384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[4, 384, 384, 1][147456, 384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %sum_4 : Tensor "f32[4, 384, 384, 1][147456, 384, 1, 589824]cuda:0" = PlaceHolder[target=sum_4]
#   %sum_5 : Tensor "f32[4, 384, 384, 1][147456, 384, 1, 589824]cuda:0" = PlaceHolder[target=sum_5]
#   %view_5 : Tensor "bf16[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 384, 384, 64]), kwargs = {})
#   %convert_element_type_12 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_5, torch.float32), kwargs = {})
#   %convert_element_type : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_3, torch.float32), kwargs = {})
#   %sub : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %unsqueeze : Tensor "b8[1, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_4, 2), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 3), kwargs = {})
#   %unsqueeze_2 : Tensor "b8[1, 4, 1, 1, 1][4, 1, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 4), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_4, torch.float32), kwargs = {})
#   %sum_2 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type_1, [1]), kwargs = {dtype: torch.float32})
#   %unsqueeze_3 : Tensor "f32[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 2), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %clamp_min : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_5, 1e-05), kwargs = {})
#   %div : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, %clamp_min), kwargs = {})
#   %relu : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%div,), kwargs = {})
#   %le : Tensor "b8[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le, %full_default, %convert_element_type_12), kwargs = {})
#   %div_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where, %clamp_min), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[1, 384, 384, 64, 1][9437184, 24576, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_1, 4), kwargs = {})
#   %expand : Tensor "f32[1, 384, 384, 64, 4][9437184, 24576, 64, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_9, [1, 384, 384, 64, 4]), kwargs = {})
#   %permute_6 : Tensor "f32[1, 4, 384, 384, 64][9437184, 0, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%expand, [0, 4, 1, 2, 3]), kwargs = {})
#   %mul_8 : Tensor "f32[1, 4, 384, 384, 64][37748736, 9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_6, %unsqueeze_2), kwargs = {})
#   %view_6 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_8, [4, 384, 384, 64]), kwargs = {})
#   %mul_10 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_6, %primals_1), kwargs = {})
#   %mul_11 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, 64), kwargs = {})
#   %sum_4 : Tensor "f32[4, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_10, [3], True), kwargs = {})
#   %mul_12 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %mul), kwargs = {})
#   %sum_5 : Tensor "f32[4, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_12, [3], True), kwargs = {})
#   %mul_13 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %sum_5), kwargs = {})
#   %sub_2 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_11, %sum_4), kwargs = {})
#   %sub_3 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_2, %mul_13), kwargs = {})
#   %div_2 : Tensor "f32[4, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt, 64), kwargs = {})
#   %mul_14 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_2, %sub_3), kwargs = {})
#   %mul_15 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_6, %mul), kwargs = {})
#   %sum_6 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_15, [0, 1, 2]), kwargs = {})
#   %convert_element_type_13 : Tensor "bf16[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_14, torch.bfloat16), kwargs = {})
#   return %sum_4,%sum_5,%convert_element_type_13
triton_per_fused__to_copy_clamp_div_expand_mul_native_layer_norm_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_5 = async_compile.triton('triton_per_fused__to_copy_clamp_div_expand_mul_native_layer_norm_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1048576, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i1', 'in_ptr2': '*fp32', 'in_ptr3': '*bf16', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*bf16', 'ws_ptr': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'RSPLIT_SIZE': 'constexpr', 'NUM_STAGES': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'MixOrderReductionGrid', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_clamp_div_expand_mul_native_layer_norm_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': -1, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'RSPLIT_SIZE': 128}
)
@triton.jit
def triton_per_fused__to_copy_clamp_div_expand_mul_native_layer_norm_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, ws_ptr, xnumel, r0_numel, XBLOCK : tl.constexpr, RSPLIT_SIZE : tl.constexpr, NUM_STAGES : tl.constexpr):
    xnumel = 589824
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * RSPLIT_SIZE
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    accum0 = tl.full([R0_BLOCK], 0, tl.float32)[None, :]
    split_size = min(RSPLIT_SIZE, xnumel - xoffset)
    for _ in tl.range(0, split_size, XBLOCK, num_stages=NUM_STAGES):
        x0 = (xindex % 147456)
        x1 = xindex // 147456
        x5 = xindex
        xindex += XBLOCK
        tmp0 = tl.load(in_ptr0 + (r0_2 + 64*x0), None, eviction_policy='evict_last')
        tmp1 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.int1)
        tmp4 = tl.load(in_ptr2 + (r0_2), None, eviction_policy='evict_last')
        tmp9 = tl.load(in_ptr3 + (r0_2 + 64*x5), None).to(tl.float32)
        tmp11 = tl.load(in_ptr4 + (x5), None, eviction_policy='evict_last')
        tmp13 = tl.load(in_ptr5 + (x5), None, eviction_policy='evict_last')
        tmp2 = tmp1.to(tl.float32)
        tmp3 = tmp0 * tmp2
        tmp5 = tmp3 * tmp4
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
        tmp10 = tmp9.to(tl.float32)
        tmp12 = tmp10 - tmp11
        tmp14 = tmp12 * tmp13
        tmp15 = tmp5 * tmp14
        tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
        tmp18 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
        tmp19 = 0.015625
        tmp20 = tmp13 * tmp19
        tmp21 = 64.0
        tmp22 = tmp5 * tmp21
        tmp23 = tmp22 - tmp8
        tmp24 = tmp14 * tmp18
        tmp25 = tmp23 - tmp24
        tmp26 = tmp20 * tmp25
        tmp27 = tmp26.to(tl.float32)
        tmp28 = tmp3 * tmp14
        tl.store(out_ptr2 + (r0_2 + 64*x5), tmp27, None)
        tmp29 = tl.sum(tmp28, 0)
        tmp30 = accum0 + tmp29
        accum0 = tmp30
    tl.store(ws_ptr + (tl.program_id(0) + 0 * tl.num_programs(0)) * r0_numel + r0_index, accum0, r0_mask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/6v/c6vpuume23eemdau6kk6x2yad6osci75ge2nw27i6yfqw2t4immt.py
# Topologically Sorted Source Nodes: [view_5, convert_element_type_12, getitem_1, type_1, den, getitem_2, clamp, avg_template_repr, input_1, le, scalar_tensor, where, div_1, unsqueeze_9, expand, permute_6, mul_8, view_6, sum_7], Original ATen: [aten.view, aten._to_copy, aten.unsqueeze, aten.sum, aten.clamp, aten.div, aten.relu, aten.threshold_backward, aten.expand, aten.permute, aten.mul, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   avg_template_repr => div
#   clamp => clamp_min
#   convert_element_type_12 => convert_element_type_12
#   den => sum_2
#   div_1 => div_1
#   expand => expand
#   getitem_1 => unsqueeze, unsqueeze_1, unsqueeze_2
#   getitem_2 => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   input_1 => relu
#   le => le
#   mul_8 => mul_8
#   permute_6 => permute_6
#   scalar_tensor => full_default
#   sum_7 => sum_7
#   type_1 => convert_element_type_1
#   unsqueeze_9 => unsqueeze_9
#   view_5 => view_5
#   view_6 => view_6
#   where => where
# Graph fragment:
#   %div_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0" = PlaceHolder[target=div_1]
#   %primals_4 : Tensor "b8[1, 4][4, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %view_5 : Tensor "bf16[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 384, 384, 64]), kwargs = {})
#   %convert_element_type_12 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_5, torch.float32), kwargs = {})
#   %unsqueeze : Tensor "b8[1, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_4, 2), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 3), kwargs = {})
#   %unsqueeze_2 : Tensor "b8[1, 4, 1, 1, 1][4, 1, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 4), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_4, torch.float32), kwargs = {})
#   %sum_2 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type_1, [1]), kwargs = {dtype: torch.float32})
#   %unsqueeze_3 : Tensor "f32[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 2), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %clamp_min : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_5, 1e-05), kwargs = {})
#   %div : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, %clamp_min), kwargs = {})
#   %relu : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%div,), kwargs = {})
#   %le : Tensor "b8[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le, %full_default, %convert_element_type_12), kwargs = {})
#   %div_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where, %clamp_min), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[1, 384, 384, 64, 1][9437184, 24576, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_1, 4), kwargs = {})
#   %expand : Tensor "f32[1, 384, 384, 64, 4][9437184, 24576, 64, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_9, [1, 384, 384, 64, 4]), kwargs = {})
#   %permute_6 : Tensor "f32[1, 4, 384, 384, 64][9437184, 0, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%expand, [0, 4, 1, 2, 3]), kwargs = {})
#   %mul_8 : Tensor "f32[1, 4, 384, 384, 64][37748736, 9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_6, %unsqueeze_2), kwargs = {})
#   %view_6 : Tensor "f32[4, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_8, [4, 384, 384, 64]), kwargs = {})
#   %sum_7 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_6, [0, 1, 2]), kwargs = {})
#   return %sum_7
triton_red_fused__to_copy_clamp_div_expand_mul_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_6 = async_compile.triton('triton_red_fused__to_copy_clamp_div_expand_mul_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 1048576},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i1', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_clamp_div_expand_mul_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 37749248, 'r0_': 0}}
)
@triton.jit
def triton_red_fused__to_copy_clamp_div_expand_mul_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_6(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 589824
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp5 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
        roffset = r0_offset
        rindex = r0_index
        r0_1 = (r0_index % 147456)
        r0_2 = r0_index // 147456
        tmp0 = tl.load(in_ptr0 + (x0 + 64*r0_1), xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2), None, eviction_policy='evict_last').to(tl.int1)
        tmp2 = tmp1.to(tl.float32)
        tmp3 = tmp0 * tmp2
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp6 = _tmp5 + tmp4
        _tmp5 = tl.where(xmask, tmp6, _tmp5)
    tmp5 = tl.sum(_tmp5, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp5, xmask)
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
        primals_1, primals_2, primals_3, primals_4, primals_6, primals_7, getitem_1, rsqrt, view_1, mm, permute_4, tangents_1 = args
        args.clear()
        assert_size_stride(primals_1, (64, ), (1, ))
        assert_size_stride(primals_2, (64, ), (1, ))
        assert_size_stride(primals_3, (4, 384, 384, 64), (9437184, 24576, 64, 1))
        assert_size_stride(primals_4, (1, 4), (4, 1))
        assert_size_stride(primals_6, (1, ), (1, ))
        assert_size_stride(primals_7, (128, ), (1, ))
        assert_size_stride(getitem_1, (4, 384, 384, 1), (147456, 384, 1, 1))
        assert_size_stride(rsqrt, (4, 384, 384, 1), (147456, 384, 1, 1))
        assert_size_stride(view_1, (147456, 64), (64, 1))
        assert_size_stride(mm, (147456, 128), (128, 1))
        assert_size_stride(permute_4, (128, 64), (64, 1))
        assert_size_stride(tangents_1, (1, 384, 384, 128), (18874368, 49152, 128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 1, 1, 128, 1024), (131072, 131072, 131072, 1, 128), torch.float32)
            # Topologically Sorted Source Nodes: [input_2, getitem_3, out, mul_5, sum_3], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.mul, aten.sum]
            # [Provenance debug handles] triton_red_fused__unsafe_view_mul_sum_unsqueeze_0:246
            stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_mul_sum_unsqueeze_0.run(tangents_1, mm, primals_6, buf0, 131072, 144, stream=stream0)
            del mm
            buf1 = empty_strided_cuda((1, 1, 1, 128), (128, 128, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_2, getitem_3, out, mul_5, sum_3], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.mul, aten.sum]
            # [Provenance debug handles] triton_red_fused__unsafe_view_mul_sum_unsqueeze_1:247
            stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_mul_sum_unsqueeze_1.run(buf0, buf1, 128, 1024, stream=stream0)
            del buf0
            buf2 = empty_strided_cuda((1, 384, 384, 128), (18874368, 49152, 128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [getitem_3, mul_6, convert_element_type_6, mul_7], Original ATen: [aten.unsqueeze, aten.mul, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_mul_unsqueeze_2:248
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_mul_unsqueeze_2.run(tangents_1, primals_7, primals_6, buf2, 18874368, stream=stream0)
            del primals_6
            del primals_7
            del tangents_1
            buf3 = empty_strided_cuda((128, 64), (64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [getitem_3, mul_6, convert_element_type_6, mul_7, view_4, permute_2, permute_5], Original ATen: [aten.unsqueeze, aten.mul, aten._to_copy, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:249
            extern_kernels.mm(reinterpret_tensor(buf2, (128, 147456), (1, 128), 0), view_1, out=buf3)
            del view_1
            buf4 = empty_strided_cuda((147456, 64), (64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [getitem_3, mul_6, convert_element_type_6, mul_7, view_4, mm_2], Original ATen: [aten.unsqueeze, aten.mul, aten._to_copy, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:250
            extern_kernels.mm(reinterpret_tensor(buf2, (147456, 128), (128, 1), 0), permute_4, out=buf4)
            del buf2
            del permute_4
            buf5 = empty_strided_cuda((128, 64), (64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_11], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_3:251
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_3.run(buf3, buf5, 8192, stream=stream0)
            del buf3
            buf6 = empty_strided_cuda((1, 384, 384, 64), (9437184, 24576, 64, 1), torch.float32)
            buf7 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [view_5, convert_element_type_12, templates, unpack, getitem_1, templates_1, num, type_1, den, getitem_2, clamp, avg_template_repr, input_1, le, scalar_tensor, where, div_1], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.unsqueeze, aten.mul, aten.permute, aten.sum, aten.clamp, aten.div, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_threshold_backward_unsqueeze_view_4:252
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_threshold_backward_unsqueeze_view_4.run(buf7, primals_3, getitem_1, rsqrt, primals_1, primals_2, primals_4, buf4, 147456, 64, stream=stream0)
            del buf4
            del primals_2
            buf13 = empty_strided_cuda((4, 384, 384, 64), (9437184, 24576, 64, 1), torch.bfloat16)
            # Call mix order reduction kernel
            # Topologically Sorted Source Nodes: [view_5, convert_element_type_12, templates, getitem_1, type_1, den, getitem_2, clamp, avg_template_repr, input_1, le, scalar_tensor, where, div_1, unsqueeze_9, expand, permute_6, mul_8, view_6, mul_10, mul_11, sum_4, mul_12, sum_5, mul_13, sub_2, sub_3, div_2, mul_14, mul_15, sum_6, convert_element_type_13], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.unsqueeze, aten.sum, aten.clamp, aten.div, aten.relu, aten.threshold_backward, aten.expand, aten.permute, aten.mul, aten.native_layer_norm_backward]
            workspace_0 = empty_strided_cuda((294912, ), (1, ), torch.float32)
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_clamp_div_expand_mul_native_layer_norm_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_5.run(buf7, primals_4, primals_1, primals_3, getitem_1, rsqrt, buf13, workspace_0, 589824, 64, stream=stream0)
            buf11 = workspace_0[0 * 4608 * 64 : (0 + 1) * 4608 * 64].view(4608, 64).sum(dim=0)
            del workspace_0
            del getitem_1
            del primals_1
            del primals_3
            del rsqrt
            buf12 = empty_strided_cuda((64, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_5, convert_element_type_12, getitem_1, type_1, den, getitem_2, clamp, avg_template_repr, input_1, le, scalar_tensor, where, div_1, unsqueeze_9, expand, permute_6, mul_8, view_6, sum_7], Original ATen: [aten.view, aten._to_copy, aten.unsqueeze, aten.sum, aten.clamp, aten.div, aten.relu, aten.threshold_backward, aten.expand, aten.permute, aten.mul, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused__to_copy_clamp_div_expand_mul_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_6:253
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_clamp_div_expand_mul_native_layer_norm_backward_permute_relu_sum_threshold_backward_unsqueeze_view_6.run(buf7, primals_4, buf12, 64, 589824, stream=stream0)
            del buf7
            del primals_4
        return (buf11, buf12, buf13, None, buf5, None, reinterpret_tensor(buf1, (128, ), (1, ), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((4, 384, 384, 64), (9437184, 24576, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_4 = rand_strided((1, 4), (4, 1), device='cuda:0', dtype=torch.bool)
    primals_6 = rand_strided((1, ), (1, ), device='cuda:0', dtype=torch.bool)
    primals_7 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    getitem_1 = rand_strided((4, 384, 384, 1), (147456, 384, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt = rand_strided((4, 384, 384, 1), (147456, 384, 1, 1), device='cuda:0', dtype=torch.float32)
    view_1 = rand_strided((147456, 64), (64, 1), device='cuda:0', dtype=torch.bfloat16)
    mm = rand_strided((147456, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_4 = rand_strided((128, 64), (64, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 384, 384, 128), (18874368, 49152, 128, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_6, primals_7, getitem_1, rsqrt, view_1, mm, permute_4, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
