# AOT ID: ['11_backward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/5k/c5kooihik2kbnwfczjbfwkplk5tvn2qu7aighwprtigm2m2jhjdr.py
# Topologically Sorted Source Nodes: [input_5, mul_5, input_6, input_7, mul_6, convert_element_type_24, convert_element_type_25, sub_2, mul_7, mul_8, convert_element_type_26], Original ATen: [aten._unsafe_view, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward]
# Source node to ATen node mapping:
#   convert_element_type_24 => convert_element_type_24
#   convert_element_type_25 => convert_element_type_25
#   convert_element_type_26 => convert_element_type_26
#   input_5 => view_12
#   input_6 => view_14
#   input_7 => sigmoid_1
#   mul_5 => mul_5
#   mul_6 => mul_6
#   mul_7 => mul_7
#   mul_8 => mul_8
#   sub_2 => sub_2
# Graph fragment:
#   %tangents_1 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %mm_2 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %addmm_1 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=addmm_1]
#   %view_12 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3481, 128]), kwargs = {})
#   %mul_5 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %view_12), kwargs = {})
#   %view_14 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_1, [1, 3481, 128]), kwargs = {})
#   %sigmoid_1 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_14,), kwargs = {})
#   %mul_6 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %sigmoid_1), kwargs = {})
#   %convert_element_type_24 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_5, torch.float32), kwargs = {})
#   %convert_element_type_25 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid_1, torch.float32), kwargs = {})
#   %sub_2 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_25), kwargs = {})
#   %mul_7 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_25, %sub_2), kwargs = {})
#   %mul_8 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_24, %mul_7), kwargs = {})
#   %convert_element_type_26 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_8, torch.bfloat16), kwargs = {})
#   return %convert_element_type_26,%mul_6
triton_poi_fused__unsafe_view_mul_sigmoid_sigmoid_backward_view_0 = async_compile.triton('triton_poi_fused__unsafe_view_mul_sigmoid_sigmoid_backward_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*bf16', 'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_mul_sigmoid_sigmoid_backward_view_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6237952}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_mul_sigmoid_sigmoid_backward_view_0(in_out_ptr0, in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 445568
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.float32)
    tmp4 = tl.load(in_ptr1 + (x0), xmask).to(tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp5 = tl.sigmoid(tmp4)
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1.0
    tmp8 = tmp7 - tmp6
    tmp9 = tmp6 * tmp8
    tmp10 = tmp3 * tmp9
    tmp11 = tmp10.to(tl.float32)
    tmp12 = tmp0 * tmp5
    tl.store(in_out_ptr0 + (x0), tmp11, xmask)
    tl.store(out_ptr0 + (x0), tmp12, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/v3/cv3g6ouqyzkv7ej2oqdinsn5mr7akvfyv7y7h5aad7xo4dhzxqks.py
# Topologically Sorted Source Nodes: [input_5, mul_5, input_6, input_7, convert_element_type_24, convert_element_type_25, sub_2, mul_7, mul_8, convert_element_type_26, view_15, sum_1], Original ATen: [aten._unsafe_view, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_24 => convert_element_type_24
#   convert_element_type_25 => convert_element_type_25
#   convert_element_type_26 => convert_element_type_26
#   input_5 => view_12
#   input_6 => view_14
#   input_7 => sigmoid_1
#   mul_5 => mul_5
#   mul_7 => mul_7
#   mul_8 => mul_8
#   sub_2 => sub_2
#   sum_1 => sum_1
#   view_15 => view_15
# Graph fragment:
#   %convert_element_type_26 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0" = PlaceHolder[target=convert_element_type_26]
#   %view_12 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3481, 128]), kwargs = {})
#   %mul_5 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %view_12), kwargs = {})
#   %view_14 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_1, [1, 3481, 128]), kwargs = {})
#   %sigmoid_1 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_14,), kwargs = {})
#   %convert_element_type_24 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_5, torch.float32), kwargs = {})
#   %convert_element_type_25 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid_1, torch.float32), kwargs = {})
#   %sub_2 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_25), kwargs = {})
#   %mul_7 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_25, %sub_2), kwargs = {})
#   %mul_8 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_24, %mul_7), kwargs = {})
#   %convert_element_type_26 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_8, torch.bfloat16), kwargs = {})
#   %view_15 : Tensor "bf16[3481, 128][128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_26, [3481, 128]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_15, [0], True), kwargs = {dtype: torch.float32})
#   return %buf3
triton_red_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_1 = async_compile.triton('triton_red_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_1', '''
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
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 919808, 'r0_': 0}}
)
@triton.jit
def triton_red_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3584
    r0_numel = 125
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 128
    x0 = (xindex % 128)
    _tmp8 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = r0_2 + 125*x1
        tmp1 = tl.full([1, 1], 3481, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 128*r0_2 + 16000*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tl.full(tmp4.shape, 0, tmp4.dtype)
        tmp6 = tl.where(tmp2, tmp4, tmp5)
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp9 = _tmp8 + tmp7
        _tmp8 = tl.where(r0_mask & xmask, tmp9, _tmp8)
    tmp8 = tl.sum(_tmp8, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/3k/c3kqkz4sdwwyyor25qlqydap4x447fmgasrusaiffxy5esqfa75s.py
# Topologically Sorted Source Nodes: [input_5, mul_5, input_6, input_7, convert_element_type_24, convert_element_type_25, sub_2, mul_7, mul_8, convert_element_type_26, view_15, sum_1], Original ATen: [aten._unsafe_view, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_24 => convert_element_type_24
#   convert_element_type_25 => convert_element_type_25
#   convert_element_type_26 => convert_element_type_26
#   input_5 => view_12
#   input_6 => view_14
#   input_7 => sigmoid_1
#   mul_5 => mul_5
#   mul_7 => mul_7
#   mul_8 => mul_8
#   sub_2 => sub_2
#   sum_1 => sum_1
#   view_15 => view_15
# Graph fragment:
#   %buf3 : Tensor "f32[1, 128, 28][3584, 1, 128]cuda:0" = PlaceHolder[target=buf3]
#   %view_12 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3481, 128]), kwargs = {})
#   %mul_5 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %view_12), kwargs = {})
#   %view_14 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_1, [1, 3481, 128]), kwargs = {})
#   %sigmoid_1 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_14,), kwargs = {})
#   %convert_element_type_24 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_5, torch.float32), kwargs = {})
#   %convert_element_type_25 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid_1, torch.float32), kwargs = {})
#   %sub_2 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_25), kwargs = {})
#   %mul_7 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_25, %sub_2), kwargs = {})
#   %mul_8 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_24, %mul_7), kwargs = {})
#   %convert_element_type_26 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_8, torch.bfloat16), kwargs = {})
#   %view_15 : Tensor "bf16[3481, 128][128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_26, [3481, 128]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_15, [0], True), kwargs = {dtype: torch.float32})
#   return %sum_1
triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2 = async_compile.triton('triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 15360, 'r0_': 0}}
)
@triton.jit
def triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 28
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
    tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/6t/c6tgwbucqmc3misjg3gxogpfb4febf5ei7dgr7dxvp2y6gqyoelh.py
# Topologically Sorted Source Nodes: [convert_element_type_33], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_33 => convert_element_type_33
# Graph fragment:
#   %mm_4 : Tensor "bf16[128, 128][128, 1]cuda:0" = PlaceHolder[target=mm_4]
#   %convert_element_type_33 : Tensor "f32[128, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_4, torch.float32), kwargs = {})
#   return %convert_element_type_33
triton_poi_fused__to_copy_3 = async_compile.triton('triton_poi_fused__to_copy_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 163840}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/lm/clm4bc7ki7xba4oikruhclbv46ifzvpau7d4lwanhon3ikscewh5.py
# Topologically Sorted Source Nodes: [convert_element_type_38], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_38 => convert_element_type_38
# Graph fragment:
#   %mm_5 : Tensor "bf16[128, 256][256, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %convert_element_type_38 : Tensor "f32[128, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_5, torch.float32), kwargs = {})
#   return %convert_element_type_38
triton_poi_fused__to_copy_4 = async_compile.triton('triton_poi_fused__to_copy_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 327680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# Original path: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:130
_swiglu_backward_kernel_0 = async_compile.triton('_swiglu_backward_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[{'num_warps': 4, 'num_stages': 3}],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'kernel_name': '_swiglu_backward_kernel_0', 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'dy_ptr': '*bf16', 'x_ptr': '*bf16', 'dx_ptr': '*bf16', 'stride': 'i32', 'D': 'constexpr', 'BLOCK_SIZE': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'D': 256, 'BLOCK_SIZE': 256}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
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


# kernel path: /tmp/mf_prof_inductor_3841183/fp/cfpcvzi2azz57wismd77stldzh35na6y4q5bqd52fonnyuhcqzfn.py
# Topologically Sorted Source Nodes: [permute_14, ], Original ATen: [aten.t, aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default
#   permute_14 => permute_14
# Graph fragment:
#   %buf11 : Tensor  = PlaceHolder[target=buf11]
#   %permute_14 : Tensor "bf16[512, 3481][1, 512]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%empty_1, [1, 0]), kwargs = {})
#   %constant_pad_nd_default : Tensor "bf16[512, 3488][3488, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_14, [0, 7, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default
triton_poi_fused_mm_t_5 = async_compile.triton('triton_poi_fused_mm_t_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_t_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 7143424}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_t_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1785856
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 512
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 3481, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2, other=0.0).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp3, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/3d/c3dxmarzbigygbvg3knrhznlmao5qrsqxbu6rdyay56yfhg4jeqt.py
# Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_1
# Graph fragment:
#   %view_4 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=view_4]
#   %constant_pad_nd_default_1 : Tensor "bf16[3488, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_4, [0, 0, 0, 7]), kwargs = {})
#   return %constant_pad_nd_default_1
triton_poi_fused_mm_6 = async_compile.triton('triton_poi_fused_mm_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2676992}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 446464
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 128
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 3481, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2, other=0.0).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp3, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/4g/c4gok5fcie2qerdcotex7iwphcm3hkwltpo7b4nnr737i7sh2y6a.py
# Topologically Sorted Source Nodes: [convert_element_type_43], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_43 => convert_element_type_43
# Graph fragment:
#   %mm_default : Tensor "bf16[512, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %convert_element_type_43 : Tensor "f32[512, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_default, torch.float32), kwargs = {})
#   return %convert_element_type_43
triton_poi_fused__to_copy_7 = async_compile.triton('triton_poi_fused__to_copy_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 655360}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_7(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/yp/cypyxywc6fwej23hnlztduvz5yeofggvhvxujyyrog2a42kajaiv.py
# Topologically Sorted Source Nodes: [view_28, convert_element_type_44, convert_element_type_45, normed, convert_element_type_default_1, input_1, input_2, mul_10, view_29, convert_element_type_54, sub_3, mul_11, mul_12, convert_element_type_55, mul_21, sum_6, mul_22, sum_7, mul_23, sub_8, sub_9, div_1, mul_24, convert_element_type_65], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   convert_element_type_44 => convert_element_type_44
#   convert_element_type_45 => convert_element_type_45
#   convert_element_type_54 => convert_element_type_54
#   convert_element_type_55 => convert_element_type_55
#   convert_element_type_65 => convert_element_type_65
#   convert_element_type_default_1 => mul_9
#   div_1 => div_1
#   input_1 => view_1
#   input_2 => sigmoid
#   mul_10 => mul_10
#   mul_11 => mul_11
#   mul_12 => mul_12
#   mul_21 => mul_21
#   mul_22 => mul_22
#   mul_23 => mul_23
#   mul_24 => mul_24
#   normed => convert_element_type, mul, sub
#   sub_3 => sub_3
#   sub_8 => sub_8
#   sub_9 => sub_9
#   sum_6 => sum_6
#   sum_7 => sum_7
#   view_28 => view_28
#   view_29 => view_29
# Graph fragment:
#   %mm_8 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_8]
#   %addmm : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=addmm]
#   %primals_1 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %getitem_1 : Tensor "f32[1, 3481, 1][3488, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 3481, 1][3488, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %sum_6 : Tensor "f32[1, 3481, 1][3488, 1, 3488]cuda:0" = PlaceHolder[target=sum_6]
#   %sum_7 : Tensor "f32[1, 3481, 1][3488, 1, 3488]cuda:0" = PlaceHolder[target=sum_7]
#   %view_28 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [1, 3481, 128]), kwargs = {})
#   %convert_element_type_44 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_28, torch.float32), kwargs = {})
#   %convert_element_type_45 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%convert_element_type_44, torch.bfloat16), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_1, torch.float32), kwargs = {})
#   %sub : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_9 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_44, %mul), kwargs = {})
#   %view_1 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3481, 128]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_1,), kwargs = {})
#   %mul_10 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_44, %sigmoid), kwargs = {})
#   %view_29 : Tensor "bf16[3481, 128][128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_45, [3481, 128]), kwargs = {})
#   %convert_element_type_54 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_3 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_54), kwargs = {})
#   %mul_11 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_54, %sub_3), kwargs = {})
#   %mul_12 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %mul_11), kwargs = {})
#   %convert_element_type_55 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_12, torch.bfloat16), kwargs = {})
#   %mul_21 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, 128), kwargs = {})
#   %sum_6 : Tensor "f32[1, 3481, 1][3481, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_10, [2], True), kwargs = {})
#   %mul_22 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %mul), kwargs = {})
#   %sum_7 : Tensor "f32[1, 3481, 1][3481, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_22, [2], True), kwargs = {})
#   %mul_23 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %sum_7), kwargs = {})
#   %sub_8 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_21, %sum_6), kwargs = {})
#   %sub_9 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_8, %mul_23), kwargs = {})
#   %div_1 : Tensor "f32[1, 3481, 1][3481, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt, 128), kwargs = {})
#   %mul_24 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, %sub_9), kwargs = {})
#   %convert_element_type_65 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_24, torch.bfloat16), kwargs = {})
#   return %sum_6,%sum_7,%view_29,%convert_element_type_55,%convert_element_type_65
triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_8 = async_compile.triton('triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*bf16', 'out_ptr3': '*bf16', 'out_ptr4': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 27848, 'r0_': 8020224}}
)
@triton.jit
def triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, out_ptr3, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3481
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp10 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp12 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tl.sigmoid(tmp2)
    tmp4 = tmp3.to(tl.float32)
    tmp5 = tmp1 * tmp4
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp11 = tmp10.to(tl.float32)
    tmp13 = tmp11 - tmp12
    tmp15 = tmp13 * tmp14
    tmp16 = tmp5 * tmp15
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tmp1.to(tl.float32)
    tmp22 = tmp1 * tmp15
    tmp23 = 1.0
    tmp24 = tmp23 - tmp4
    tmp25 = tmp4 * tmp24
    tmp26 = tmp22 * tmp25
    tmp27 = tmp26.to(tl.float32)
    tmp28 = 0.0078125
    tmp29 = tmp14 * tmp28
    tmp30 = 128.0
    tmp31 = tmp5 * tmp30
    tmp32 = tmp31 - tmp9
    tmp33 = tmp15 * tmp20
    tmp34 = tmp32 - tmp33
    tmp35 = tmp29 * tmp34
    tmp36 = tmp35.to(tl.float32)
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp21, xmask)
    tl.store(out_ptr3 + (r0_1 + 128*x0), tmp27, xmask)
    tl.store(out_ptr4 + (r0_1 + 128*x0), tmp36, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/db/cdbeb22pzjg4ohg75pj3z72tgtjcyn43cplezfrcmpw24ua2jw75.py
# Topologically Sorted Source Nodes: [view_17, view_30, convert_element_type_52, view_33, convert_element_type_63, add_3, mul_14, mul_15, sum_3, normed_cond, mul_16, sum_4, mul_17, sub_5, sub_6, div, mul_18, convert_element_type_64, add_4], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm_backward, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_3 => add_3
#   add_4 => add_4
#   convert_element_type_52 => convert_element_type_52
#   convert_element_type_63 => convert_element_type_63
#   convert_element_type_64 => convert_element_type_64
#   div => div
#   mul_14 => mul_14
#   mul_15 => mul_15
#   mul_16 => mul_16
#   mul_17 => mul_17
#   mul_18 => mul_18
#   normed_cond => convert_element_type_1, mul_1, sub_1
#   sub_5 => sub_5
#   sub_6 => sub_6
#   sum_3 => sum_3
#   sum_4 => sum_4
#   view_17 => view_17
#   view_30 => view_30
#   view_33 => view_33
# Graph fragment:
#   %mm_10 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_10]
#   %mm_11 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_11]
#   %primals_2 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %getitem_3 : Tensor "f32[1, 3481, 1][3488, 1, 1]cuda:0" = PlaceHolder[target=getitem_3]
#   %rsqrt_1 : Tensor "f32[1, 3481, 1][3488, 1, 1]cuda:0" = PlaceHolder[target=rsqrt_1]
#   %mm_3 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %sum_3 : Tensor "f32[1, 3481, 1][3488, 1, 3488]cuda:0" = PlaceHolder[target=sum_3]
#   %sum_4 : Tensor "f32[1, 3481, 1][3488, 1, 3488]cuda:0" = PlaceHolder[target=sum_4]
#   %view_17 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1, 3481, 128]), kwargs = {})
#   %view_30 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [1, 3481, 128]), kwargs = {})
#   %convert_element_type_52 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_30, torch.float32), kwargs = {})
#   %view_33 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [1, 3481, 128]), kwargs = {})
#   %convert_element_type_63 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_33, torch.float32), kwargs = {})
#   %add_3 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_52, %convert_element_type_63), kwargs = {})
#   %mul_14 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_3, %primals_2), kwargs = {})
#   %mul_15 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, 128), kwargs = {})
#   %sum_3 : Tensor "f32[1, 3481, 1][3481, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_14, [2], True), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_3, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_1, %getitem_3), kwargs = {})
#   %mul_1 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %mul_1), kwargs = {})
#   %sum_4 : Tensor "f32[1, 3481, 1][3481, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_16, [2], True), kwargs = {})
#   %mul_17 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %sum_4), kwargs = {})
#   %sub_5 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_15, %sum_3), kwargs = {})
#   %sub_6 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_5, %mul_17), kwargs = {})
#   %div : Tensor "f32[1, 3481, 1][3481, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_1, 128), kwargs = {})
#   %mul_18 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div, %sub_6), kwargs = {})
#   %convert_element_type_64 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_18, torch.bfloat16), kwargs = {})
#   %add_4 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_17, %convert_element_type_64), kwargs = {})
#   return %sum_3,%sum_4,%add_4
triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_9 = async_compile.triton('triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*bf16', 'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*fp32', 'in_ptr3': '*bf16', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 27848, 'r0_': 5347328}}
)
@triton.jit
def triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3481
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp5 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr3 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp13 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp22 = tl.load(in_out_ptr0 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 + tmp3
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tmp12 = tmp11.to(tl.float32)
    tmp14 = tmp12 - tmp13
    tmp16 = tmp14 * tmp15
    tmp17 = tmp6 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp23 = 0.0078125
    tmp24 = tmp15 * tmp23
    tmp25 = 128.0
    tmp26 = tmp6 * tmp25
    tmp27 = tmp26 - tmp10
    tmp28 = tmp16 * tmp21
    tmp29 = tmp27 - tmp28
    tmp30 = tmp24 * tmp29
    tmp31 = tmp30.to(tl.float32)
    tmp32 = tmp22 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 128*x0), tmp32, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/rk/crkc5ql7t2i4zzbizuodq23fxkm3i53euvjc5wpmyrfffxgeqm35.py
# Topologically Sorted Source Nodes: [view_30, convert_element_type_52, view_33, convert_element_type_63, add_3, normed_cond, mul_19, sum_5], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   add_3 => add_3
#   convert_element_type_52 => convert_element_type_52
#   convert_element_type_63 => convert_element_type_63
#   mul_19 => mul_19
#   normed_cond => convert_element_type_1, mul_1, sub_1
#   sum_5 => sum_5
#   view_30 => view_30
#   view_33 => view_33
# Graph fragment:
#   %mm_10 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_10]
#   %mm_11 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_11]
#   %primals_3 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %getitem_3 : Tensor "f32[1, 3481, 1][3488, 1, 1]cuda:0" = PlaceHolder[target=getitem_3]
#   %rsqrt_1 : Tensor "f32[1, 3481, 1][3488, 1, 1]cuda:0" = PlaceHolder[target=rsqrt_1]
#   %view_30 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [1, 3481, 128]), kwargs = {})
#   %convert_element_type_52 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_30, torch.float32), kwargs = {})
#   %view_33 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [1, 3481, 128]), kwargs = {})
#   %convert_element_type_63 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_33, torch.float32), kwargs = {})
#   %add_3 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_52, %convert_element_type_63), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_3, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_1, %getitem_3), kwargs = {})
#   %mul_1 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_19 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_3, %mul_1), kwargs = {})
#   %sum_5 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_19, [0, 1]), kwargs = {})
#   return %buf29
triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_10 = async_compile.triton('triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_10', '''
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
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2702080, 'r0_': 27848}}
)
@triton.jit
def triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_10(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3584
    r0_numel = 125
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 128
    x0 = (xindex % 128)
    _tmp18 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = r0_2 + 125*x1
        tmp1 = tl.full([1, 1], 3481, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 128*r0_2 + 16000*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tl.load(in_ptr1 + (x0 + 128*r0_2 + 16000*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp6 = tmp5.to(tl.float32)
        tmp7 = tmp4 + tmp6
        tmp8 = tl.load(in_ptr2 + (x0 + 128*r0_2 + 16000*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tl.load(in_ptr3 + (r0_2 + 125*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
        tmp11 = tmp9 - tmp10
        tmp12 = tl.load(in_ptr4 + (r0_2 + 125*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
        tmp13 = tmp11 * tmp12
        tmp14 = tmp7 * tmp13
        tmp15 = tl.full(tmp14.shape, 0, tmp14.dtype)
        tmp16 = tl.where(tmp2, tmp14, tmp15)
        tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
        tmp19 = _tmp18 + tmp17
        _tmp18 = tl.where(r0_mask & xmask, tmp19, _tmp18)
    tmp18 = tl.sum(_tmp18, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp18, xmask)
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
        primals_1, primals_2, primals_3, getitem_1, rsqrt, getitem_3, rsqrt_1, view, addmm, view_4, mm_1, getitem_4, mm_2, addmm_1, permute_5, permute_11, permute_16, permute_20, permute_22, tangents_1 = args
        args.clear()
        assert_size_stride(primals_1, (1, 3481, 128), (445568, 128, 1))
        assert_size_stride(primals_2, (128, ), (1, ))
        assert_size_stride(primals_3, (1, 3481, 128), (445568, 128, 1))
        assert_size_stride(getitem_1, (1, 3481, 1), (3488, 1, 1))
        assert_size_stride(rsqrt, (1, 3481, 1), (3488, 1, 1))
        assert_size_stride(getitem_3, (1, 3481, 1), (3488, 1, 1))
        assert_size_stride(rsqrt_1, (1, 3481, 1), (3488, 1, 1))
        assert_size_stride(view, (3481, 128), (128, 1))
        assert_size_stride(addmm, (3481, 128), (128, 1))
        assert_size_stride(view_4, (3481, 128), (128, 1))
        assert_size_stride(mm_1, (3481, 512), (512, 1))
        assert_size_stride(getitem_4, (3481, 256), (256, 1))
        assert_size_stride(mm_2, (3481, 128), (128, 1))
        assert_size_stride(addmm_1, (3481, 128), (128, 1))
        assert_size_stride(permute_5, (128, 128), (128, 1))
        assert_size_stride(permute_11, (128, 256), (256, 1))
        assert_size_stride(permute_16, (512, 128), (128, 1))
        assert_size_stride(permute_20, (128, 128), (128, 1))
        assert_size_stride(permute_22, (128, 128), (128, 1))
        assert_size_stride(tangents_1, (1, 3481, 128), (445568, 128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = reinterpret_tensor(mm_2, (1, 3481, 128), (445568, 128, 1), 0); del mm_2  # reuse
            buf6 = empty_strided_cuda((1, 3481, 128), (445568, 128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_5, mul_5, input_6, input_7, mul_6, convert_element_type_24, convert_element_type_25, sub_2, mul_7, mul_8, convert_element_type_26], Original ATen: [aten._unsafe_view, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_mul_sigmoid_sigmoid_backward_view_0:306
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_sigmoid_sigmoid_backward_view_0.run(buf0, tangents_1, addmm_1, buf6, 445568, stream=stream0)
            del addmm_1
            del tangents_1
            buf1 = empty_strided_cuda((3481, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_5, mul_5, input_6, input_7, convert_element_type_24, convert_element_type_25, sub_2, mul_7, mul_8, convert_element_type_26, view_15, mm_3], Original ATen: [aten._unsafe_view, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:307
            extern_kernels.mm(reinterpret_tensor(buf0, (3481, 128), (128, 1), 0), permute_5, out=buf1)
            del permute_5
            buf2 = empty_strided_cuda((128, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_5, mul_5, input_6, input_7, convert_element_type_24, convert_element_type_25, sub_2, mul_7, mul_8, convert_element_type_26, view_15, permute_6, permute_8], Original ATen: [aten._unsafe_view, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:308
            extern_kernels.mm(reinterpret_tensor(buf0, (128, 3481), (1, 128), 0), reinterpret_tensor(primals_3, (3481, 128), (128, 1), 0), out=buf2)
            buf3 = empty_strided_cuda((1, 128, 28), (3584, 1, 128), torch.float32)
            # Topologically Sorted Source Nodes: [input_5, mul_5, input_6, input_7, convert_element_type_24, convert_element_type_25, sub_2, mul_7, mul_8, convert_element_type_26, view_15, sum_1], Original ATen: [aten._unsafe_view, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_red_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_1:309
            stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_1.run(buf0, buf3, 3584, 125, stream=stream0)
            del buf0
            buf4 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_5, mul_5, input_6, input_7, convert_element_type_24, convert_element_type_25, sub_2, mul_7, mul_8, convert_element_type_26, view_15, sum_1], Original ATen: [aten._unsafe_view, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2:310
            stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2.run(buf3, buf4, 128, 28, stream=stream0)
            del buf3
            buf5 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_33], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_3:311
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_3.run(buf2, buf5, 16384, stream=stream0)
            del buf2
            buf7 = empty_strided_cuda((128, 256), (256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_6, input_7, mul_6, view_18, permute_9, permute_12], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:312
            extern_kernels.mm(reinterpret_tensor(buf6, (128, 3481), (1, 128), 0), getitem_4, out=buf7)
            del getitem_4
            buf8 = empty_strided_cuda((3481, 256), (256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_6, input_7, mul_6, view_18, view_20], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:313
            extern_kernels.mm(reinterpret_tensor(buf6, (3481, 128), (128, 1), 0), permute_11, out=buf8)
            del buf6
            del permute_11
            buf9 = empty_strided_cuda((128, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_38], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_4:314
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_4.run(buf7, buf9, 32768, stream=stream0)
            del buf7
            buf10 = empty_strided_cuda((3481, 512), (512, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] _swiglu_backward_kernel_0:315
            stream0 = get_raw_stream(0)
            _swiglu_backward_kernel_0.run(buf8, mm_1, buf10, 256, 3481, 1, 1, stream=stream0)
            del buf8
            del mm_1
            buf12 = empty_strided_cuda((512, 3488), (1, 512), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_14, ], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_t_5:316
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_t_5.run(buf10, buf12, 1785856, stream=stream0)
            buf13 = empty_strided_cuda((3488, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_6:317
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_6.run(view_4, buf13, 446464, stream=stream0)
            del view_4
            buf14 = empty_strided_cuda((512, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_14, ], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:318
            extern_kernels.mm(buf12, buf13, out=buf14)
            del buf12
            del buf13
            buf15 = empty_strided_cuda((3481, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mm_8], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:319
            extern_kernels.mm(buf10, permute_16, out=buf15)
            del buf10
            del permute_16
            buf16 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_43], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_7:320
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_7.run(buf14, buf16, 65536, stream=stream0)
            del buf14
            buf17 = empty_strided_cuda((3481, 128), (128, 1), torch.bfloat16)
            buf21 = empty_strided_cuda((1, 3481, 128), (445568, 128, 1), torch.bfloat16)
            buf34 = empty_strided_cuda((1, 3481, 128), (445568, 128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_28, convert_element_type_44, convert_element_type_45, normed, convert_element_type_default_1, input_1, input_2, mul_10, view_29, convert_element_type_54, sub_3, mul_11, mul_12, convert_element_type_55, mul_21, sum_6, mul_22, sum_7, mul_23, sub_8, sub_9, div_1, mul_24, convert_element_type_65], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_8:321
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_8.run(buf15, addmm, primals_1, getitem_1, rsqrt, buf17, buf21, buf34, 3481, 128, stream=stream0)
            del addmm
            del getitem_1
            del primals_1
            del rsqrt
            buf18 = empty_strided_cuda((128, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_18, permute_21], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:322
            extern_kernels.mm(reinterpret_tensor(buf17, (128, 3481), (1, 128), 0), view, out=buf18)
            buf19 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [mm_10], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:323
            extern_kernels.mm(buf17, permute_20, out=buf19)
            del permute_20
            buf20 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_51], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_3:324
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_3.run(buf18, buf20, 16384, stream=stream0)
            buf22 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [view_28, convert_element_type_44, normed, convert_element_type_default_1, input_1, input_2, convert_element_type_54, sub_3, mul_11, mul_12, convert_element_type_55, view_31, mm_11], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:325
            extern_kernels.mm(reinterpret_tensor(buf21, (3481, 128), (128, 1), 0), permute_22, out=buf22)
            del permute_22
            buf23 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [view_28, convert_element_type_44, normed, convert_element_type_default_1, input_1, input_2, convert_element_type_54, sub_3, mul_11, mul_12, convert_element_type_55, view_31, permute_23, permute_25], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:326
            extern_kernels.mm(reinterpret_tensor(buf21, (128, 3481), (1, 128), 0), view, out=buf23)
            del view
            buf24 = empty_strided_cuda((1, 128, 28), (3584, 1, 128), torch.float32)
            # Topologically Sorted Source Nodes: [view_28, convert_element_type_44, normed, convert_element_type_default_1, input_1, input_2, convert_element_type_54, sub_3, mul_11, mul_12, convert_element_type_55, view_31, sum_2], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_red_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_1:327
            stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_1.run(buf21, buf24, 3584, 125, stream=stream0)
            del buf21
            buf25 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_28, convert_element_type_44, normed, convert_element_type_default_1, input_1, input_2, convert_element_type_54, sub_3, mul_11, mul_12, convert_element_type_55, view_31, sum_2], Original ATen: [aten.view, aten._to_copy, aten.native_layer_norm, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2:328
            stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2.run(buf24, buf25, 128, 28, stream=stream0)
            buf26 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_62], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_3:329
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_3.run(buf23, buf26, 16384, stream=stream0)
            del buf23
            buf31 = reinterpret_tensor(buf1, (1, 3481, 128), (445568, 128, 1), 0); del buf1  # reuse
            # Topologically Sorted Source Nodes: [view_17, view_30, convert_element_type_52, view_33, convert_element_type_63, add_3, mul_14, mul_15, sum_3, normed_cond, mul_16, sum_4, mul_17, sub_5, sub_6, div, mul_18, convert_element_type_64, add_4], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm_backward, aten.native_layer_norm]
            # [Provenance debug handles] triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_9:330
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_9.run(buf31, buf19, buf22, primals_2, primals_3, getitem_3, rsqrt_1, 3481, 128, stream=stream0)
            del primals_2
            buf29 = reinterpret_tensor(buf24, (128, 28), (1, 128), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [view_30, convert_element_type_52, view_33, convert_element_type_63, add_3, normed_cond, mul_19, sum_5], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_10:331
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_10.run(buf19, buf22, primals_3, getitem_3, rsqrt_1, buf29, 3584, 125, stream=stream0)
            del buf19
            del buf22
            del getitem_3
            del primals_3
            del rsqrt_1
            buf30 = empty_strided_cuda((128, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_30, convert_element_type_52, view_33, convert_element_type_63, add_3, normed_cond, mul_19, sum_5], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2:332
            stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_mul_sigmoid_sigmoid_backward_sum_view_2.run(buf29, buf30, 128, 28, stream=stream0)
            del buf29
        return (buf34, buf30, buf31, buf26, reinterpret_tensor(buf25, (128, ), (1, ), 0), buf20, buf16, buf9, buf5, reinterpret_tensor(buf4, (128, ), (1, ), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 3481, 128), (445568, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_2 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 3481, 128), (445568, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    getitem_1 = rand_strided((1, 3481, 1), (3488, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt = rand_strided((1, 3481, 1), (3488, 1, 1), device='cuda:0', dtype=torch.float32)
    getitem_3 = rand_strided((1, 3481, 1), (3488, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt_1 = rand_strided((1, 3481, 1), (3488, 1, 1), device='cuda:0', dtype=torch.float32)
    view = rand_strided((3481, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    addmm = rand_strided((3481, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    view_4 = rand_strided((3481, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    mm_1 = rand_strided((3481, 512), (512, 1), device='cuda:0', dtype=torch.bfloat16)
    getitem_4 = rand_strided((3481, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    mm_2 = rand_strided((3481, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    addmm_1 = rand_strided((3481, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_5 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_11 = rand_strided((128, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_16 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_20 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_22 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 3481, 128), (445568, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([primals_1, primals_2, primals_3, getitem_1, rsqrt, getitem_3, rsqrt_1, view, addmm, view_4, mm_1, getitem_4, mm_2, addmm_1, permute_5, permute_11, permute_16, permute_20, permute_22, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
