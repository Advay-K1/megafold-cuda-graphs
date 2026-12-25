# AOT ID: ['10_backward']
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


# kernel path: /tmp/mf_real_inductor_3855572/q6/cq6lgrrnywrb6jzf5t3b2ut77jsgtrjjpqvzu42zhq7knstu66rx.py
# Topologically Sorted Source Nodes: [mul_1, input_1, input_2, mul_2, convert_element_type_5, convert_element_type_6, sub, mul_3, mul_4, convert_element_type_7], Original ATen: [aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward]
# Source node to ATen node mapping:
#   convert_element_type_5 => convert_element_type_5
#   convert_element_type_6 => convert_element_type_6
#   convert_element_type_7 => convert_element_type_7
#   input_1 => view_1
#   input_2 => sigmoid
#   mul_1 => mul_1
#   mul_2 => mul_2
#   mul_3 => mul_3
#   mul_4 => mul_4
#   sub => sub
# Graph fragment:
#   %tangents_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %addmm : Tensor "bf16[3136, 128][128, 1]cuda:0" = PlaceHolder[target=addmm]
#   %primals_4 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %mul_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %primals_4), kwargs = {})
#   %view_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3136, 128]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_1,), kwargs = {})
#   %mul_2 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %sigmoid), kwargs = {})
#   %convert_element_type_5 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_1, torch.float32), kwargs = {})
#   %convert_element_type_6 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_6), kwargs = {})
#   %mul_3 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_6, %sub), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_5, %mul_3), kwargs = {})
#   %convert_element_type_7 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_4, torch.bfloat16), kwargs = {})
#   return %mul_2,%convert_element_type_7
triton_poi_fused_mul_sigmoid_sigmoid_backward_view_0 = async_compile.triton('triton_poi_fused_mul_sigmoid_sigmoid_backward_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr0': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_sigmoid_sigmoid_backward_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5619712}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_sigmoid_sigmoid_backward_view_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x0), None).to(tl.float32)
    tmp4 = tl.load(in_ptr2 + (x0), None).to(tl.float32)
    tmp2 = tl.sigmoid(tmp1)
    tmp3 = tmp0 * tmp2
    tmp5 = tmp0 * tmp4
    tmp6 = tmp5.to(tl.float32)
    tmp7 = tmp2.to(tl.float32)
    tmp8 = 1.0
    tmp9 = tmp8 - tmp7
    tmp10 = tmp7 * tmp9
    tmp11 = tmp6 * tmp10
    tmp12 = tmp11.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp3, None)
    tl.store(out_ptr1 + (x0), tmp12, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/sb/csbdqlh72pnbpppzlzof3sixgz6vanbke4apfid3bdkwrosz4wdl.py
# Topologically Sorted Source Nodes: [mul_1, input_1, input_2, convert_element_type_5, convert_element_type_6, sub, mul_3, mul_4, convert_element_type_7, view_2, sum_1], Original ATen: [aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_5 => convert_element_type_5
#   convert_element_type_6 => convert_element_type_6
#   convert_element_type_7 => convert_element_type_7
#   input_1 => view_1
#   input_2 => sigmoid
#   mul_1 => mul_1
#   mul_3 => mul_3
#   mul_4 => mul_4
#   sub => sub
#   sum_1 => sum_1
#   view_2 => view_2
# Graph fragment:
#   %convert_element_type_7 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0" = PlaceHolder[target=convert_element_type_7]
#   %mul_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %primals_4), kwargs = {})
#   %view_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3136, 128]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_1,), kwargs = {})
#   %convert_element_type_5 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_1, torch.float32), kwargs = {})
#   %convert_element_type_6 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_6), kwargs = {})
#   %mul_3 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_6, %sub), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_5, %mul_3), kwargs = {})
#   %convert_element_type_7 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_4, torch.bfloat16), kwargs = {})
#   %view_2 : Tensor "bf16[3136, 128][128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_7, [3136, 128]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_2, [0], True), kwargs = {dtype: torch.float32})
#   return %buf4
triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_1 = async_compile.triton('triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 828416, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3200
    r0_numel = 126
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
        tmp0 = r0_2 + 126*x1
        tmp1 = tl.full([1, 1], 3136, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 128*r0_2 + 16128*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tl.full(tmp4.shape, 0, tmp4.dtype)
        tmp6 = tl.where(tmp2, tmp4, tmp5)
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp9 = _tmp8 + tmp7
        _tmp8 = tl.where(r0_mask & xmask, tmp9, _tmp8)
    tmp8 = tl.sum(_tmp8, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/ee/ceeo7v5e3ivjvuenzqcpvvvnr6f7qvxuppbvrbpygqujrydyykhl.py
# Topologically Sorted Source Nodes: [mul_1, input_1, input_2, convert_element_type_5, convert_element_type_6, sub, mul_3, mul_4, convert_element_type_7, view_2, sum_1], Original ATen: [aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_5 => convert_element_type_5
#   convert_element_type_6 => convert_element_type_6
#   convert_element_type_7 => convert_element_type_7
#   input_1 => view_1
#   input_2 => sigmoid
#   mul_1 => mul_1
#   mul_3 => mul_3
#   mul_4 => mul_4
#   sub => sub
#   sum_1 => sum_1
#   view_2 => view_2
# Graph fragment:
#   %buf4 : Tensor "f32[1, 128, 25][3200, 1, 128]cuda:0" = PlaceHolder[target=buf4]
#   %mul_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %primals_4), kwargs = {})
#   %view_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3136, 128]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_1,), kwargs = {})
#   %convert_element_type_5 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_1, torch.float32), kwargs = {})
#   %convert_element_type_6 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_6), kwargs = {})
#   %mul_3 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_6, %sub), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_5, %mul_3), kwargs = {})
#   %convert_element_type_7 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_4, torch.bfloat16), kwargs = {})
#   %view_2 : Tensor "bf16[3136, 128][128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_7, [3136, 128]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_2, [0], True), kwargs = {dtype: torch.float32})
#   return %sum_1
triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_2 = async_compile.triton('triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 13824, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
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
    tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/6t/c6tgwbucqmc3misjg3gxogpfb4febf5ei7dgr7dxvp2y6gqyoelh.py
# Topologically Sorted Source Nodes: [convert_element_type_14], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_14 => convert_element_type_14
# Graph fragment:
#   %mm_1 : Tensor "bf16[128, 128][128, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %convert_element_type_14 : Tensor "f32[128, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_1, torch.float32), kwargs = {})
#   return %convert_element_type_14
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
        primals_4, view, addmm, permute_1, tangents_1 = args
        args.clear()
        assert_size_stride(primals_4, (1, 3136, 128), (401408, 128, 1))
        assert_size_stride(view, (3136, 128), (128, 1))
        assert_size_stride(addmm, (3136, 128), (128, 1))
        assert_size_stride(permute_1, (128, 128), (128, 1))
        assert_size_stride(tangents_1, (1, 3136, 128), (401408, 128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 3136, 128), (401408, 128, 1), torch.bfloat16)
            buf1 = empty_strided_cuda((1, 3136, 128), (401408, 128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mul_1, input_1, input_2, mul_2, convert_element_type_5, convert_element_type_6, sub, mul_3, mul_4, convert_element_type_7], Original ATen: [aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward]
            # [Provenance debug handles] triton_poi_fused_mul_sigmoid_sigmoid_backward_view_0:202
            stream0 = get_raw_stream(0)
            triton_poi_fused_mul_sigmoid_sigmoid_backward_view_0.run(tangents_1, addmm, primals_4, buf0, buf1, 401408, stream=stream0)
            del addmm
            del primals_4
            del tangents_1
            buf2 = empty_strided_cuda((3136, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mul_1, input_1, input_2, convert_element_type_5, convert_element_type_6, sub, mul_3, mul_4, convert_element_type_7, view_2, mm], Original ATen: [aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:203
            extern_kernels.mm(reinterpret_tensor(buf1, (3136, 128), (128, 1), 0), permute_1, out=buf2)
            del permute_1
            buf3 = empty_strided_cuda((128, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mul_1, input_1, input_2, convert_element_type_5, convert_element_type_6, sub, mul_3, mul_4, convert_element_type_7, view_2, permute_2, permute_4], Original ATen: [aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:204
            extern_kernels.mm(reinterpret_tensor(buf1, (128, 3136), (1, 128), 0), view, out=buf3)
            del view
            buf4 = empty_strided_cuda((1, 128, 25), (3200, 1, 128), torch.float32)
            # Topologically Sorted Source Nodes: [mul_1, input_1, input_2, convert_element_type_5, convert_element_type_6, sub, mul_3, mul_4, convert_element_type_7, view_2, sum_1], Original ATen: [aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_1:205
            stream0 = get_raw_stream(0)
            triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_1.run(buf1, buf4, 3200, 126, stream=stream0)
            del buf1
            buf5 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_1, input_1, input_2, convert_element_type_5, convert_element_type_6, sub, mul_3, mul_4, convert_element_type_7, view_2, sum_1], Original ATen: [aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_2:206
            stream0 = get_raw_stream(0)
            triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_2.run(buf4, buf5, 128, 25, stream=stream0)
            del buf4
            buf6 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_14], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_3:207
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_3.run(buf3, buf6, 16384, stream=stream0)
            del buf3
        return (buf6, reinterpret_tensor(buf5, (128, ), (1, ), 0), reinterpret_tensor(buf2, (1, 3136, 128), (401408, 128, 1), 0), buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_4 = rand_strided((1, 3136, 128), (401408, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    view = rand_strided((3136, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    addmm = rand_strided((3136, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 3136, 128), (401408, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([primals_4, view, addmm, permute_1, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
