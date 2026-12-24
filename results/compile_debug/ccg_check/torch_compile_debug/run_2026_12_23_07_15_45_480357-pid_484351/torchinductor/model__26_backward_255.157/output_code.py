# AOT ID: ['26_backward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/wn/cwnzjdqkbyeasoli3fqz3i5tl624hqzda47vci24wnm2ccalyc3w.py
# Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default
# Graph fragment:
#   %view_2 : Tensor "bf16[384, 417][417, 1]cuda:0" = PlaceHolder[target=view_2]
#   %constant_pad_nd_default : Tensor "bf16[384, 424][424, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_2, [0, 7, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default
triton_poi_fused_mm_0 = async_compile.triton('triton_poi_fused_mm_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 971520}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 162816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 424)
    x1 = xindex // 424
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 417, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x0 + 417*x1), tmp2 & xmask, other=0.0).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/dg/cdgstinczmtapi6atlofdlxdzspcdlqf26lhclffa5y6ehaupxxg.py
# Topologically Sorted Source Nodes: [convert_element_type_18], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_18 => convert_element_type_18
# Graph fragment:
#   %mm_4 : Tensor "bf16[64, 34][34, 1]cuda:0" = PlaceHolder[target=mm_4]
#   %convert_element_type_18 : Tensor "f32[64, 34][34, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_4, torch.float32), kwargs = {})
#   return %convert_element_type_18
triton_poi_fused__to_copy_1 = async_compile.triton('triton_poi_fused__to_copy_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 21760}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/z6/cz6fkl2qrmxryc5xdmo3q2vzyrn4ijj4gayfpyaxcofsxpmtoppm.py
# Topologically Sorted Source Nodes: [sum_2, convert_element_type_9, view_5, view_6], Original ATen: [aten.sum, aten._to_copy, aten.view]
# Source node to ATen node mapping:
#   convert_element_type_9 => convert_element_type_9
#   sum_2 => sum_2
#   view_5 => view_5
#   view_6 => view_6
# Graph fragment:
#   %tangents_1 : Tensor "bf16[1, 512, 384, 64][12582912, 24576, 64, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %sum_2 : Tensor "f32[1, 1, 384, 64][24576, 24576, 64, 1]cuda:0" = PlaceHolder[target=sum_2]
#   %sum_2 : Tensor "f32[1, 1, 384, 64][24576, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [1], True), kwargs = {dtype: torch.float32})
#   %convert_element_type_9 : Tensor "bf16[1, 1, 384, 64][24576, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sum_2, torch.bfloat16), kwargs = {})
#   %view_5 : Tensor "bf16[1, 384, 64][24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_9, [1, 384, 64]), kwargs = {})
#   %view_6 : Tensor "bf16[384, 64][64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [384, 64]), kwargs = {})
#   return %sum_2,%view_6
triton_red_fused__to_copy_sum_view_2 = async_compile.triton('triton_red_fused__to_copy_sum_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 32768, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 25264128, 'r0_': 0}}
)
@triton.jit
def triton_red_fused__to_copy_sum_view_2(in_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 24576
    r0_numel = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 24576*r0_1), r0_mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tmp5 = tmp3.to(tl.float32)
    tl.store(out_ptr1 + (x0), tmp5, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/lc/clc3geafmh4663xm6edt3lra54gakolmvnppsgjmurgltosencq6.py
# Topologically Sorted Source Nodes: [, convert_element_type_14], Original ATen: [aten.mm, aten._to_copy]
# Source node to ATen node mapping:
#    => slice_tensor
#   convert_element_type_14 => convert_element_type_14
# Graph fragment:
#   %mm_default : Tensor "bf16[64, 424][424, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %slice_tensor : Tensor "bf16[64, 417][424, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default, 1, 0, -7), kwargs = {})
#   %convert_element_type_14 : Tensor "f32[64, 417][417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%slice_tensor, torch.float32), kwargs = {})
#   return %convert_element_type_14
triton_poi_fused__to_copy_mm_3 = async_compile.triton('triton_poi_fused__to_copy_mm_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_mm_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 266880}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_mm_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 26688
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 417)
    x1 = xindex // 417
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 424*x1), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/lw/clwfr2lhkghct5foknbkcbdwrkgyus5plk3jjxuddku6ypog6h7i.py
# Topologically Sorted Source Nodes: [view_7, convert_element_type_15], Original ATen: [aten.view, aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_15 => convert_element_type_15
#   view_7 => view_7
# Graph fragment:
#   %mm_3 : Tensor "bf16[384, 417][417, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %view_7 : Tensor "bf16[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1, 384, 417]), kwargs = {})
#   %convert_element_type_15 : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_7, torch.float32), kwargs = {})
#   return %convert_element_type_15
triton_poi_fused__to_copy_view_4 = async_compile.triton('triton_poi_fused__to_copy_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1601280}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 160128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/2y/c2yfcf354tmcwnz4iakgzicdhpfi6gthxgzqkwn2exrfnbig6ma6.py
# Topologically Sorted Source Nodes: [constant_pad_nd_5], Original ATen: [aten.constant_pad_nd]
# Source node to ATen node mapping:
#   constant_pad_nd_5 => constant_pad_nd_5
# Graph fragment:
#   %tangents_2 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0" = PlaceHolder[target=tangents_2]
#   %constant_pad_nd_5 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%tangents_2, [0, 0, 0, 0, 0, 0]), kwargs = {})
#   return %constant_pad_nd_5
triton_poi_fused_constant_pad_nd_5 = async_compile.triton('triton_poi_fused_constant_pad_nd_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 226492416}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18874368
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tl.store(out_ptr0 + (x0), tmp0, None)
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
        view, view_2, permute_4, tangents_1, tangents_2 = args
        args.clear()
        assert_size_stride(view, (196608, 34), (34, 1))
        assert_size_stride(view_2, (384, 417), (417, 1))
        assert_size_stride(permute_4, (64, 417), (417, 1))
        assert_size_stride(tangents_1, (1, 512, 384, 64), (12582912, 24576, 64, 1))
        assert_size_stride(tangents_2, (1, 384, 384, 128), (18874368, 49152, 128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf8 = empty_strided_cuda((64, 34), (34, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_8, permute_6, permute_8], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:237
            extern_kernels.mm(reinterpret_tensor(tangents_1, (64, 196608), (1, 64), 0), view, out=buf8)
            del view
            buf3 = empty_strided_cuda((384, 424), (424, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_0:238
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_0.run(view_2, buf3, 162816, stream=stream0)
            del view_2
            buf9 = empty_strided_cuda((64, 34), (34, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_18], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_1:239
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_1.run(buf8, buf9, 2176, stream=stream0)
            del buf8
            buf2 = empty_strided_cuda((384, 64), (64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [sum_2, convert_element_type_9, view_5, view_6], Original ATen: [aten.sum, aten._to_copy, aten.view]
            # [Provenance debug handles] triton_red_fused__to_copy_sum_view_2:240
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_sum_view_2.run(tangents_1, buf2, 24576, 512, stream=stream0)
            del tangents_1
            buf4 = empty_strided_cuda((64, 424), (424, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_2, ], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:241
            extern_kernels.mm(reinterpret_tensor(buf2, (64, 384), (1, 64), 0), buf3, out=buf4)
            del buf3
            buf6 = empty_strided_cuda((64, 417), (417, 1), torch.float32)
            # Topologically Sorted Source Nodes: [, convert_element_type_14], Original ATen: [aten.mm, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_mm_3:242
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_mm_3.run(buf4, buf6, 26688, stream=stream0)
            del buf4
            buf5 = empty_strided_cuda((384, 417), (417, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mm_3], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:243
            extern_kernels.mm(buf2, permute_4, out=buf5)
            del buf2
            del permute_4
            buf7 = empty_strided_cuda((1, 384, 417), (160128, 417, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_7, convert_element_type_15], Original ATen: [aten.view, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_view_4:244
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_view_4.run(buf5, buf7, 160128, stream=stream0)
            del buf5
            buf0 = empty_strided_cuda((1, 384, 384, 128), (18874368, 49152, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [constant_pad_nd_5], Original ATen: [aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_constant_pad_nd_5:245
            stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_5.run(tangents_2, buf0, 18874368, stream=stream0)
            del tangents_2
        return (None, None, None, buf9, buf6, buf7, buf0, None, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    view = rand_strided((196608, 34), (34, 1), device='cuda:0', dtype=torch.bfloat16)
    view_2 = rand_strided((384, 417), (417, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_4 = rand_strided((64, 417), (417, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 512, 384, 64), (12582912, 24576, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_2 = rand_strided((1, 384, 384, 128), (18874368, 49152, 128, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([view, view_2, permute_4, tangents_1, tangents_2])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
