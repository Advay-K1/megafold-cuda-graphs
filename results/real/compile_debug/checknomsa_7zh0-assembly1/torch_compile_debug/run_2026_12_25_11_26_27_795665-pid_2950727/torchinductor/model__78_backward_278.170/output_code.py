# AOT ID: ['78_backward']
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


# kernel path: /tmp/mf_real_inductor_3857048/og/cogie2a34dyruutwbbat3w3twabfq47tavbwci7pvsmo7drdy64p.py
# Topologically Sorted Source Nodes: [view_18, scalar_tensor, where], Original ATen: [aten.view, aten.threshold_backward]
# Source node to ATen node mapping:
#   scalar_tensor => full_default
#   view_18 => view_18
#   where => where
# Graph fragment:
#   %le : Tensor "b8[4, 112, 27, 54, 16][2623488, 23424, 864, 16, 1]cuda:0" = PlaceHolder[target=le]
#   %mm_5 : Tensor "f32[653184, 16][16, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %view_18 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [4, 112, 27, 54, 16]), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le, %full_default, %view_18), kwargs = {})
#   return %where
triton_poi_fused_threshold_backward_view_0 = async_compile.triton('triton_poi_fused_threshold_backward_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_threshold_backward_view_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 135862272}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_threshold_backward_view_0(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10450944
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 23328)
    x1 = xindex // 23328
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 23424*x1), xmask).to(tl.int1)
    tmp1 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = 0.0
    tmp3 = tl.where(tmp0, tmp2, tmp1)
    tl.store(in_out_ptr0 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/6f/c6fvn235fco37ptzrafbntqusqtujf6ncgp2pv346gtikdorqx2s.py
# Topologically Sorted Source Nodes: [view_22, add_7, sum_1], Original ATen: [aten.view, aten.add, aten.sum]
# Source node to ATen node mapping:
#   add_7 => add_7
#   sum_1 => sum_1
#   view_22 => view_22
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %mm_9 : Tensor "f32[653184, 16][16, 1]cuda:0" = PlaceHolder[target=mm_9]
#   %view_22 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [4, 112, 27, 54, 16]), kwargs = {})
#   %add_7 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_1, %view_22), kwargs = {})
#   %sum_1 : Tensor "f32[4, 112, 1, 54, 16][96768, 864, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_7, [2], True), kwargs = {})
#   return %sum_1
triton_per_fused_add_sum_view_1 = async_compile.triton('triton_per_fused_add_sum_view_1', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_sum_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 86704128, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_add_sum_view_1(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 387072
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
    tmp1 = tl.load(in_ptr1 + (x0 + 864*r0_2 + 23328*x1), r0_mask & xmask, other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ci/ccisdmok2pkqcipvrbhwkqyxt4aoc6cs2ocxmigw6ckmqyuxzyba.py
# Topologically Sorted Source Nodes: [view_26, full_2, rowcol_indices_1, slice_9], Original ATen: [aten.view, aten.new_zeros, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   full_2 => full_default_5
#   rowcol_indices_1 => expand_2
#   slice_9 => scatter_add
#   view_26 => view_26
# Graph fragment:
#   %view_26 : Tensor "f32[1, 163296, 16][2612736, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_2, [1, 163296, 16]), kwargs = {})
#   %full_default_5 : Tensor "f32[1, 147456, 16][2359296, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 147456, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %expand_2 : Tensor "i64[1, 163296, 16][163296, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 16]), kwargs = {})
#   %scatter_add : Tensor "f32[1, 147456, 16][2359296, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_5, 1, %expand_2, %view_26), kwargs = {})
#   return %scatter_add
triton_poi_fused_expand_new_zeros_scatter_add_view_2 = async_compile.triton('triton_poi_fused_expand_new_zeros_scatter_add_view_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_expand_new_zeros_scatter_add_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 18874368}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_expand_new_zeros_scatter_add_view_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2359296
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ww/cwwrvzd5cnj2sukbrqxnegiaddmqfjrdqorg5voqopxncbam3pef.py
# Topologically Sorted Source Nodes: [view_22, add_7, sum_2, view_26, full_2, rowcol_indices_1, slice_9], Original ATen: [aten.view, aten.add, aten.sum, aten.new_zeros, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   add_7 => add_7
#   full_2 => full_default_5
#   rowcol_indices_1 => expand_2
#   slice_9 => scatter_add
#   sum_2 => sum_2
#   view_22 => view_22
#   view_26 => view_26
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %mm_9 : Tensor "f32[653184, 16][16, 1]cuda:0" = PlaceHolder[target=mm_9]
#   %unsqueeze : Tensor "i64[1, 163296, 1][163296, 1, 1]cuda:0" = PlaceHolder[target=unsqueeze]
#   %sum_2 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=sum_2]
#   %scatter_add : Tensor "f32[1, 147456, 16][2359296, 16, 1]cuda:0" = PlaceHolder[target=scatter_add]
#   %view_22 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [4, 112, 27, 54, 16]), kwargs = {})
#   %add_7 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_1, %view_22), kwargs = {})
#   %sum_2 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_7, [0], True), kwargs = {})
#   %view_26 : Tensor "f32[1, 163296, 16][2612736, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%sum_2, [1, 163296, 16]), kwargs = {})
#   %full_default_5 : Tensor "f32[1, 147456, 16][2359296, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 147456, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %expand_2 : Tensor "i64[1, 163296, 16][163296, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 16]), kwargs = {})
#   %scatter_add : Tensor "f32[1, 147456, 16][2359296, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_5, 1, %expand_2, %view_26), kwargs = {})
#   return %sum_2,%buf22
triton_poi_fused_add_expand_new_zeros_scatter_add_sum_view_3 = async_compile.triton('triton_poi_fused_add_expand_new_zeros_scatter_add_sum_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*i64', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_expand_new_zeros_scatter_add_sum_view_3', 'mutated_arg_names': ['out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 9, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_expand_new_zeros_scatter_add_sum_view_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2612736
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    x2 = xindex // 16
    x1 = (xindex % 16)
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp3 = tl.load(in_ptr0 + (2612736 + x0), xmask)
    tmp4 = tl.load(in_ptr1 + (2612736 + x0), xmask)
    tmp7 = tl.load(in_ptr0 + (5225472 + x0), xmask)
    tmp8 = tl.load(in_ptr1 + (5225472 + x0), xmask)
    tmp11 = tl.load(in_ptr0 + (7838208 + x0), xmask)
    tmp12 = tl.load(in_ptr1 + (7838208 + x0), xmask)
    tmp15 = tl.load(in_ptr2 + (x2), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 + tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 + tmp12
    tmp14 = tmp10 + tmp13
    tl.device_assert(((0 <= tmp15) & (tmp15 < 147456)) | ~(xmask), "index out of bounds: 0 <= tmp15 < 147456")
    tl.store(out_ptr0 + (x0), tmp14, xmask)
    tl.atomic_add(out_ptr1 + (x1 + 16*tmp15), tmp14, xmask, sem='relaxed')
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/lk/clk6kc7jez4gc5c2yjumlzjywzlfrp5o5svx7m6r574zjpxwgr2b.py
# Topologically Sorted Source Nodes: [view_22, add_7, sum_3], Original ATen: [aten.view, aten.add, aten.sum]
# Source node to ATen node mapping:
#   add_7 => add_7
#   sum_3 => sum_3
#   view_22 => view_22
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %mm_9 : Tensor "f32[653184, 16][16, 1]cuda:0" = PlaceHolder[target=mm_9]
#   %view_22 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [4, 112, 27, 54, 16]), kwargs = {})
#   %add_7 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_1, %view_22), kwargs = {})
#   %sum_3 : Tensor "f32[4, 112, 27, 1, 16][48384, 432, 16, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%add_7, [3], True), kwargs = {})
#   return %sum_3
triton_per_fused_add_sum_view_4 = async_compile.triton('triton_per_fused_add_sum_view_4', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_sum_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 85155840, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_add_sum_view_4(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 193536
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
    r0_2 = r0_index
    x0 = (xindex % 16)
    x1 = xindex // 16
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 16*r0_2 + 864*x1), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 16*r0_2 + 864*x1), r0_mask & xmask, other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/7k/c7ku2ezwiahqhjlcck4655vkhtuavz3n6o35rcqgqmr5zb2lovf3.py
# Topologically Sorted Source Nodes: [scalar_tensor, squeeze, squeeze_1, slice_7, slice_8, full, _generalized_scatter, _generalized_scatter_1, add_8, constant_pad_nd_3, cat_3, view_23, where_2], Original ATen: [aten.threshold_backward, aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.cat, aten.view]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_8 => add_8
#   cat_3 => cat_3
#   constant_pad_nd_3 => constant_pad_nd_3
#   full => full_default_2
#   scalar_tensor => full_default
#   slice_7 => slice_7
#   slice_8 => slice_8
#   squeeze => squeeze
#   squeeze_1 => squeeze_1
#   view_23 => view_23
#   where_2 => where_2
# Graph fragment:
#   %le_2 : Tensor "b8[4, 3024, 32][96768, 32, 1]cuda:0" = PlaceHolder[target=le_2]
#   %sum_3 : Tensor "f32[4, 112, 27, 1, 16][48384, 432, 16, 16, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %sum_1 : Tensor "f32[4, 112, 1, 54, 16][96768, 864, 864, 16, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %full_default : Tensor "f32[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %squeeze : Tensor "f32[4, 112, 54, 16][96768, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_1, 2), kwargs = {})
#   %squeeze_1 : Tensor "f32[4, 112, 27, 16][48384, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_3, 3), kwargs = {})
#   %slice_7 : Tensor "f32[4, 112, 27, 16][96768, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 2, 0, 27), kwargs = {})
#   %slice_8 : Tensor "f32[4, 112, 27, 16][96768, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 2, 27, 54), kwargs = {})
#   %full_default_2 : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([4, 113, 27, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %slice_8, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %slice_7, 1, 0, -1), kwargs = {})
#   %add_8 : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %constant_pad_nd_3 : Tensor "f32[4, 112, 27, 16][48384, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_8, [0, 0, 0, 0, -1, 0]), kwargs = {})
#   %cat_3 : Tensor "f32[4, 112, 27, 32][96768, 864, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%squeeze_1, %constant_pad_nd_3], 3), kwargs = {})
#   %view_23 : Tensor "f32[4, 3024, 32][96768, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [4, 3024, 32]), kwargs = {})
#   %where_2 : Tensor "f32[4, 3024, 32][96768, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le_2, %full_default, %view_23), kwargs = {})
#   return %where_2
triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_threshold_backward_view_5 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_threshold_backward_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_threshold_backward_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 7354368}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_threshold_backward_view_5(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 387072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 32)
    x4 = xindex // 32
    x1 = ((xindex // 32) % 3024)
    x2 = xindex // 96768
    tmp0 = tl.load(in_ptr0 + (x3), xmask).to(tl.int1)
    tmp1 = x0
    tmp2 = tl.full([1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], 16, tl.int64)
    tmp5 = tmp1 < tmp4
    tmp6 = tl.load(in_ptr1 + (16*x4 + (x0)), tmp5 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tmp1 >= tmp4
    tmp8 = tl.full([1], 32, tl.int64)
    tmp9 = tmp1 < tmp8
    tmp10 = 1 + (x1 // 27)
    tmp11 = tl.full([1], 0, tl.int64)
    tmp12 = tmp10 >= tmp11
    tmp13 = tmp12 & tmp7
    tmp14 = 1 + (x1 // 27)
    tmp15 = tl.full([1], 1, tl.int64)
    tmp16 = tmp14 >= tmp15
    tmp17 = tmp16 & tmp13
    tmp18 = tl.load(in_ptr2 + (432 + 16*((x1 % 27)) + 864*(x1 // 27) + 96768*x2 + ((-16) + x0)), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = 0.0
    tmp20 = tl.where(tmp16, tmp18, tmp19)
    tmp21 = tl.full([1], 112, tl.int64)
    tmp22 = tmp14 < tmp21
    tmp23 = tmp22 & tmp13
    tmp24 = tl.load(in_ptr2 + (864 + 16*((x1 % 27)) + 864*(x1 // 27) + 96768*x2 + ((-16) + x0)), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.where(tmp22, tmp24, tmp19)
    tmp26 = tmp20 + tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp13, tmp26, tmp27)
    tmp29 = tl.full(tmp28.shape, 0.0, tmp28.dtype)
    tmp30 = tl.where(tmp7, tmp28, tmp29)
    tmp31 = tl.where(tmp5, tmp6, tmp30)
    tmp32 = 0.0
    tmp33 = tl.where(tmp0, tmp32, tmp31)
    tl.store(out_ptr0 + (x3), tmp33, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/d7/cd7cue3beez7mf34karxuoazwflzrbzlr4jxm2zyovb7nhkfuf2i.py
# Topologically Sorted Source Nodes: [view_25, mul_4, mul_5, sum_4, layer_norm, mul_6, sum_5, mul_7, sub_2, sub_3, div, mul_8], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.native_layer_norm]
# Source node to ATen node mapping:
#   div => div
#   layer_norm => mul_1, sub
#   mul_4 => mul_4
#   mul_5 => mul_5
#   mul_6 => mul_6
#   mul_7 => mul_7
#   mul_8 => mul_8
#   sub_2 => sub_2
#   sub_3 => sub_3
#   sum_4 => sum_4
#   sum_5 => sum_5
#   view_25 => view_25
# Graph fragment:
#   %mm_11 : Tensor "f32[12096, 128][128, 1]cuda:0" = PlaceHolder[target=mm_11]
#   %primals_5 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_5]
#   %primals_4 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %getitem_1 : Tensor "f32[4, 3024, 1][3040, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[4, 3024, 1][3040, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %sum_4 : Tensor "f32[4, 3024, 1][3040, 1, 12160]cuda:0" = PlaceHolder[target=sum_4]
#   %sum_5 : Tensor "f32[4, 3024, 1][3040, 1, 12160]cuda:0" = PlaceHolder[target=sum_5]
#   %view_25 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [4, 3024, 128]), kwargs = {})
#   %mul_4 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_25, %primals_5), kwargs = {})
#   %mul_5 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, 128), kwargs = {})
#   %sum_4 : Tensor "f32[4, 3024, 1][3024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_4, [2], True), kwargs = {})
#   %sub : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul_1 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_6 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %mul_1), kwargs = {})
#   %sum_5 : Tensor "f32[4, 3024, 1][3024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_6, [2], True), kwargs = {})
#   %mul_7 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %sum_5), kwargs = {})
#   %sub_2 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_5, %sum_4), kwargs = {})
#   %sub_3 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_2, %mul_7), kwargs = {})
#   %div : Tensor "f32[4, 3024, 1][3024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt, 128), kwargs = {})
#   %mul_8 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div, %sub_3), kwargs = {})
#   return %sum_4,%sum_5,%mul_8
triton_red_fused_native_layer_norm_native_layer_norm_backward_view_6 = async_compile.triton('triton_red_fused_native_layer_norm_native_layer_norm_backward_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 128},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_native_layer_norm_native_layer_norm_backward_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 96768, 'r0_': 24773120}}
)
@triton.jit
def triton_red_fused_native_layer_norm_native_layer_norm_backward_view_6(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 12096
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x3 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x0 = (xindex % 3024)
    x1 = xindex // 3024
    tmp7 = tl.load(in_ptr3 + (x0 + 3040*x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x0 + 3040*x1), xmask, eviction_policy='evict_last')
    _tmp13 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_2 + 128*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp6 = tl.load(in_ptr2 + (r0_2 + 128*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
        tmp8 = tmp6 - tmp7
        tmp10 = tmp8 * tmp9
        tmp11 = tmp2 * tmp10
        tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
        tmp14 = _tmp13 + tmp12
        _tmp13 = tl.where(r0_mask & xmask, tmp14, _tmp13)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tmp13 = tl.sum(_tmp13, 1)[:, None]
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp17 = tl.load(in_ptr0 + (r0_2 + 128*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp18 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp23 = tl.load(in_ptr2 + (r0_2 + 128*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp15 = 0.0078125
        tmp16 = tmp9 * tmp15
        tmp19 = tmp17 * tmp18
        tmp20 = 128.0
        tmp21 = tmp19 * tmp20
        tmp22 = tmp21 - tmp4
        tmp24 = tmp23 - tmp7
        tmp25 = tmp24 * tmp9
        tmp26 = tmp25 * tmp13
        tmp27 = tmp22 - tmp26
        tmp28 = tmp16 * tmp27
        tl.store(out_ptr2 + (r0_2 + 128*x3), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/kj/ckjjh63z3523stpsoiwxsnsr345lpp4ack7xtw7jmmjkvtq2kwu7.py
# Topologically Sorted Source Nodes: [view_25, layer_norm, mul_9, sum_6, sum_7], Original ATen: [aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   layer_norm => mul_1, sub
#   mul_9 => mul_9
#   sum_6 => sum_6
#   sum_7 => sum_7
#   view_25 => view_25
# Graph fragment:
#   %mm_11 : Tensor "f32[12096, 128][128, 1]cuda:0" = PlaceHolder[target=mm_11]
#   %primals_4 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %getitem_1 : Tensor "f32[4, 3024, 1][3040, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[4, 3024, 1][3040, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %view_25 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [4, 3024, 128]), kwargs = {})
#   %sub : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul_1 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_9 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_25, %mul_1), kwargs = {})
#   %sum_6 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_9, [0, 1]), kwargs = {})
#   %sum_7 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_25, [0, 1]), kwargs = {})
#   return %buf17,%buf19
triton_red_fused_native_layer_norm_native_layer_norm_backward_view_7 = async_compile.triton('triton_red_fused_native_layer_norm_native_layer_norm_backward_view_7', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_native_layer_norm_native_layer_norm_backward_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 12580864, 'r0_': 96768}}
)
@triton.jit
def triton_red_fused_native_layer_norm_native_layer_norm_backward_view_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 12160
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 128
    x0 = (xindex % 128)
    _tmp13 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    _tmp16 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = r0_2 + 128*x1
        tmp1 = tl.full([1, 1], 12096, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 128*(((r0_2 + 128*x1) % 12096))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr1 + (x0 + 128*(((r0_2 + 128*x1) % 12096))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp5 = tl.load(in_ptr2 + (3040*((((r0_2 + 128*x1) // 3024) % 4)) + (((r0_2 + 128*x1) % 3024))), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
        tmp6 = tmp4 - tmp5
        tmp7 = tl.load(in_ptr3 + (3040*((((r0_2 + 128*x1) // 3024) % 4)) + (((r0_2 + 128*x1) % 3024))), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
        tmp8 = tmp6 * tmp7
        tmp9 = tmp3 * tmp8
        tmp10 = tl.full(tmp9.shape, 0, tmp9.dtype)
        tmp11 = tl.where(tmp2, tmp9, tmp10)
        tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
        tmp14 = _tmp13 + tmp12
        _tmp13 = tl.where(r0_mask & xmask, tmp14, _tmp13)
        tmp15 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
    tmp13 = tl.sum(_tmp13, 1)[:, None]
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp13, xmask)
    tl.store(out_ptr1 + (x3), tmp16, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/uc/cucfxxxzfmhxuye62jdib6qzjlpv7no3m4443htxekypjtpsrdgt.py
# Topologically Sorted Source Nodes: [view_25, layer_norm, mul_9, sum_6], Original ATen: [aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   layer_norm => mul_1, sub
#   mul_9 => mul_9
#   sum_6 => sum_6
#   view_25 => view_25
# Graph fragment:
#   %buf17 : Tensor "f32[128, 95][1, 128]cuda:0" = PlaceHolder[target=buf17]
#   %view_25 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [4, 3024, 128]), kwargs = {})
#   %sub : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul_1 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_9 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_25, %mul_1), kwargs = {})
#   %sum_6 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_9, [0, 1]), kwargs = {})
#   return %sum_6
triton_red_fused_native_layer_norm_native_layer_norm_backward_view_8 = async_compile.triton('triton_red_fused_native_layer_norm_native_layer_norm_backward_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 128, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_native_layer_norm_native_layer_norm_backward_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 49664, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_native_layer_norm_native_layer_norm_backward_view_8(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 95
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
        primals_4, primals_5, primals_7, primals_8, primals_9, primals_10, unsqueeze, getitem_1, rsqrt, view_10, view_12, view_14, le, le_1, le_2, permute_17, tangents_1 = args
        args.clear()
        assert_size_stride(primals_4, (4, 3024, 128), (387072, 128, 1))
        assert_size_stride(primals_5, (128, ), (1, ))
        assert_size_stride(primals_7, (128, 32), (32, 1))
        assert_size_stride(primals_8, (16, 16), (16, 1))
        assert_size_stride(primals_9, (16, 16), (16, 1))
        assert_size_stride(primals_10, (16, 16), (16, 1))
        assert_size_stride(unsqueeze, (1, 163296, 1), (163296, 1, 1))
        assert_size_stride(getitem_1, (4, 3024, 1), (3040, 1, 1))
        assert_size_stride(rsqrt, (4, 3024, 1), (3040, 1, 1))
        assert_size_stride(view_10, (653184, 16), (16, 1))
        assert_size_stride(view_12, (653184, 16), (16, 1))
        assert_size_stride(view_14, (653184, 16), (16, 1))
        assert_size_stride(le, (4, 112, 27, 54, 16), (2623488, 23424, 864, 16, 1))
        assert_size_stride(le_1, (4, 112, 27, 54, 16), (2623488, 23424, 864, 16, 1))
        assert_size_stride(le_2, (4, 3024, 32), (96768, 32, 1))
        assert_size_stride(permute_17, (128, 12096), (1, 128))
        assert_size_stride(tangents_1, (4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((16, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_17, permute_5, permute_8], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:156
            extern_kernels.mm(reinterpret_tensor(tangents_1, (16, 653184), (1, 16), 0), view_14, out=buf0)
            del view_14
            buf1 = empty_strided_cuda((653184, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_17, input_7, permute_7, mm_5], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:157
            extern_kernels.mm(reinterpret_tensor(tangents_1, (653184, 16), (16, 1), 0), primals_10, out=buf1)
            del primals_10
            buf2 = reinterpret_tensor(buf1, (4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), 0); del buf1  # reuse
            # Topologically Sorted Source Nodes: [view_18, scalar_tensor, where], Original ATen: [aten.view, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused_threshold_backward_view_0:158
            stream0 = get_raw_stream(0)
            triton_poi_fused_threshold_backward_view_0.run(buf2, le, 10450944, stream=stream0)
            del le
            buf3 = empty_strided_cuda((16, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_18, scalar_tensor, where, view_19, permute_9, permute_12], Original ATen: [aten.view, aten.threshold_backward, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:159
            extern_kernels.mm(reinterpret_tensor(buf2, (16, 653184), (1, 16), 0), view_12, out=buf3)
            del view_12
            buf4 = empty_strided_cuda((653184, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_18, scalar_tensor, where, view_19, input_5, permute_11, mm_7], Original ATen: [aten.view, aten.threshold_backward, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:160
            extern_kernels.mm(reinterpret_tensor(buf2, (653184, 16), (16, 1), 0), primals_9, out=buf4)
            del primals_9
            buf5 = reinterpret_tensor(buf4, (4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), 0); del buf4  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor, view_20, where_1], Original ATen: [aten.threshold_backward, aten.view]
            # [Provenance debug handles] triton_poi_fused_threshold_backward_view_0:161
            stream0 = get_raw_stream(0)
            triton_poi_fused_threshold_backward_view_0.run(buf5, le_1, 10450944, stream=stream0)
            del le_1
            buf6 = empty_strided_cuda((16, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, view_20, where_1, view_21, permute_13, permute_16], Original ATen: [aten.threshold_backward, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:162
            extern_kernels.mm(reinterpret_tensor(buf5, (16, 653184), (1, 16), 0), view_10, out=buf6)
            del view_10
            buf7 = reinterpret_tensor(buf2, (653184, 16), (16, 1), 0); del buf2  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor, view_20, where_1, view_21, input_3, permute_15, mm_9], Original ATen: [aten.threshold_backward, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:163
            extern_kernels.mm(reinterpret_tensor(buf5, (653184, 16), (16, 1), 0), primals_8, out=buf7)
            del buf5
            del primals_8
            buf8 = empty_strided_cuda((4, 112, 1, 54, 16), (96768, 864, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_22, add_7, sum_1], Original ATen: [aten.view, aten.add, aten.sum]
            # [Provenance debug handles] triton_per_fused_add_sum_view_1:164
            stream0 = get_raw_stream(0)
            triton_per_fused_add_sum_view_1.run(tangents_1, buf7, buf8, 387072, 27, stream=stream0)
            buf21 = empty_strided_cuda((1, 147456, 16), (2359296, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_26, full_2, rowcol_indices_1, slice_9], Original ATen: [aten.view, aten.new_zeros, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_expand_new_zeros_scatter_add_view_2:165
            stream0 = get_raw_stream(0)
            triton_poi_fused_expand_new_zeros_scatter_add_view_2.run(buf21, 2359296, stream=stream0)
            buf9 = empty_strided_cuda((1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_22, add_7, sum_2, view_26, full_2, rowcol_indices_1, slice_9], Original ATen: [aten.view, aten.add, aten.sum, aten.new_zeros, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_add_expand_new_zeros_scatter_add_sum_view_3:166
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_new_zeros_scatter_add_sum_view_3.run(tangents_1, buf7, unsqueeze, buf9, buf21, 2612736, stream=stream0)
            del unsqueeze
            buf10 = empty_strided_cuda((4, 112, 27, 1, 16), (48384, 432, 16, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_22, add_7, sum_3], Original ATen: [aten.view, aten.add, aten.sum]
            # [Provenance debug handles] triton_per_fused_add_sum_view_4:167
            stream0 = get_raw_stream(0)
            triton_per_fused_add_sum_view_4.run(tangents_1, buf7, buf10, 193536, 54, stream=stream0)
            del buf7
            del tangents_1
            buf11 = empty_strided_cuda((4, 3024, 32), (96768, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scalar_tensor, squeeze, squeeze_1, slice_7, slice_8, full, _generalized_scatter, _generalized_scatter_1, add_8, constant_pad_nd_3, cat_3, view_23, where_2], Original ATen: [aten.threshold_backward, aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.cat, aten.view]
            # [Provenance debug handles] triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_threshold_backward_view_5:168
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_threshold_backward_view_5.run(le_2, buf10, buf8, buf11, 387072, stream=stream0)
            del buf10
            del buf8
            del le_2
            buf12 = empty_strided_cuda((128, 32), (32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_24, permute_20], Original ATen: [aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:169
            extern_kernels.mm(permute_17, reinterpret_tensor(buf11, (12096, 32), (32, 1), 0), out=buf12)
            del permute_17
            buf13 = empty_strided_cuda((12096, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_24, permute_18, mm_11], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:170
            extern_kernels.mm(reinterpret_tensor(buf11, (12096, 32), (32, 1), 0), reinterpret_tensor(primals_7, (32, 128), (1, 32), 0), out=buf13)
            del buf11
            del primals_7
            buf16 = empty_strided_cuda((4, 3024, 128), (387072, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_25, mul_4, mul_5, sum_4, layer_norm, mul_6, sum_5, mul_7, sub_2, sub_3, div, mul_8], Original ATen: [aten.view, aten.native_layer_norm_backward, aten.native_layer_norm]
            # [Provenance debug handles] triton_red_fused_native_layer_norm_native_layer_norm_backward_view_6:171
            stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_native_layer_norm_backward_view_6.run(buf13, primals_5, primals_4, getitem_1, rsqrt, buf16, 12096, 128, stream=stream0)
            del primals_5
            buf17 = empty_strided_cuda((128, 95), (1, 128), torch.float32)
            buf19 = empty_strided_cuda((128, 95), (1, 128), torch.float32)
            # Topologically Sorted Source Nodes: [view_25, layer_norm, mul_9, sum_6, sum_7], Original ATen: [aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused_native_layer_norm_native_layer_norm_backward_view_7:172
            stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_native_layer_norm_backward_view_7.run(buf13, primals_4, getitem_1, rsqrt, buf17, buf19, 12160, 128, stream=stream0)
            del buf13
            del getitem_1
            del primals_4
            del rsqrt
            buf18 = empty_strided_cuda((128, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_25, layer_norm, mul_9, sum_6], Original ATen: [aten.view, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused_native_layer_norm_native_layer_norm_backward_view_8:173
            stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_native_layer_norm_backward_view_8.run(buf17, buf18, 128, 95, stream=stream0)
            del buf17
            buf20 = empty_strided_cuda((128, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_25, sum_7], Original ATen: [aten.view, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused_native_layer_norm_native_layer_norm_backward_view_8:174
            stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_native_layer_norm_backward_view_8.run(buf19, buf20, 128, 95, stream=stream0)
            del buf19
        return (None, reinterpret_tensor(buf21, (1, 384, 384, 16), (2359296, 6144, 16, 1), 0), buf9, buf16, buf18, buf20, buf12, buf6, buf3, buf0, None, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_4 = rand_strided((4, 3024, 128), (387072, 128, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((128, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze = rand_strided((1, 163296, 1), (163296, 1, 1), device='cuda:0', dtype=torch.int64)
    getitem_1 = rand_strided((4, 3024, 1), (3040, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt = rand_strided((4, 3024, 1), (3040, 1, 1), device='cuda:0', dtype=torch.float32)
    view_10 = rand_strided((653184, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    view_12 = rand_strided((653184, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    view_14 = rand_strided((653184, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    le = rand_strided((4, 112, 27, 54, 16), (2623488, 23424, 864, 16, 1), device='cuda:0', dtype=torch.bool)
    le_1 = rand_strided((4, 112, 27, 54, 16), (2623488, 23424, 864, 16, 1), device='cuda:0', dtype=torch.bool)
    le_2 = rand_strided((4, 3024, 32), (96768, 32, 1), device='cuda:0', dtype=torch.bool)
    permute_17 = rand_strided((128, 12096), (1, 128), device='cuda:0', dtype=torch.float32)
    tangents_1 = rand_strided((4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_4, primals_5, primals_7, primals_8, primals_9, primals_10, unsqueeze, getitem_1, rsqrt, view_10, view_12, view_14, le, le_1, le_2, permute_17, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
