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


# kernel path: /tmp/mf_real_inductor_3857048/d5/cd5pjfketxhgq6u5tlwboqfezhy4qxp7whwoz4xtq77h76rj3d6y.py
# Topologically Sorted Source Nodes: [squeeze, sum_3, squeeze_1, slice_3, slice_4, full, _generalized_scatter, _generalized_scatter_1, add_2, constant_pad_nd_1, cat_1], Original ATen: [aten.squeeze, aten.sum, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.cat]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_2 => add_2
#   cat_1 => cat_1
#   constant_pad_nd_1 => constant_pad_nd_1
#   full => full_default
#   slice_3 => slice_3
#   slice_4 => slice_4
#   squeeze => squeeze
#   squeeze_1 => squeeze_1
#   sum_3 => sum_3
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %sum_3 : Tensor "f32[4, 112, 27, 1, 16][48384, 432, 16, 16, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %squeeze : Tensor "f32[4, 112, 54, 16][96768, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_1, 2), kwargs = {})
#   %sum_3 : Tensor "f32[4, 112, 27, 1, 16][48384, 432, 16, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [3], True), kwargs = {})
#   %squeeze_1 : Tensor "f32[4, 112, 27, 16][48384, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_3, 3), kwargs = {})
#   %slice_3 : Tensor "f32[4, 112, 27, 16][96768, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 2, 0, 27), kwargs = {})
#   %slice_4 : Tensor "f32[4, 112, 27, 16][96768, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 2, 27, 54), kwargs = {})
#   %full_default : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([4, 113, 27, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default, %slice_4, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default, %slice_3, 1, 0, -1), kwargs = {})
#   %add_2 : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %constant_pad_nd_1 : Tensor "f32[4, 112, 27, 16][48384, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_2, [0, 0, 0, 0, -1, 0]), kwargs = {})
#   %cat_1 : Tensor "f32[4, 112, 27, 32][96768, 864, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%squeeze_1, %constant_pad_nd_1], 3), kwargs = {})
#   return %sum_3,%buf3
triton_per_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_sum_0 = async_compile.triton('triton_per_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_sum_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_sum_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 43352064, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_sum_0(in_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr1 + (x0 + 32*x1), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/lo/clovyiwlil2q6zchicazmsfy32j2kosonzil3krdapgmnn5golkf.py
# Topologically Sorted Source Nodes: [sum_1], Original ATen: [aten.sum]
# Source node to ATen node mapping:
#   sum_1 => sum_1
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %sum_1 : Tensor "f32[4, 112, 1, 54, 16][96768, 864, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [2], True), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_sum_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 44900352, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_sum_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ov/covsmiw4iwy5dxfvnsgifzhouj2blhy47rvznhhu66oc2i7nyf36.py
# Topologically Sorted Source Nodes: [squeeze, slice_3, slice_4, full, _generalized_scatter, _generalized_scatter_1, add_2, constant_pad_nd_1], Original ATen: [aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_2 => add_2
#   constant_pad_nd_1 => constant_pad_nd_1
#   full => full_default
#   slice_3 => slice_3
#   slice_4 => slice_4
#   squeeze => squeeze
# Graph fragment:
#   %sum_1 : Tensor "f32[4, 112, 1, 54, 16][96768, 864, 864, 16, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %squeeze : Tensor "f32[4, 112, 54, 16][96768, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_1, 2), kwargs = {})
#   %slice_3 : Tensor "f32[4, 112, 27, 16][96768, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 2, 0, 27), kwargs = {})
#   %slice_4 : Tensor "f32[4, 112, 27, 16][96768, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 2, 27, 54), kwargs = {})
#   %full_default : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([4, 113, 27, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default, %slice_4, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default, %slice_3, 1, 0, -1), kwargs = {})
#   %add_2 : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %constant_pad_nd_1 : Tensor "f32[4, 112, 27, 16][48384, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_2, [0, 0, 0, 0, -1, 0]), kwargs = {})
#   return %constant_pad_nd_1
triton_poi_fused_add_constant_pad_nd_slice_slice_backward_squeeze_2 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_slice_slice_backward_squeeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_slice_slice_backward_squeeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3096576}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_slice_slice_backward_squeeze_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 193536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = ((xindex // 432) % 112)
    x4 = (xindex % 432)
    x5 = xindex // 432
    x0 = (xindex % 16)
    x6 = xindex // 16
    tmp0 = 1 + x2
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = 1 + x2
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + (432 + x4 + 864*x5), tmp6 & xmask, other=0.0)
    tmp8 = 0.0
    tmp9 = tl.where(tmp5, tmp7, tmp8)
    tmp10 = tl.full([1], 112, tl.int64)
    tmp11 = tmp3 < tmp10
    tmp12 = tmp11 & tmp2
    tmp13 = tl.load(in_ptr0 + (864 + x4 + 864*x5), tmp12 & xmask, other=0.0)
    tmp14 = tl.where(tmp11, tmp13, tmp8)
    tmp15 = tmp9 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp2, tmp15, tmp16)
    tl.store(out_ptr0 + (x0 + 32*x6), tmp17, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/op/copulvksbuooenb3grmxz534q7rgrn4cgpx2udvigymc4kutevxg.py
# Topologically Sorted Source Nodes: [sum_2], Original ATen: [aten.sum]
# Source node to ATen node mapping:
#   sum_2 => sum_2
# Graph fragment:
#   %tangents_1 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %sum_2 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [0], True), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_sum_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 62705664}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_sum_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2612736
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (2612736 + x0), xmask)
    tmp3 = tl.load(in_ptr0 + (5225472 + x0), xmask)
    tmp5 = tl.load(in_ptr0 + (7838208 + x0), xmask)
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
        assert_size_stride(tangents_1, (4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf5 = empty_strided_cuda((4, 112, 27, 32), (96768, 864, 32, 1), torch.float32)
            buf3 = reinterpret_tensor(buf5, (4, 112, 27, 16), (96768, 864, 32, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [squeeze, sum_3, squeeze_1, slice_3, slice_4, full, _generalized_scatter, _generalized_scatter_1, add_2, constant_pad_nd_1, cat_1], Original ATen: [aten.squeeze, aten.sum, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.cat]
            # [Provenance debug handles] triton_per_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_sum_0:46
            stream0 = get_raw_stream(0)
            triton_per_fused_add_cat_constant_pad_nd_slice_slice_backward_squeeze_sum_0.run(tangents_1, buf3, 193536, 54, stream=stream0)
            buf0 = empty_strided_cuda((4, 112, 1, 54, 16), (96768, 864, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [sum_1], Original ATen: [aten.sum]
            # [Provenance debug handles] triton_per_fused_sum_1:47
            stream0 = get_raw_stream(0)
            triton_per_fused_sum_1.run(tangents_1, buf0, 387072, 27, stream=stream0)
            buf4 = reinterpret_tensor(buf5, (4, 112, 27, 16), (96768, 864, 32, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [squeeze, slice_3, slice_4, full, _generalized_scatter, _generalized_scatter_1, add_2, constant_pad_nd_1], Original ATen: [aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_add_constant_pad_nd_slice_slice_backward_squeeze_2:48
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_slice_slice_backward_squeeze_2.run(buf0, buf4, 193536, stream=stream0)
            del buf0
            buf1 = empty_strided_cuda((1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [sum_2], Original ATen: [aten.sum]
            # [Provenance debug handles] triton_poi_fused_sum_3:49
            stream0 = get_raw_stream(0)
            triton_poi_fused_sum_3.run(tangents_1, buf1, 2612736, stream=stream0)
            del tangents_1
        return (reinterpret_tensor(buf5, (4, 3024, 32), (96768, 32, 1), 0), buf1, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    tangents_1 = rand_strided((4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
