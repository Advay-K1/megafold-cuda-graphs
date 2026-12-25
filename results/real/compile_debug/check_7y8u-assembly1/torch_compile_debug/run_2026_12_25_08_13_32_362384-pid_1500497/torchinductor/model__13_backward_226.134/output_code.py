# AOT ID: ['13_backward']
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


# kernel path: /tmp/mf_real_inductor_3855572/w7/cw77kqr3eocgenzbrxaqeiowomeaqed5hrnraiw7lj7pbbzrsfxf.py
# Topologically Sorted Source Nodes: [convert_element_type_47], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_47 => convert_element_type_47
# Graph fragment:
#   %mm_12 : Tensor "bf16[16, 16][16, 1]cuda:0" = PlaceHolder[target=mm_12]
#   %convert_element_type_47 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_12, torch.float32), kwargs = {})
#   return %convert_element_type_47
triton_poi_fused__to_copy_0 = async_compile.triton('triton_poi_fused__to_copy_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2560}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 256
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/q2/cq2cs2vwtvgcycgvirqsf4ht2wgo6ht2jhx3silo2byc7vrvrjiz.py
# Topologically Sorted Source Nodes: [full], Original ATen: [aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   full => full_default_3
# Graph fragment:
#   %full_default_3 : Tensor "f32[33, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([33, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %index_put
triton_poi_fused_embedding_dense_backward_1 = async_compile.triton('triton_poi_fused_embedding_dense_backward_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_embedding_dense_backward_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 33792}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_1(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4224
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/wt/cwtmiiax6epxx3cocxzccler5e3hrrg6qzszhd3ezupeouvlg7tr.py
# Topologically Sorted Source Nodes: [full_1], Original ATen: [aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   full_1 => full_default_5
# Graph fragment:
#   %full_default_5 : Tensor "f32[33, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([33, 384], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %index_put_1
triton_poi_fused_embedding_dense_backward_2 = async_compile.triton('triton_poi_fused_embedding_dense_backward_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_embedding_dense_backward_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 101376}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12672
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/y6/cy6nvtpb72uc32kwjthhyy3qs3d2jakquethvlvc7wwfxtk7dshk.py
# Topologically Sorted Source Nodes: [convert_element_type_20, sum_2, sum_3, squeeze, squeeze_1, add_5, eq, unsqueeze_7, avg_1, where_2, full, index_put, sum_4, convert_element_type_22, sum_5, convert_element_type_23, squeeze_2, squeeze_3, cat_1], Original ATen: [aten._to_copy, aten.sum, aten.squeeze, aten.add, aten.embedding_dense_backward, aten.masked_fill, aten.cat]
# Source node to ATen node mapping:
#   add_5 => add_5
#   avg_1 => full_default
#   cat_1 => cat_1
#   convert_element_type_20 => convert_element_type_20
#   convert_element_type_22 => convert_element_type_22
#   convert_element_type_23 => convert_element_type_23
#   eq => eq
#   full => full_default_3
#   index_put => index_put
#   squeeze => squeeze
#   squeeze_1 => squeeze_1
#   squeeze_2 => squeeze_2
#   squeeze_3 => squeeze_3
#   sum_2 => sum_2
#   sum_3 => sum_3
#   sum_4 => sum_4
#   sum_5 => sum_5
#   unsqueeze_7 => unsqueeze_7
#   where_2 => where_2
# Graph fragment:
#   %tangents_3 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0" = PlaceHolder[target=tangents_3]
#   %sum_4 : Tensor "f32[1, 384, 1, 128][49152, 128, 49152, 1]cuda:0" = PlaceHolder[target=sum_4]
#   %where_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=where_1]
#   %sum_3 : Tensor "f32[1, 1, 384, 128][49152, 49152, 128, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %sum_2 : Tensor "f32[1, 384, 1, 128][49152, 128, 128, 1]cuda:0" = PlaceHolder[target=sum_2]
#   %index_put : Tensor "f32[33, 128][128, 1]cuda:0" = PlaceHolder[target=index_put]
#   %sum_5 : Tensor "f32[1, 1, 384, 128][49152, 49152, 128, 1]cuda:0" = PlaceHolder[target=sum_5]
#   %convert_element_type_20 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%tangents_3, torch.bfloat16), kwargs = {})
#   %sum_2 : Tensor "f32[1, 384, 1, 128][49152, 128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_3, [2], True), kwargs = {dtype: torch.float32})
#   %sum_3 : Tensor "f32[1, 1, 384, 128][49152, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_3, [1], True), kwargs = {dtype: torch.float32})
#   %squeeze : Tensor "f32[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_3, 1), kwargs = {})
#   %squeeze_1 : Tensor "f32[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_2, 2), kwargs = {})
#   %add_5 : Tensor "f32[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%squeeze, %squeeze_1), kwargs = {})
#   %eq : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%where_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%eq, -1), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "f32[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_7, %full_default, %add_5), kwargs = {})
#   %full_default_3 : Tensor "f32[33, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([33, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %index_put : Tensor "f32[33, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index_put_.default](args = (%full_default_3, [%where_1], %where_2, True), kwargs = {})
#   %sum_4 : Tensor "f32[1, 384, 1, 128][49152, 128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type_20, [2], True), kwargs = {dtype: torch.float32})
#   %convert_element_type_22 : Tensor "bf16[1, 384, 1, 128][49152, 128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sum_4, torch.bfloat16), kwargs = {})
#   %sum_5 : Tensor "f32[1, 1, 384, 128][49152, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type_20, [1], True), kwargs = {dtype: torch.float32})
#   %convert_element_type_23 : Tensor "bf16[1, 1, 384, 128][49152, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sum_5, torch.bfloat16), kwargs = {})
#   %squeeze_2 : Tensor "bf16[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%convert_element_type_23, 1), kwargs = {})
#   %squeeze_3 : Tensor "bf16[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%convert_element_type_22, 2), kwargs = {})
#   %cat_1 : Tensor "bf16[1, 384, 256][98304, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%squeeze_3, %squeeze_2], 2), kwargs = {})
#   return %sum_2,%sum_4,%buf8,%sum_3,%sum_5,%buf3,%buf9
triton_red_fused__to_copy_add_cat_embedding_dense_backward_masked_fill_squeeze_sum_3 = async_compile.triton('triton_red_fused__to_copy_add_cat_embedding_dense_backward_masked_fill_squeeze_sum_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 65536, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'out_ptr2': '*bf16', 'out_ptr5': '*fp32', 'out_ptr6': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_cat_embedding_dense_backward_masked_fill_squeeze_sum_3', 'mutated_arg_names': ['out_ptr5'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 3, 'num_store': 3, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__to_copy_add_cat_embedding_dense_backward_masked_fill_squeeze_sum_3(in_ptr0, in_ptr1, out_ptr2, out_ptr5, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 49152
    r0_numel = 384
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 128)
    x1 = xindex // 128
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_2 + 49152*x1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask, tmp3, _tmp2)
        tmp4 = tmp0.to(tl.float32)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask, tmp8, _tmp7)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    tmp9 = tmp7.to(tl.float32)
    tl.store(out_ptr2 + (x0 + 256*x1), tmp9, None)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    _tmp17 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp10 = tl.load(in_ptr0 + (x3 + 49152*r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask, tmp13, _tmp12)
        tmp14 = tmp10.to(tl.float32)
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
        tmp18 = _tmp17 + tmp16
        _tmp17 = tl.where(r0_mask, tmp18, _tmp17)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tmp17 = tl.sum(_tmp17, 1)[:, None]
    tmp19 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last')
    tmp20 = tl.full([1, 1], 33, tl.int32)
    tmp21 = tmp19 + tmp20
    tmp22 = tmp19 < 0
    tmp23 = tl.where(tmp22, tmp21, tmp19)
    tl.device_assert((0 <= tmp23) & (tmp23 < 33), "index out of bounds: 0 <= tmp23 < 33")
    tmp25 = tl.full([1, 1], -1, tl.int64)
    tmp26 = tmp19 == tmp25
    tmp27 = tmp12 + tmp2
    tmp28 = 0.0
    tmp29 = tl.where(tmp26, tmp28, tmp27)
    tmp30 = tmp17.to(tl.float32)
    tl.atomic_add(out_ptr5 + (x0 + 128*tmp23), tmp29, None, sem='relaxed')
    tl.store(out_ptr6 + (x0 + 256*x1), tmp30, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/bu/cbuuif4dp43gitszmklpqusg7wwz3q54svjbg7qpijm2qyt6nald.py
# Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default
# Graph fragment:
#   %view_8 : Tensor "bf16[384, 417][417, 1]cuda:0" = PlaceHolder[target=view_8]
#   %constant_pad_nd_default : Tensor "bf16[384, 424][424, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_8, [0, 7, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default
triton_poi_fused_mm_4 = async_compile.triton('triton_poi_fused_mm_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 971520}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /tmp/mf_real_inductor_3855572/ah/cahar67edy6ndnh7vlk2berz7z5yn3ntnlzyfo2igidudsthrn4c.py
# Topologically Sorted Source Nodes: [convert_element_type_28], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_28 => convert_element_type_28
# Graph fragment:
#   %mm_6 : Tensor "bf16[256, 417][417, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %convert_element_type_28 : Tensor "f32[256, 417][417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_6, torch.float32), kwargs = {})
#   return %convert_element_type_28
triton_poi_fused__to_copy_5 = async_compile.triton('triton_poi_fused__to_copy_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1067520}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 106752
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/4j/c4jlu4upfre6neny5sofyroew2avattrtscjenynqpuq5ypm5r5t.py
# Topologically Sorted Source Nodes: [convert_element_type_21, eq, unsqueeze_7, avg_1, where_3, full_1, index_put_1, view_14], Original ATen: [aten._to_copy, aten.embedding_dense_backward, aten.masked_fill, aten.view]
# Source node to ATen node mapping:
#   avg_1 => full_default
#   convert_element_type_21 => convert_element_type_21
#   eq => eq
#   full_1 => full_default_5
#   index_put_1 => index_put_1
#   unsqueeze_7 => unsqueeze_7
#   view_14 => view_14
#   where_3 => where_3
# Graph fragment:
#   %where_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=where_1]
#   %tangents_2 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=tangents_2]
#   %index_put_1 : Tensor "f32[33, 384][384, 1]cuda:0" = PlaceHolder[target=index_put_1]
#   %convert_element_type_21 : Tensor "bf16[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%tangents_2, torch.bfloat16), kwargs = {})
#   %eq : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%where_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%eq, -1), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_3 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_7, %full_default, %tangents_2), kwargs = {})
#   %full_default_5 : Tensor "f32[33, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([33, 384], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %index_put_1 : Tensor "f32[33, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index_put_.default](args = (%full_default_5, [%where_1], %where_3, True), kwargs = {})
#   %view_14 : Tensor "bf16[384, 384][384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_21, [384, 384]), kwargs = {})
#   return %buf5,%view_14
triton_poi_fused__to_copy_embedding_dense_backward_masked_fill_view_6 = async_compile.triton('triton_poi_fused__to_copy_embedding_dense_backward_masked_fill_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_embedding_dense_backward_masked_fill_view_6', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 2, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_embedding_dense_backward_masked_fill_view_6(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 147456
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 384
    x2 = xindex
    x0 = (xindex % 384)
    tmp0 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (x2), None)
    tmp1 = tl.full([XBLOCK], 33, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert((0 <= tmp4) & (tmp4 < 33), "index out of bounds: 0 <= tmp4 < 33")
    tmp6 = tl.full([1], -1, tl.int64)
    tmp7 = tmp0 == tmp6
    tmp9 = 0.0
    tmp10 = tl.where(tmp7, tmp9, tmp8)
    tmp11 = tmp8.to(tl.float32)
    tl.atomic_add(out_ptr0 + (x0 + 384*tmp4), tmp10, None, sem='relaxed')
    tl.store(out_ptr1 + (x2), tmp11, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/cp/ccpsrykkogkf24i2pejr6sljo7gxo3ebsapod3ewqonwrk4pxidw.py
# Topologically Sorted Source Nodes: [avg_1, view_13, convert_element_type_29, add_6, view_15, convert_element_type_35, add_7, slice_3, where_4, clamp, unsqueeze, div_1], Original ATen: [aten.masked_fill, aten.view, aten._to_copy, aten.add, aten.slice, aten.clamp, aten.unsqueeze, aten.div]
# Source node to ATen node mapping:
#   add_6 => add_6
#   add_7 => add_7
#   avg_1 => full_default
#   clamp => clamp_min
#   convert_element_type_29 => convert_element_type_29
#   convert_element_type_35 => convert_element_type_35
#   div_1 => div_1
#   slice_3 => slice_3
#   unsqueeze => unsqueeze_1
#   view_13 => view_13
#   view_15 => view_15
#   where_4 => where_4
# Graph fragment:
#   %bitwise_not : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=bitwise_not]
#   %tangents_1 : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %mm_7 : Tensor "bf16[384, 417][417, 1]cuda:0" = PlaceHolder[target=mm_7]
#   %mm_9 : Tensor "bf16[384, 417][417, 1]cuda:0" = PlaceHolder[target=mm_9]
#   %primals_7 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %full_default : Tensor "f32[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %view_13 : Tensor "bf16[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_7, [1, 384, 417]), kwargs = {})
#   %convert_element_type_29 : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_13, torch.float32), kwargs = {})
#   %add_6 : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_1, %convert_element_type_29), kwargs = {})
#   %view_15 : Tensor "bf16[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [1, 384, 417]), kwargs = {})
#   %convert_element_type_35 : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_15, torch.float32), kwargs = {})
#   %add_7 : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %convert_element_type_35), kwargs = {})
#   %slice_3 : Tensor "f32[1, 384, 384][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_7, 2, 0, 384), kwargs = {})
#   %where_4 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %slice_3), kwargs = {})
#   %clamp_min : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%primals_7, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, -1), kwargs = {})
#   %div_1 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_4, %unsqueeze_1), kwargs = {})
#   return %div_1
triton_poi_fused__to_copy_add_clamp_div_masked_fill_slice_unsqueeze_view_7 = async_compile.triton('triton_poi_fused__to_copy_add_clamp_div_masked_fill_slice_unsqueeze_view_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp32', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_add_clamp_div_masked_fill_slice_unsqueeze_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2359296}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_clamp_div_masked_fill_slice_unsqueeze_view_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 147456
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 384
    x0 = (xindex % 384)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x0 + 417*x1), None)
    tmp2 = tl.load(in_ptr2 + (x0 + 417*x1), None).to(tl.float32)
    tmp5 = tl.load(in_ptr3 + (x0 + 417*x1), None).to(tl.float32)
    tmp10 = tl.load(in_ptr4 + (x1), None, eviction_policy='evict_last')
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 + tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = tmp4 + tmp6
    tmp8 = 0.0
    tmp9 = tl.where(tmp0, tmp8, tmp7)
    tmp11 = tl.full([1], 1, tl.int64)
    tmp12 = triton_helpers.maximum(tmp10, tmp11)
    tmp13 = tmp12.to(tl.float32)
    tmp14 = (tmp9 / tmp13)
    tl.store(out_ptr0 + (x2), tmp14, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/tj/ctj3imeeyum6x2u27i2wtyrd73m3sxoj2rcys32lplwb2gq2ty5b.py
# Topologically Sorted Source Nodes: [, convert_element_type_34], Original ATen: [aten.mm, aten._to_copy]
# Source node to ATen node mapping:
#    => slice_tensor
#   convert_element_type_34 => convert_element_type_34
# Graph fragment:
#   %mm_default : Tensor "bf16[384, 424][424, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %slice_tensor : Tensor "bf16[384, 417][424, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default, 1, 0, -7), kwargs = {})
#   %convert_element_type_34 : Tensor "f32[384, 417][417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%slice_tensor, torch.float32), kwargs = {})
#   return %convert_element_type_34
triton_poi_fused__to_copy_mm_8 = async_compile.triton('triton_poi_fused__to_copy_mm_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_mm_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1601280}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_mm_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 160128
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


# kernel path: /tmp/mf_real_inductor_3855572/r2/cr2gp6holil2wkvwy3nonanfceoz6rho7k4acefuyxo5a4mwir7p.py
# Topologically Sorted Source Nodes: [neg, full_2, _generalized_scatter, _generalized_scatter_1, add_8, full_4, cumsum_indices_2, scatter_add], Original ATen: [aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.unsqueeze, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_8 => add_8
#   cumsum_indices_2 => expand, unsqueeze
#   full_2 => full_default_7
#   full_4 => full_default_9
#   neg => neg
#   scatter_add => scatter_add
# Graph fragment:
#   %neg : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_1,), kwargs = {})
#   %full_default_7 : Tensor "f32[1, 385, 384][147840, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 385, 384], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[1, 385, 384][147840, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_7, %neg, 1, 0, -1), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[1, 385, 384][147840, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_7, %div_1, 1, 1, 9223372036854775807), kwargs = {})
#   %add_8 : Tensor "f32[1, 385, 384][147840, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %full_default_9 : Tensor "f32[1, 3137, 384][1204608, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 3137, 384], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze : Tensor "i64[1, 385, 1][385, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%constant_pad_nd_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 385, 384][385, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 384]), kwargs = {})
#   %scatter_add : Tensor "f32[1, 3137, 384][1204608, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_9, -2, %expand, %add_8), kwargs = {})
#   return %scatter_add
triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_9 = async_compile.triton('triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 9636864}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_9(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1204608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/3b/c3bvh4gcin5khsuqnyd2kwpg63ruzk2n56o5rnidgqcavmtoa32i.py
# Topologically Sorted Source Nodes: [neg, full_2, _generalized_scatter, _generalized_scatter_1, add_8, full_4, cumsum_indices_2, scatter_add], Original ATen: [aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.unsqueeze, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_8 => add_8
#   cumsum_indices_2 => expand, unsqueeze
#   full_2 => full_default_7
#   full_4 => full_default_9
#   neg => neg
#   scatter_add => scatter_add
# Graph fragment:
#   %constant_pad_nd_1 : Tensor "i64[1, 385][385, 1]cuda:0" = PlaceHolder[target=constant_pad_nd_1]
#   %div_1 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=div_1]
#   %scatter_add : Tensor "f32[1, 3137, 384][1204608, 384, 1]cuda:0" = PlaceHolder[target=scatter_add]
#   %neg : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_1,), kwargs = {})
#   %full_default_7 : Tensor "f32[1, 385, 384][147840, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 385, 384], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[1, 385, 384][147840, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_7, %neg, 1, 0, -1), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[1, 385, 384][147840, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_7, %div_1, 1, 1, 9223372036854775807), kwargs = {})
#   %add_8 : Tensor "f32[1, 385, 384][147840, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %full_default_9 : Tensor "f32[1, 3137, 384][1204608, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 3137, 384], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze : Tensor "i64[1, 385, 1][385, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%constant_pad_nd_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 385, 384][385, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 384]), kwargs = {})
#   %scatter_add : Tensor "f32[1, 3137, 384][1204608, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_9, -2, %expand, %add_8), kwargs = {})
#   return %buf21
triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_10 = async_compile.triton('triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_10', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_10(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 147840
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 384
    x2 = xindex
    x0 = (xindex % 384)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 3137)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 3137")
    tmp2 = x1
    tmp3 = tl.full([1], 384, tl.int64)
    tmp4 = tmp2 < tmp3
    tmp5 = tl.load(in_ptr1 + (x2), tmp4 & xmask, other=0.0)
    tmp6 = -tmp5
    tmp7 = tl.full(tmp6.shape, 0.0, tmp6.dtype)
    tmp8 = tl.where(tmp4, tmp6, tmp7)
    tmp9 = 0.0
    tmp10 = tl.where(tmp4, tmp8, tmp9)
    tmp11 = tl.full([1], 1, tl.int64)
    tmp12 = tmp2 >= tmp11
    tmp13 = tl.load(in_ptr1 + ((-384) + x2), tmp12 & xmask, other=0.0)
    tmp14 = tl.where(tmp12, tmp13, tmp9)
    tmp15 = tmp10 + tmp14
    tl.atomic_add(out_ptr0 + (x0 + 384*tmp0), tmp15, xmask, sem='relaxed')
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/fn/cfn2q2u5sbolir2gxbwl2dtjnr3rsruatekqjx6godh4ngbn732u.py
# Topologically Sorted Source Nodes: [constant_pad_nd_2, convert_element_type_36, rev, cumsum_2], Original ATen: [aten.constant_pad_nd, aten._to_copy, aten.flip, aten.cumsum]
# Source node to ATen node mapping:
#   constant_pad_nd_2 => constant_pad_nd_2
#   convert_element_type_36 => convert_element_type_36
#   cumsum_2 => cumsum_2
#   rev => rev
# Graph fragment:
#   %buf21 : Tensor "f32[1, 3137, 384][1204608, 384, 1]cuda:0" = PlaceHolder[target=buf21]
#   %constant_pad_nd_2 : Tensor "f32[1, 3136, 384][1204608, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%scatter_add, [0, 0, -1, 0]), kwargs = {})
#   %convert_element_type_36 : Tensor "bf16[1, 3136, 384][1204608, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%constant_pad_nd_2, torch.bfloat16), kwargs = {})
#   %rev : Tensor "bf16[1, 3136, 384][1204224, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%convert_element_type_36, [1]), kwargs = {})
#   %cumsum_2 : Tensor "f32[1, 3136, 384][1204224, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cumsum.default](args = (%rev, 1), kwargs = {dtype: torch.float32})
#   return %cumsum_2
triton_red_fused__to_copy_constant_pad_nd_cumsum_flip_11 = async_compile.triton('triton_red_fused__to_copy_constant_pad_nd_cumsum_flip_11', '''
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
    size_hints={'x': 512, 'r0_': 4096},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_constant_pad_nd_cumsum_flip_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 9633792, 'r0_': 0}}
)
@triton.jit
def triton_red_fused__to_copy_constant_pad_nd_cumsum_flip_11(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 384
    r0_numel = 3136
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp8 = tl.full([XBLOCK, 1], float('nan'), tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = 3136 + ((-1)*r0_1)
        tmp1 = tl.full([1, 1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = tl.load(in_ptr0 + (1204224 + x0 + ((-384)*r0_1)), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tmp5.to(tl.float32)
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp9, = tl.associative_scan((tmp7,), 1, _triton_helper_fn_add0)
        tmp10 = triton_helpers.select_one((tmp9), rbase == (RBLOCK - 1), dim=-1, keep_dims=True)
        tmp11 = tmp8 + tmp10
        tmp12 = tmp8 + tmp9
        tmp13 = tl.where(roffset > 0, tmp12, tmp9)
        tmp8 = tl.where(roffset > 0, tmp11, tmp10)
        tl.store(out_ptr0 + (x0 + 384*r0_1), tmp13, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/ts/ctsdywmqb3wkwldicvckj7k5ve4jd2js3w5x7xcahfbfhoje6znx.py
# Topologically Sorted Source Nodes: [rev_1, convert_element_type_37, scalar_tensor_5, where_5], Original ATen: [aten.flip, aten._to_copy, aten.threshold_backward]
# Source node to ATen node mapping:
#   convert_element_type_37 => convert_element_type_37
#   rev_1 => rev_1
#   scalar_tensor_5 => full_default_10
#   where_5 => where_5
# Graph fragment:
#   %le_1 : Tensor "b8[1, 3136, 384][1204224, 384, 1]cuda:0" = PlaceHolder[target=le_1]
#   %cumsum_2 : Tensor "f32[1, 3136, 384][1204224, 384, 1]cuda:0" = PlaceHolder[target=cumsum_2]
#   %rev_1 : Tensor "f32[1, 3136, 384][1204224, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%cumsum_2, [1]), kwargs = {})
#   %convert_element_type_37 : Tensor "bf16[1, 3136, 384][1204224, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%rev_1, torch.bfloat16), kwargs = {})
#   %full_default_10 : Tensor "bf16[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_5 : Tensor "bf16[1, 3136, 384][1204224, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le_1, %full_default_10, %convert_element_type_37), kwargs = {})
#   return %where_5
triton_poi_fused__to_copy_flip_threshold_backward_12 = async_compile.triton('triton_poi_fused__to_copy_flip_threshold_backward_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_flip_threshold_backward_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 10838016}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_flip_threshold_backward_12(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1204224
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 384)
    x1 = xindex // 384
    tmp0 = tl.load(in_ptr0 + (x2), None).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (1203840 + x0 + ((-384)*x1)), None)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = 0.0
    tmp4 = tl.where(tmp0, tmp3, tmp2)
    tl.store(out_ptr0 + (x2), tmp4, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/rx/crxwnxfbbj4ypmdglsr53l6gp3mbl3yddabf2kacsc4rzkdwye2h.py
# Topologically Sorted Source Nodes: [convert_element_type_42], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_42 => convert_element_type_42
# Graph fragment:
#   %mm_10 : Tensor "bf16[384, 128][128, 1]cuda:0" = PlaceHolder[target=mm_10]
#   %convert_element_type_42 : Tensor "f32[384, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_10, torch.float32), kwargs = {})
#   return %convert_element_type_42
triton_poi_fused__to_copy_13 = async_compile.triton('triton_poi_fused__to_copy_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 491520}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_13(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/gg/cgg265q7tk7dtf5qfkll5wnojmshe2ardimx3646ejaa5ynxuunt.py
# Topologically Sorted Source Nodes: [scalar_tensor_5, view_19, where_6], Original ATen: [aten.threshold_backward, aten.view]
# Source node to ATen node mapping:
#   scalar_tensor_5 => full_default_10
#   view_19 => view_19
#   where_6 => where_6
# Graph fragment:
#   %le_2 : Tensor "b8[1, 117, 27, 54, 16][2740608, 23424, 864, 16, 1]cuda:0" = PlaceHolder[target=le_2]
#   %mm_13 : Tensor "bf16[170586, 16][16, 1]cuda:0" = PlaceHolder[target=mm_13]
#   %full_default_10 : Tensor "bf16[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %view_19 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_13, [1, 117, 27, 54, 16]), kwargs = {})
#   %where_6 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le_2, %full_default_10, %view_19), kwargs = {})
#   return %where_6
triton_poi_fused_threshold_backward_view_14 = async_compile.triton('triton_poi_fused_threshold_backward_view_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_threshold_backward_view_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 19105632}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_threshold_backward_view_14(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2729376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 23328)
    x1 = xindex // 23328
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 23424*x1), xmask).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (x2), xmask).to(tl.float32)
    tmp2 = 0.0
    tmp3 = tl.where(tmp0, tmp2, tmp1)
    tl.store(out_ptr0 + (x0 + 23360*x1), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/pw/cpwb2fc2ppfintkexcxd7knguhtnfkalftcvvoleq4f4rjap7q6w.py
# Topologically Sorted Source Nodes: [scalar_tensor_5, view_19, where_6, view_20], Original ATen: [aten.threshold_backward, aten.view]
# Source node to ATen node mapping:
#   scalar_tensor_5 => full_default_10
#   view_19 => view_19
#   view_20 => view_20
#   where_6 => where_6
# Graph fragment:
#   %where_6 : Tensor "bf16[1, 117, 27, 54, 16][2733120, 23360, 864, 16, 1]cuda:0" = PlaceHolder[target=where_6]
#   %full_default_10 : Tensor "bf16[][]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %view_19 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_13, [1, 117, 27, 54, 16]), kwargs = {})
#   %where_6 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le_2, %full_default_10, %view_19), kwargs = {})
#   %view_20 : Tensor "bf16[170586, 16][16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%where_6, [170586, 16]), kwargs = {})
#   return %view_20
triton_poi_fused_threshold_backward_view_15 = async_compile.triton('triton_poi_fused_threshold_backward_view_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_threshold_backward_view_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 16376256}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_threshold_backward_view_15(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2729376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 16)
    x1 = xindex // 16
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 16*((x1 % 1458)) + 23360*(x1 // 1458)), xmask).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/dp/cdpdvqdko55hpacyajh6ft3bidotvzn3q3psfgaqswiaedk6kcnh.py
# Topologically Sorted Source Nodes: [view_23, add_9], Original ATen: [aten.view, aten.add]
# Source node to ATen node mapping:
#   add_9 => add_9
#   view_23 => view_23
# Graph fragment:
#   %tangents_4 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_4]
#   %mm_17 : Tensor "bf16[170586, 16][16, 1]cuda:0" = PlaceHolder[target=mm_17]
#   %view_23 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_17, [1, 117, 27, 54, 16]), kwargs = {})
#   %add_9 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_4, %view_23), kwargs = {})
#   return %add_9
triton_poi_fused_add_view_16 = async_compile.triton('triton_poi_fused_add_view_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*bf16', 'in_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_view_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 21835008}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_view_16(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2729376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.float32)
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x0), tmp2, xmask)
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
        primals_7, view, view_2, view_4, view_6, constant_pad_nd_1, bitwise_not, view_8, where_1, permute_8, permute_12, le_1, permute_16, permute_20, le_2, permute_24, le_3, permute_28, tangents_1, tangents_2, tangents_3, tangents_4 = args
        args.clear()
        assert_size_stride(primals_7, (1, 384), (384, 1))
        assert_size_stride(view, (170586, 16), (16, 1))
        assert_size_stride(view_2, (170586, 16), (16, 1))
        assert_size_stride(view_4, (170586, 16), (16, 1))
        assert_size_stride(view_6, (3136, 128), (128, 1))
        assert_size_stride(constant_pad_nd_1, (1, 385), (385, 1))
        assert_size_stride(bitwise_not, (1, 384, 1), (384, 1, 1))
        assert_size_stride(view_8, (384, 417), (417, 1))
        assert_size_stride(where_1, (1, 384), (384, 1))
        assert_size_stride(permute_8, (256, 417), (417, 1))
        assert_size_stride(permute_12, (384, 417), (417, 1))
        assert_size_stride(le_1, (1, 3136, 384), (1204224, 384, 1))
        assert_size_stride(permute_16, (384, 128), (128, 1))
        assert_size_stride(permute_20, (16, 16), (16, 1))
        assert_size_stride(le_2, (1, 117, 27, 54, 16), (2740608, 23424, 864, 16, 1))
        assert_size_stride(permute_24, (16, 16), (16, 1))
        assert_size_stride(le_3, (1, 117, 27, 54, 16), (2740608, 23424, 864, 16, 1))
        assert_size_stride(permute_28, (16, 16), (16, 1))
        assert_size_stride(tangents_1, (1, 384, 417), (160128, 417, 1))
        assert_size_stride(tangents_2, (1, 384, 384), (147456, 384, 1))
        assert_size_stride(tangents_3, (1, 384, 384, 128), (18874368, 49152, 128, 1))
        assert_size_stride(tangents_4, (1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf27 = empty_strided_cuda((16, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_18, permute_18, permute_21], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:144
            extern_kernels.mm(reinterpret_tensor(tangents_4, (16, 170586), (1, 16), 0), view_4, out=buf27)
            del view_4
            buf29 = empty_strided_cuda((16, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_47], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_0:145
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(buf27, buf29, 256, stream=stream0)
            del buf27
            buf2 = empty_strided_cuda((33, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [full], Original ATen: [aten.embedding_dense_backward]
            # [Provenance debug handles] triton_poi_fused_embedding_dense_backward_1:146
            stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_1.run(buf2, 4224, stream=stream0)
            buf4 = empty_strided_cuda((33, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [full_1], Original ATen: [aten.embedding_dense_backward]
            # [Provenance debug handles] triton_poi_fused_embedding_dense_backward_2:147
            stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_2.run(buf4, 12672, stream=stream0)
            buf10 = empty_strided_cuda((1, 384, 256), (98304, 256, 1), torch.bfloat16)
            buf8 = reinterpret_tensor(buf10, (1, 384, 128), (98304, 256, 1), 0)  # alias
            buf9 = reinterpret_tensor(buf10, (1, 384, 128), (98304, 256, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [convert_element_type_20, sum_2, sum_3, squeeze, squeeze_1, add_5, eq, unsqueeze_7, avg_1, where_2, full, index_put, sum_4, convert_element_type_22, sum_5, convert_element_type_23, squeeze_2, squeeze_3, cat_1], Original ATen: [aten._to_copy, aten.sum, aten.squeeze, aten.add, aten.embedding_dense_backward, aten.masked_fill, aten.cat]
            # [Provenance debug handles] triton_red_fused__to_copy_add_cat_embedding_dense_backward_masked_fill_squeeze_sum_3:148
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_add_cat_embedding_dense_backward_masked_fill_squeeze_sum_3.run(tangents_3, where_1, buf8, buf2, buf9, 49152, 384, stream=stream0)
            del tangents_3
            del buf8
            del buf9
            buf12 = empty_strided_cuda((384, 417), (417, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_12, mm_7], Original ATen: [aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:149
            extern_kernels.mm(reinterpret_tensor(buf10, (384, 256), (256, 1), 0), permute_8, out=buf12)
            del permute_8
            buf11 = empty_strided_cuda((256, 417), (417, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_12, permute_6, permute_9], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:150
            extern_kernels.mm(reinterpret_tensor(buf10, (256, 384), (1, 256), 0), view_8, out=buf11)
            del buf10
            buf15 = empty_strided_cuda((384, 424), (424, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_4:151
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_4.run(view_8, buf15, 162816, stream=stream0)
            del view_8
            buf13 = empty_strided_cuda((256, 417), (417, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_28], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_5:152
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_5.run(buf11, buf13, 106752, stream=stream0)
            del buf11
            buf14 = empty_strided_cuda((384, 384), (384, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [convert_element_type_21, eq, unsqueeze_7, avg_1, where_3, full_1, index_put_1, view_14], Original ATen: [aten._to_copy, aten.embedding_dense_backward, aten.masked_fill, aten.view]
            # [Provenance debug handles] triton_poi_fused__to_copy_embedding_dense_backward_masked_fill_view_6:153
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_embedding_dense_backward_masked_fill_view_6.run(where_1, tangents_2, buf4, buf14, 147456, stream=stream0)
            del tangents_2
            del where_1
            buf16 = empty_strided_cuda((384, 424), (424, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_10, ], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:154
            extern_kernels.mm(reinterpret_tensor(buf14, (384, 384), (1, 384), 0), buf15, out=buf16)
            del buf15
            buf17 = empty_strided_cuda((384, 417), (417, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mm_9], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:155
            extern_kernels.mm(buf14, permute_12, out=buf17)
            del buf14
            del permute_12
            buf19 = empty_strided_cuda((1, 384, 384), (147456, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [avg_1, view_13, convert_element_type_29, add_6, view_15, convert_element_type_35, add_7, slice_3, where_4, clamp, unsqueeze, div_1], Original ATen: [aten.masked_fill, aten.view, aten._to_copy, aten.add, aten.slice, aten.clamp, aten.unsqueeze, aten.div]
            # [Provenance debug handles] triton_poi_fused__to_copy_add_clamp_div_masked_fill_slice_unsqueeze_view_7:156
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_clamp_div_masked_fill_slice_unsqueeze_view_7.run(bitwise_not, tangents_1, buf12, buf17, primals_7, buf19, 147456, stream=stream0)
            del bitwise_not
            del buf12
            del buf17
            del primals_7
            del tangents_1
            buf18 = empty_strided_cuda((384, 417), (417, 1), torch.float32)
            # Topologically Sorted Source Nodes: [, convert_element_type_34], Original ATen: [aten.mm, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_mm_8:157
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_mm_8.run(buf16, buf18, 160128, stream=stream0)
            del buf16
            buf20 = empty_strided_cuda((1, 3137, 384), (1204608, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [neg, full_2, _generalized_scatter, _generalized_scatter_1, add_8, full_4, cumsum_indices_2, scatter_add], Original ATen: [aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.unsqueeze, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_9:158
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_9.run(buf20, 1204608, stream=stream0)
            # Topologically Sorted Source Nodes: [neg, full_2, _generalized_scatter, _generalized_scatter_1, add_8, full_4, cumsum_indices_2, scatter_add], Original ATen: [aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.unsqueeze, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_10:159
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_neg_new_zeros_scatter_add_slice_backward_unsqueeze_10.run(constant_pad_nd_1, buf19, buf20, 147840, stream=stream0)
            del buf19
            del constant_pad_nd_1
            buf22 = empty_strided_cuda((1, 3136, 384), (1204224, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [constant_pad_nd_2, convert_element_type_36, rev, cumsum_2], Original ATen: [aten.constant_pad_nd, aten._to_copy, aten.flip, aten.cumsum]
            # [Provenance debug handles] triton_red_fused__to_copy_constant_pad_nd_cumsum_flip_11:160
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_constant_pad_nd_cumsum_flip_11.run(buf20, buf22, 384, 3136, stream=stream0)
            del buf20
            buf23 = empty_strided_cuda((1, 3136, 384), (1204224, 384, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [rev_1, convert_element_type_37, scalar_tensor_5, where_5], Original ATen: [aten.flip, aten._to_copy, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__to_copy_flip_threshold_backward_12:161
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_flip_threshold_backward_12.run(le_1, buf22, buf23, 1204224, stream=stream0)
            del buf22
            del le_1
            buf24 = empty_strided_cuda((384, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [rev_1, convert_element_type_37, scalar_tensor_5, where_5, view_16, permute_14, permute_17], Original ATen: [aten.flip, aten._to_copy, aten.threshold_backward, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:162
            extern_kernels.mm(reinterpret_tensor(buf23, (384, 3136), (1, 384), 0), view_6, out=buf24)
            del view_6
            buf25 = empty_strided_cuda((3136, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [rev_1, convert_element_type_37, scalar_tensor_5, where_5, view_16, mm_11], Original ATen: [aten.flip, aten._to_copy, aten.threshold_backward, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:163
            extern_kernels.mm(reinterpret_tensor(buf23, (3136, 384), (384, 1), 0), permute_16, out=buf25)
            del buf23
            del permute_16
            buf26 = empty_strided_cuda((384, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_42], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_13:164
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_13.run(buf24, buf26, 49152, stream=stream0)
            del buf24
            buf28 = empty_strided_cuda((170586, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_18, mm_13], Original ATen: [aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:165
            extern_kernels.mm(reinterpret_tensor(tangents_4, (170586, 16), (16, 1), 0), permute_20, out=buf28)
            del permute_20
            buf30 = empty_strided_cuda((1, 117, 27, 54, 16), (2733120, 23360, 864, 16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [scalar_tensor_5, view_19, where_6], Original ATen: [aten.threshold_backward, aten.view]
            # [Provenance debug handles] triton_poi_fused_threshold_backward_view_14:166
            stream0 = get_raw_stream(0)
            triton_poi_fused_threshold_backward_view_14.run(le_2, buf28, buf30, 2729376, stream=stream0)
            del le_2
            buf31 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor_5, view_19, where_6, view_20], Original ATen: [aten.threshold_backward, aten.view]
            # [Provenance debug handles] triton_poi_fused_threshold_backward_view_15:167
            stream0 = get_raw_stream(0)
            triton_poi_fused_threshold_backward_view_15.run(buf30, buf31, 2729376, stream=stream0)
            buf32 = empty_strided_cuda((16, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_22, permute_25], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:168
            extern_kernels.mm(reinterpret_tensor(buf31, (16, 170586), (1, 16), 0), view_2, out=buf32)
            del view_2
            buf33 = empty_strided_cuda((170586, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mm_15], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:169
            extern_kernels.mm(buf31, permute_24, out=buf33)
            del permute_24
            buf35 = buf30; del buf30  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor_5, view_21, where_7], Original ATen: [aten.threshold_backward, aten.view]
            # [Provenance debug handles] triton_poi_fused_threshold_backward_view_14:170
            stream0 = get_raw_stream(0)
            triton_poi_fused_threshold_backward_view_14.run(le_3, buf33, buf35, 2729376, stream=stream0)
            del le_3
            buf36 = buf33; del buf33  # reuse
            # Topologically Sorted Source Nodes: [scalar_tensor_5, view_21, where_7, view_22], Original ATen: [aten.threshold_backward, aten.view]
            # [Provenance debug handles] triton_poi_fused_threshold_backward_view_15:171
            stream0 = get_raw_stream(0)
            triton_poi_fused_threshold_backward_view_15.run(buf35, buf36, 2729376, stream=stream0)
            del buf35
            buf37 = empty_strided_cuda((16, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_26, permute_29], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:172
            extern_kernels.mm(reinterpret_tensor(buf36, (16, 170586), (1, 16), 0), view, out=buf37)
            del view
            buf38 = buf31; del buf31  # reuse
            # Topologically Sorted Source Nodes: [mm_17], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:173
            extern_kernels.mm(buf36, permute_28, out=buf38)
            del buf36
            del permute_28
            buf39 = reinterpret_tensor(buf38, (1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [view_23, add_9], Original ATen: [aten.view, aten.add]
            # [Provenance debug handles] triton_poi_fused_add_view_16:174
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_view_16.run(buf39, tangents_4, 2729376, stream=stream0)
            del tangents_4
            buf34 = empty_strided_cuda((16, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_52], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_0:175
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(buf32, buf34, 256, stream=stream0)
            del buf32
            buf40 = empty_strided_cuda((16, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_57], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_0:176
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(buf37, buf40, 256, stream=stream0)
            del buf37
        return (buf40, buf39, buf34, buf29, buf26, reinterpret_tensor(buf25, (1, 3136, 128), (401408, 128, 1), 0), None, None, buf18, buf13, None, buf4, buf2, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_7 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    view = rand_strided((170586, 16), (16, 1), device='cuda:0', dtype=torch.bfloat16)
    view_2 = rand_strided((170586, 16), (16, 1), device='cuda:0', dtype=torch.bfloat16)
    view_4 = rand_strided((170586, 16), (16, 1), device='cuda:0', dtype=torch.bfloat16)
    view_6 = rand_strided((3136, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    constant_pad_nd_1 = rand_strided((1, 385), (385, 1), device='cuda:0', dtype=torch.int64)
    bitwise_not = rand_strided((1, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.bool)
    view_8 = rand_strided((384, 417), (417, 1), device='cuda:0', dtype=torch.bfloat16)
    where_1 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    permute_8 = rand_strided((256, 417), (417, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_12 = rand_strided((384, 417), (417, 1), device='cuda:0', dtype=torch.bfloat16)
    le_1 = rand_strided((1, 3136, 384), (1204224, 384, 1), device='cuda:0', dtype=torch.bool)
    permute_16 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_20 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.bfloat16)
    le_2 = rand_strided((1, 117, 27, 54, 16), (2740608, 23424, 864, 16, 1), device='cuda:0', dtype=torch.bool)
    permute_24 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.bfloat16)
    le_3 = rand_strided((1, 117, 27, 54, 16), (2740608, 23424, 864, 16, 1), device='cuda:0', dtype=torch.bool)
    permute_28 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 384, 417), (160128, 417, 1), device='cuda:0', dtype=torch.float32)
    tangents_2 = rand_strided((1, 384, 384), (147456, 384, 1), device='cuda:0', dtype=torch.float32)
    tangents_3 = rand_strided((1, 384, 384, 128), (18874368, 49152, 128, 1), device='cuda:0', dtype=torch.float32)
    tangents_4 = rand_strided((1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([primals_7, view, view_2, view_4, view_6, constant_pad_nd_1, bitwise_not, view_8, where_1, permute_8, permute_12, le_1, permute_16, permute_20, le_2, permute_24, le_3, permute_28, tangents_1, tangents_2, tangents_3, tangents_4])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
