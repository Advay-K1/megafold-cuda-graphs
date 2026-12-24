# AOT ID: ['120_forward']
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


# kernel path: /tmp/mf_prof_inductor_3844005/vx/cvxe642zstxz26b6ghlueltntseqnqessg3x3t3myrnpkcgftvef.py
# Topologically Sorted Source Nodes: [mask], Original ATen: [aten.gt]
# Source node to ATen node mapping:
#   mask => gt
# Graph fragment:
#   %primals_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %gt : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.gt.Scalar](args = (%primals_1, 0), kwargs = {})
#   return %gt
triton_poi_fused_gt_0 = async_compile.triton('triton_poi_fused_gt_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_gt_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3840}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_gt_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 > tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/dm/cdmrbih6g4djugopyacpa466hxgnbvmf7dhzckelnbtta4kof362.py
# Topologically Sorted Source Nodes: [distogram_atom_coords_indices, distogram_pos, cdist], Original ATen: [aten.unsqueeze, aten.expand, aten.gather, aten._euclidean_dist]
# Source node to ATen node mapping:
#   cdist => cat, cat_1, full_default, mul, pow_1, sum_1
#   distogram_atom_coords_indices => expand, unsqueeze_2
#   distogram_pos => gather
# Graph fragment:
#   %primals_5 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_5]
#   %primals_4 : Tensor "f32[1, 3481, 3][10443, 3, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %unsqueeze_2 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_5, 2), kwargs = {})
#   %expand : Tensor "i64[1, 384, 3][384, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_2, [-1, -1, 3]), kwargs = {})
#   %gather : Tensor "f32[1, 384, 3][1152, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.gather.default](args = (%primals_4, 1, %expand), kwargs = {})
#   %pow_1 : Tensor "f32[1, 384, 3][1152, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%gather, 2), kwargs = {})
#   %sum_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1], True), kwargs = {})
#   %full_default : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 384, 1], 1), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul : Tensor "f32[1, 384, 3][1152, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%gather, -2), kwargs = {})
#   %cat : Tensor "f32[1, 384, 5][1920, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%mul, %sum_1, %full_default], -1), kwargs = {})
#   %cat_1 : Tensor "f32[1, 384, 5][1920, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%gather, %full_default, %sum_1], -1), kwargs = {})
#   return %expand_3,%cat_1
triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_1 = async_compile.triton('triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_1(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1920
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 5)
    x1 = xindex // 5
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 3, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.full([XBLOCK], 3481, tl.int32)
    tmp7 = tmp5 + tmp6
    tmp8 = tmp5 < 0
    tmp9 = tl.where(tmp8, tmp7, tmp5)
    tl.device_assert(((0 <= tl.broadcast_to(tmp9, [XBLOCK])) & (tl.broadcast_to(tmp9, [XBLOCK]) < 3481)) | ~(tmp4 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp9, [XBLOCK]) < 3481")
    tmp11 = tl.load(in_ptr1 + (3*tmp9 + (x0)), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = -2.0
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp4, tmp13, tmp14)
    tmp16 = tmp0 >= tmp3
    tmp17 = tl.full([1], 4, tl.int64)
    tmp18 = tmp0 < tmp17
    tmp19 = tmp16 & tmp18
    tmp20 = tl.load(in_ptr0 + (x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp21 = tl.full([XBLOCK], 3481, tl.int32)
    tmp22 = tmp20 + tmp21
    tmp23 = tmp20 < 0
    tmp24 = tl.where(tmp23, tmp22, tmp20)
    tl.device_assert(((0 <= tl.broadcast_to(tmp24, [XBLOCK])) & (tl.broadcast_to(tmp24, [XBLOCK]) < 3481)) | ~(tmp19 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp24, [XBLOCK]) < 3481")
    tmp26 = tl.load(in_ptr1 + (tl.broadcast_to(3*tmp24, [XBLOCK])), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tmp26 * tmp26
    tmp28 = tl.load(in_ptr1 + (tl.broadcast_to(1 + 3*tmp24, [XBLOCK])), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp28 * tmp28
    tmp30 = tmp27 + tmp29
    tmp31 = tl.load(in_ptr1 + (tl.broadcast_to(2 + 3*tmp24, [XBLOCK])), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp32 = tmp31 * tmp31
    tmp33 = tmp30 + tmp32
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp19, tmp33, tmp34)
    tmp36 = tmp0 >= tmp17
    tmp37 = tl.full([1], 5, tl.int64)
    tmp38 = tmp0 < tmp37
    tmp39 = 1.0
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp36, tmp39, tmp40)
    tmp42 = tl.where(tmp19, tmp35, tmp41)
    tmp43 = tl.where(tmp4, tmp15, tmp42)
    tmp44 = 1.0
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp19, tmp44, tmp45)
    tmp47 = tl.load(in_ptr0 + (x1), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp48 = tl.full([XBLOCK], 3481, tl.int32)
    tmp49 = tmp47 + tmp48
    tmp50 = tmp47 < 0
    tmp51 = tl.where(tmp50, tmp49, tmp47)
    tl.device_assert(((0 <= tl.broadcast_to(tmp51, [XBLOCK])) & (tl.broadcast_to(tmp51, [XBLOCK]) < 3481)) | ~(tmp36 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp51, [XBLOCK]) < 3481")
    tmp53 = tl.load(in_ptr1 + (tl.broadcast_to(3*tmp51, [XBLOCK])), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp54 = tmp53 * tmp53
    tmp55 = tl.load(in_ptr1 + (tl.broadcast_to(1 + 3*tmp51, [XBLOCK])), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp56 = tmp55 * tmp55
    tmp57 = tmp54 + tmp56
    tmp58 = tl.load(in_ptr1 + (tl.broadcast_to(2 + 3*tmp51, [XBLOCK])), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp59 = tmp58 * tmp58
    tmp60 = tmp57 + tmp59
    tmp61 = tl.full(tmp60.shape, 0.0, tmp60.dtype)
    tmp62 = tl.where(tmp36, tmp60, tmp61)
    tmp63 = tl.where(tmp19, tmp46, tmp62)
    tmp64 = tl.where(tmp4, tmp11, tmp63)
    tl.store(out_ptr0 + (x2), tmp43, xmask)
    tl.store(out_ptr1 + (x2), tmp64, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/ai/caih2e6q5a5xezxrvkkm3sb5t5f5bvv7vpqovyg6m3i56ypda6d5.py
# Topologically Sorted Source Nodes: [unsqueeze, unsqueeze_1, pairwise_mask, , cdist, distance, bins, low, high, unsqueeze_2, ge, lt, and__1, one_hot, distogram_labels, unsqueeze_4, unsqueeze_5, and__2, invert, masked_fill_, distogram_labels_1], Original ATen: [aten.unsqueeze, aten.bitwise_and, aten._euclidean_dist, aten.abs, aten.constant_pad_nd, aten.slice, aten.ge, aten.lt, aten._to_copy, aten.argmax, aten.bitwise_not, aten.masked_fill, aten.where]
# Source node to ATen node mapping:
#    => unsqueeze_default
#   and__1 => bitwise_and_1
#   and__2 => bitwise_and_2
#   bins => constant_pad_nd
#   cdist => clamp_min, sqrt
#   distance => abs_1
#   distogram_labels => argmax
#   distogram_labels_1 => where_1
#   ge => ge
#   high => slice_2
#   invert => bitwise_not
#   low => slice_1
#   lt => lt
#   masked_fill_ => full_default_2, where
#   one_hot => convert_element_type_1
#   pairwise_mask => bitwise_and
#   unsqueeze => unsqueeze
#   unsqueeze_1 => unsqueeze_1
#   unsqueeze_2 => unsqueeze_3
#   unsqueeze_4 => unsqueeze_5
#   unsqueeze_5 => unsqueeze_6
# Graph fragment:
#   %mm_default : Tensor "f32[384, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %primals_7 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_7]
#   %gt : Tensor "b8[1, 384][384, 1]cuda:0" = PlaceHolder[target=gt]
#   %primals_6 : Tensor "b8[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_6]
#   %argmax : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=argmax]
#   %unsqueeze : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%gt, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[1, 1, 384][384, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%gt, -2), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%unsqueeze, %unsqueeze_1), kwargs = {})
#   %unsqueeze_default : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mm_default, 0), kwargs = {})
#   %clamp_min : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_default, 0), kwargs = {})
#   %sqrt : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min,), kwargs = {})
#   %abs_1 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sqrt,), kwargs = {})
#   %constant_pad_nd : Tensor "f32[65][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_7, [0, 1], inf), kwargs = {})
#   %slice_1 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 0, 0, -1), kwargs = {})
#   %slice_2 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 0, 1, 9223372036854775807), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%abs_1, -1), kwargs = {})
#   %ge : Tensor "b8[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%unsqueeze_3, %slice_1), kwargs = {})
#   %lt : Tensor "b8[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%unsqueeze_3, %slice_2), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge, %lt), kwargs = {})
#   %convert_element_type_1 : Tensor "i64[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%bitwise_and_1, torch.int64), kwargs = {})
#   %argmax : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.argmax.default](args = (%convert_element_type_1, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_6, -1), kwargs = {})
#   %unsqueeze_6 : Tensor "b8[1, 1, 384][384, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_6, -2), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%unsqueeze_5, %unsqueeze_6), kwargs = {})
#   %bitwise_not : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%bitwise_and_2,), kwargs = {})
#   %full_default_2 : Tensor "i64[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], -1), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default_2, %argmax), kwargs = {})
#   %where_1 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and, %where, %full_default_2), kwargs = {})
#   return %argmax,%where_1
triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_bitwise_not_constant_pad_nd_ge_lt_masked_fill_slice_unsqueeze_where_2 = async_compile.triton('triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_bitwise_not_constant_pad_nd_ge_lt_masked_fill_slice_unsqueeze_where_2', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*i64', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*i1', 'in_ptr3': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_bitwise_not_constant_pad_nd_ge_lt_masked_fill_slice_unsqueeze_where_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2949888, 'r0_': 512}}
)
@triton.jit
def triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_bitwise_not_constant_pad_nd_ge_lt_masked_fill_slice_unsqueeze_where_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 147456
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    x0 = xindex
    r0_1 = r0_index
    x3 = xindex // 384
    x2 = (xindex % 384)
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp20 = tl.load(in_ptr2 + (x2), None, eviction_policy='evict_last').to(tl.int1)
    tmp22 = tl.load(in_ptr3 + (x3), None, eviction_policy='evict_last').to(tl.int1)
    tmp23 = tl.load(in_ptr3 + (x2), None, eviction_policy='evict_last').to(tl.int1)
    tmp1 = 0.0
    tmp2 = triton_helpers.maximum(tmp0, tmp1)
    tmp3 = tl.sqrt_rn(tmp2)
    tmp4 = tl_math.abs(tmp3)
    tmp5 = r0_1
    tmp6 = tl.full([1, 1], 64, tl.int64)
    tmp7 = tmp5 < tmp6
    tmp8 = tl.load(in_ptr1 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), tmp7, eviction_policy='evict_last', other=float("inf"))
    tmp9 = tmp4 >= tmp8
    tmp10 = 1 + r0_1
    tmp11 = tmp10 < tmp6
    tmp12 = tl.load(in_ptr1 + (tl.broadcast_to(1 + r0_1, [XBLOCK, R0_BLOCK])), tmp11, eviction_policy='evict_last', other=float("inf"))
    tmp13 = tmp4 < tmp12
    tmp14 = tmp9 & tmp13
    tmp15 = tmp14.to(tl.int64)
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.broadcast_to(rindex, tmp16.shape)
    tmp17_val, tmp17_idx = triton_helpers.max_with_index(tmp16, tmp18, 1)
    tmp17 = tmp17_idx[:, None]
    tmp21 = tmp19 & tmp20
    tmp24 = tmp22 & tmp23
    tmp25 = tmp24 == 0
    tmp26 = tl.full([1, 1], -1, tl.int64)
    tmp27 = tl.where(tmp25, tmp26, tmp17)
    tmp28 = tl.where(tmp21, tmp27, tmp26)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp28, None)
    tmp17 = tmp17.to(tl.int64)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/c4/cc4lckcw4gve7clfwwjmxx7emqtns2t3nsc3pyflhvqo3mwporkh.py
# Topologically Sorted Source Nodes: [distogram_loss_1, ], Original ATen: [aten._log_softmax, prims.prepare_softmax_online]
# Source node to ATen node mapping:
#    => prepare_softmax_online_default
#   distogram_loss_1 => clone, log
# Graph fragment:
#   %primals_3 : Tensor "f32[1, 64, 384, 384][64, 1, 24576, 64]cuda:0" = PlaceHolder[target=primals_3]
#   %getitem_1 : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %clone : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%primals_3,), kwargs = {memory_format: torch.contiguous_format})
#   %prepare_softmax_online_default : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%clone, 1), kwargs = {})
#   %log : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.log.default](args = (%getitem_1,), kwargs = {})
#   return %getitem,%getitem_1,%log
triton_per_fused__log_softmax_prepare_softmax_online_3 = async_compile.triton('triton_per_fused__log_softmax_prepare_softmax_online_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 262144, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__log_softmax_prepare_softmax_online_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2359296, 'r0_': 37748736}}
)
@triton.jit
def triton_per_fused__log_softmax_prepare_softmax_online_3(in_out_ptr0, in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 147456
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 64*x0), None)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = triton_helpers.max2(tmp3, 1)[:, None].to(tl.float32)
    tmp6 = tmp1 - tmp5
    tmp7 = libdevice.exp(tmp6)
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp11 = tl_math.log(tmp10)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp11, None)
    tl.store(out_ptr0 + (x0), tmp5, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/kt/cktmka7fn2lwdnnloizpr35ddaj357637do2h5bds6fd25uzlyt5.py
# Topologically Sorted Source Nodes: [distogram_loss_1, ], Original ATen: [aten._log_softmax, aten.sub, aten.nll_loss2d_forward]
# Source node to ATen node mapping:
#    => sub_tensor
#   distogram_loss_1 => clone, full_default_4, full_default_5, gather_1, ne, neg, squeeze, sub_1, sum_4, sum_5, unsqueeze_7, where_2, where_3
# Graph fragment:
#   %where_1 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=where_1]
#   %primals_3 : Tensor "f32[1, 64, 384, 384][64, 1, 24576, 64]cuda:0" = PlaceHolder[target=primals_3]
#   %getitem : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0" = PlaceHolder[target=getitem]
#   %log : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0" = PlaceHolder[target=log]
#   %clone : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%primals_3,), kwargs = {memory_format: torch.contiguous_format})
#   %sub_tensor : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem), kwargs = {})
#   %sub_1 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_tensor, %log), kwargs = {})
#   %ne : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.ne.Scalar](args = (%where_1, -1), kwargs = {})
#   %full_default_4 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne, %where_1, %full_default_4), kwargs = {})
#   %unsqueeze_7 : Tensor "i64[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_2, 1), kwargs = {})
#   %gather_1 : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%sub_1, 1, %unsqueeze_7), kwargs = {})
#   %squeeze : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%gather_1, 1), kwargs = {})
#   %neg : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%squeeze,), kwargs = {})
#   %full_default_5 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_3 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne, %neg, %full_default_5), kwargs = {})
#   %sum_4 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.default](args = (%ne,), kwargs = {})
#   %sum_5 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.default](args = (%where_3,), kwargs = {})
#   return %buf10,%buf14
triton_red_fused__log_softmax_nll_loss2d_forward_sub_4 = async_compile.triton('triton_red_fused__log_softmax_nll_loss2d_forward_sub_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 32, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*i64', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__log_softmax_nll_loss2d_forward_sub_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__log_softmax_nll_loss2d_forward_sub_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 18
    r0_numel = 8192
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp5 = tl.full([XBLOCK, R0_BLOCK], 0, tl.int64)
    _tmp23 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 8192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp15 = tl.load(in_ptr2 + (r0_1 + 8192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp17 = tl.load(in_ptr3 + (r0_1 + 8192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], -1, tl.int64)
        tmp2 = tmp0 != tmp1
        tmp3 = tmp2.to(tl.int64)
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp6 = _tmp5 + tmp4
        _tmp5 = tl.where(r0_mask & xmask, tmp6, _tmp5)
        tmp7 = tl.full([1, 1], 0, tl.int64)
        tmp8 = tl.where(tmp2, tmp0, tmp7)
        tmp9 = tl.full([1, 1], 64, tl.int32)
        tmp10 = tmp8 + tmp9
        tmp11 = tmp8 < 0
        tmp12 = tl.where(tmp11, tmp10, tmp8)
        tl.device_assert(((0 <= tmp12) & (tmp12 < 64)) | ~(r0_mask & xmask), "index out of bounds: 0 <= tmp12 < 64")
        tmp14 = tl.load(in_ptr1 + (tmp12 + 64*r0_1 + 524288*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp16 = tmp14 - tmp15
        tmp18 = tmp16 - tmp17
        tmp19 = -tmp18
        tmp20 = 0.0
        tmp21 = tl.where(tmp2, tmp19, tmp20)
        tmp22 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
        tmp24 = _tmp23 + tmp22
        _tmp23 = tl.where(r0_mask & xmask, tmp24, _tmp23)
    tmp5 = tl.sum(_tmp5, 1)[:, None]
    tmp23 = tl.sum(_tmp23, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp5, xmask)
    tl.store(out_ptr1 + (x0), tmp23, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/ui/cuinpqkjqty5kjlkts2rqtguxvacycfinnz4mmkkr353jyqkmy5q.py
# Topologically Sorted Source Nodes: [distogram_loss_1, ], Original ATen: [aten._log_softmax, aten.sub, aten.nll_loss2d_forward]
# Source node to ATen node mapping:
#    => sub_tensor
#   distogram_loss_1 => clone, convert_element_type_2, div, full_default_4, full_default_5, gather_1, ne, neg, squeeze, sub_1, sum_4, sum_5, unsqueeze_7, where_2, where_3
# Graph fragment:
#   %buf14 : Tensor "f32[18][1]cuda:0" = PlaceHolder[target=buf14]
#   %buf10 : Tensor "i64[18][1]cuda:0" = PlaceHolder[target=buf10]
#   %sum_4 : Tensor "i64[][]cuda:0" = PlaceHolder[target=sum_4]
#   %sum_5 : Tensor "f32[][]cuda:0" = PlaceHolder[target=sum_5]
#   %convert_element_type_2 : Tensor "f32[][]cuda:0" = PlaceHolder[target=convert_element_type_2]
#   %clone : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%primals_3,), kwargs = {memory_format: torch.contiguous_format})
#   %sub_tensor : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem), kwargs = {})
#   %sub_1 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_tensor, %log), kwargs = {})
#   %ne : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.ne.Scalar](args = (%where_1, -1), kwargs = {})
#   %full_default_4 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne, %where_1, %full_default_4), kwargs = {})
#   %unsqueeze_7 : Tensor "i64[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_2, 1), kwargs = {})
#   %gather_1 : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%sub_1, 1, %unsqueeze_7), kwargs = {})
#   %squeeze : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%gather_1, 1), kwargs = {})
#   %neg : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%squeeze,), kwargs = {})
#   %full_default_5 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_3 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne, %neg, %full_default_5), kwargs = {})
#   %sum_4 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.default](args = (%ne,), kwargs = {})
#   %convert_element_type_2 : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sum_4, torch.float32), kwargs = {})
#   %sum_5 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.default](args = (%where_3,), kwargs = {})
#   %div : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_5, %convert_element_type_2), kwargs = {})
#   return %sum_5,%sum_4,%convert_element_type_2,%div
triton_per_fused__log_softmax_nll_loss2d_forward_sub_5 = async_compile.triton('triton_per_fused__log_softmax_nll_loss2d_forward_sub_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'out_ptr1': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__log_softmax_nll_loss2d_forward_sub_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 216}}
)
@triton.jit
def triton_per_fused__log_softmax_nll_loss2d_forward_sub_5(in_out_ptr0, in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 18
    R0_BLOCK: tl.constexpr = 32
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
    tmp5 = tl.load(in_ptr1 + (r0_0), r0_mask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.int64)
    tmp10 = tmp9.to(tl.float32)
    tmp11 = (tmp4 / tmp10)
    tl.store(out_ptr1 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp10, None)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp11, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/yv/cyvnomlsquh76vweql5zlmabve5fryojuejowhgr3vfcsjn4otfi.py
# Topologically Sorted Source Nodes: [distogram_loss], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   distogram_loss => convert_element_type
# Graph fragment:
#   %primals_2 : Tensor "f32[][]cuda:0" = PlaceHolder[target=primals_2]
#   %convert_element_type : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_2, torch.int64), kwargs = {})
#   return %convert_element_type
triton_poi_fused__to_copy_6 = async_compile.triton('triton_poi_fused__to_copy_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*i64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tmp1.to(tl.int64)
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp2, None)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7 = args
        args.clear()
        assert_size_stride(primals_1, (1, 384), (384, 1))
        assert_size_stride(primals_2, (), ())
        assert_size_stride(primals_3, (1, 64, 384, 384), (64, 1, 24576, 64))
        assert_size_stride(primals_4, (1, 3481, 3), (10443, 3, 1))
        assert_size_stride(primals_5, (1, 384), (384, 1))
        assert_size_stride(primals_6, (1, 384), (384, 1))
        assert_size_stride(primals_7, (64, ), (1, ))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 384), (384, 1), torch.bool)
            # Topologically Sorted Source Nodes: [mask], Original ATen: [aten.gt]
            # [Provenance debug handles] triton_poi_fused_gt_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_gt_0.run(primals_1, buf0, 384, stream=stream0)
            del primals_1
            buf1 = empty_strided_cuda((1, 384, 5), (1920, 5, 1), torch.float32)
            buf2 = empty_strided_cuda((1, 384, 5), (1920, 5, 1), torch.float32)
            # Topologically Sorted Source Nodes: [distogram_atom_coords_indices, distogram_pos, cdist], Original ATen: [aten.unsqueeze, aten.expand, aten.gather, aten._euclidean_dist]
            # [Provenance debug handles] triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_1.run(primals_5, primals_4, buf1, buf2, 1920, stream=stream0)
            del primals_4
            del primals_5
            buf3 = empty_strided_cuda((384, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [distogram_atom_coords_indices, distogram_pos, cdist, ], Original ATen: [aten.unsqueeze, aten.expand, aten.gather, aten._euclidean_dist]
            # [Provenance debug handles] extern_kernels.mm:3
            extern_kernels.mm(reinterpret_tensor(buf1, (384, 5), (5, 1), 0), reinterpret_tensor(buf2, (5, 384), (1, 5), 0), out=buf3)
            del buf1
            del buf2
            buf4 = empty_strided_cuda((1, 384, 384), (147456, 384, 1), torch.int64)
            buf5 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [unsqueeze, unsqueeze_1, pairwise_mask, , cdist, distance, bins, low, high, unsqueeze_2, ge, lt, and__1, one_hot, distogram_labels, unsqueeze_4, unsqueeze_5, and__2, invert, masked_fill_, distogram_labels_1], Original ATen: [aten.unsqueeze, aten.bitwise_and, aten._euclidean_dist, aten.abs, aten.constant_pad_nd, aten.slice, aten.ge, aten.lt, aten._to_copy, aten.argmax, aten.bitwise_not, aten.masked_fill, aten.where]
            # [Provenance debug handles] triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_bitwise_not_constant_pad_nd_ge_lt_masked_fill_slice_unsqueeze_where_2:4
            stream0 = get_raw_stream(0)
            triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_bitwise_not_constant_pad_nd_ge_lt_masked_fill_slice_unsqueeze_where_2.run(buf5, buf3, primals_7, buf0, primals_6, 147456, 64, stream=stream0)
            del primals_6
            del primals_7
            buf6 = reinterpret_tensor(buf3, (1, 1, 384, 384), (147456, 147456, 384, 1), 0); del buf3  # reuse
            buf7 = empty_strided_cuda((1, 1, 384, 384), (147456, 147456, 384, 1), torch.float32)
            buf8 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [distogram_loss_1, ], Original ATen: [aten._log_softmax, prims.prepare_softmax_online]
            # [Provenance debug handles] triton_per_fused__log_softmax_prepare_softmax_online_3:5
            stream0 = get_raw_stream(0)
            triton_per_fused__log_softmax_prepare_softmax_online_3.run(buf8, primals_3, buf6, 147456, 64, stream=stream0)
            buf10 = empty_strided_cuda((18, ), (1, ), torch.int64)
            buf14 = empty_strided_cuda((18, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [distogram_loss_1, ], Original ATen: [aten._log_softmax, aten.sub, aten.nll_loss2d_forward]
            # [Provenance debug handles] triton_red_fused__log_softmax_nll_loss2d_forward_sub_4:6
            stream0 = get_raw_stream(0)
            triton_red_fused__log_softmax_nll_loss2d_forward_sub_4.run(buf5, primals_3, buf6, buf8, buf10, buf14, 18, 8192, stream=stream0)
            buf15 = empty_strided_cuda((), (), torch.float32)
            buf12 = empty_strided_cuda((), (), torch.float32)
            buf16 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [distogram_loss_1, ], Original ATen: [aten._log_softmax, aten.sub, aten.nll_loss2d_forward]
            # [Provenance debug handles] triton_per_fused__log_softmax_nll_loss2d_forward_sub_5:7
            stream0 = get_raw_stream(0)
            triton_per_fused__log_softmax_nll_loss2d_forward_sub_5.run(buf16, buf14, buf10, buf12, 1, 18, stream=stream0)
            del buf10
            del buf14
            buf17 = empty_strided_cuda((), (), torch.int64)
            # Topologically Sorted Source Nodes: [distogram_loss], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_6:8
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_6.run(primals_2, buf17, 1, stream=stream0)
            del primals_2
        return (buf16, buf17, buf0, primals_3, buf6, buf8, buf12, reinterpret_tensor(buf5, (1, 1, 384, 384), (147456, 147456, 384, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((), (), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 64, 384, 384), (64, 1, 24576, 64), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((1, 3481, 3), (10443, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    primals_6 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.bool)
    primals_7 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
