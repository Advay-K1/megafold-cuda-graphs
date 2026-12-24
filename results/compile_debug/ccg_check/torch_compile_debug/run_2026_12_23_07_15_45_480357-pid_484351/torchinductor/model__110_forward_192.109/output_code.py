# AOT ID: ['110_forward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/w3/cw36qycr7ezky6f3n6vazg3sqajheegi6pczlgkzrwsp3vcqmde6.py
# Topologically Sorted Source Nodes: [molecule_atom_indices, pred_molecule_pos, cdist], Original ATen: [aten.unsqueeze, aten.expand, aten.gather, aten._euclidean_dist]
# Source node to ATen node mapping:
#   cdist => cat, cat_1, full_default, mul, pow_1, sum_1
#   molecule_atom_indices => expand, unsqueeze_2
#   pred_molecule_pos => gather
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
triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_0 = async_compile.triton('triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_0', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_0(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /tmp/mf_prof_inductor_3841183/oo/coozgtqqzq7heuz5osi4mzqyfssjsslp2vqrmx5bupwvoae3q6gc.py
# Topologically Sorted Source Nodes: [, cdist, distance, bins, low, high, unsqueeze, ge, lt, and_, one_hot, dist_bin_indices], Original ATen: [aten._euclidean_dist, aten.abs, aten.constant_pad_nd, aten.slice, aten.unsqueeze, aten.ge, aten.lt, aten.bitwise_and, aten._to_copy, aten.argmax]
# Source node to ATen node mapping:
#    => unsqueeze_default
#   and_ => bitwise_and
#   bins => constant_pad_nd
#   cdist => clamp_min, sqrt
#   dist_bin_indices => argmax
#   distance => abs_1
#   ge => ge
#   high => slice_2
#   low => slice_1
#   lt => lt
#   one_hot => convert_element_type
#   unsqueeze => unsqueeze_3
# Graph fragment:
#   %mm_default : Tensor "f32[384, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %primals_6 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=primals_6]
#   %unsqueeze_default : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mm_default, 0), kwargs = {})
#   %clamp_min : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_default, 0), kwargs = {})
#   %sqrt : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min,), kwargs = {})
#   %abs_1 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sqrt,), kwargs = {})
#   %constant_pad_nd : Tensor "f32[17][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_6, [0, 1], inf), kwargs = {})
#   %slice_1 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 0, 0, -1), kwargs = {})
#   %slice_2 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 0, 1, 9223372036854775807), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%abs_1, -1), kwargs = {})
#   %ge : Tensor "b8[1, 384, 384, 16][2359296, 6144, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%unsqueeze_3, %slice_1), kwargs = {})
#   %lt : Tensor "b8[1, 384, 384, 16][2359296, 6144, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%unsqueeze_3, %slice_2), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 384, 384, 16][2359296, 6144, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge, %lt), kwargs = {})
#   %convert_element_type : Tensor "i64[1, 384, 384, 16][2359296, 6144, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%bitwise_and, torch.int64), kwargs = {})
#   %argmax : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.argmax.default](args = (%convert_element_type, -1), kwargs = {})
#   return %argmax
triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_constant_pad_nd_ge_lt_slice_unsqueeze_1 = async_compile.triton('triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_constant_pad_nd_ge_lt_slice_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 262144, 'r0_': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*i64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_constant_pad_nd_ge_lt_slice_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2949120, 'r0_': 128}}
)
@triton.jit
def triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_constant_pad_nd_ge_lt_slice_unsqueeze_1(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 147456
    r0_numel = 16
    R0_BLOCK: tl.constexpr = 16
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
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = 0.0
    tmp2 = triton_helpers.maximum(tmp0, tmp1)
    tmp3 = tl.sqrt_rn(tmp2)
    tmp4 = tl_math.abs(tmp3)
    tmp5 = r0_1
    tmp6 = tl.full([1, 1], 16, tl.int64)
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
    tmp17 = tmp17.to(tl.int64)
    tl.store(out_ptr0 + (x0), tmp17, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/gi/cgiygcatblwpy4ewjtfyfrl6uuhj2xuelzzkliiefr35q5iia37q.py
# Topologically Sorted Source Nodes: [linear, chunk, getitem_2, getitem_3, out, pairwise_repr, embedding, pairwise_repr_1], Original ATen: [aten._unsafe_view, aten.split, aten.unsqueeze, aten.add, aten.embedding]
# Source node to ATen node mapping:
#   chunk => split
#   embedding => embedding
#   getitem_2 => unsqueeze
#   getitem_3 => unsqueeze_1
#   linear => view_1
#   out => add
#   pairwise_repr => add_1
#   pairwise_repr_1 => add_2
# Graph fragment:
#   %primals_3 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %mm : Tensor "f32[384, 256][256, 1]cuda:0" = PlaceHolder[target=mm]
#   %argmax : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=argmax]
#   %primals_7 : Tensor "f32[16, 128][128, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %view_1 : Tensor "f32[1, 384, 256][98304, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 384, 256]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_1, 128, -1), kwargs = {})
#   %unsqueeze : Tensor "f32[1, 384, 1, 128][98304, 256, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 2), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[1, 1, 384, 128][98304, 98304, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %add : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze, %unsqueeze_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_3, %add), kwargs = {})
#   %embedding : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_7, %argmax), kwargs = {})
#   %add_2 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1, %embedding), kwargs = {})
#   return %add_2
triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_2 = async_compile.triton('triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18874368
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x3 = xindex
    x0 = (xindex % 128)
    x2 = xindex // 49152
    x1 = ((xindex // 128) % 384)
    x4 = xindex // 128
    tmp0 = tl.load(in_ptr0 + (x3), None)
    tmp1 = tl.load(in_ptr1 + (x0 + 256*x2), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (128 + x0 + 256*x1), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x4), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp6 = tl.full([XBLOCK], 16, tl.int32)
    tmp7 = tmp5 + tmp6
    tmp8 = tmp5 < 0
    tmp9 = tl.where(tmp8, tmp7, tmp5)
    tl.device_assert((0 <= tmp9) & (tmp9 < 16), "index out of bounds: 0 <= tmp9 < 16")
    tmp11 = tl.load(in_ptr3 + (x0 + 128*tmp9), None)
    tmp12 = tmp4 + tmp11
    tl.store(out_ptr0 + (x3), tmp12, None)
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
        assert_size_stride(primals_1, (256, 417), (417, 1))
        assert_size_stride(primals_2, (1, 384, 417), (160128, 417, 1))
        assert_size_stride(primals_3, (1, 384, 384, 128), (18874368, 49152, 128, 1))
        assert_size_stride(primals_4, (1, 3481, 3), (10443, 3, 1))
        assert_size_stride(primals_5, (1, 384), (384, 1))
        assert_size_stride(primals_6, (16, ), (1, ))
        assert_size_stride(primals_7, (16, 128), (128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((384, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:1
            extern_kernels.mm(reinterpret_tensor(primals_2, (384, 417), (417, 1), 0), reinterpret_tensor(primals_1, (417, 256), (1, 417), 0), out=buf0)
            del primals_1
            buf1 = empty_strided_cuda((1, 384, 5), (1920, 5, 1), torch.float32)
            buf2 = empty_strided_cuda((1, 384, 5), (1920, 5, 1), torch.float32)
            # Topologically Sorted Source Nodes: [molecule_atom_indices, pred_molecule_pos, cdist], Original ATen: [aten.unsqueeze, aten.expand, aten.gather, aten._euclidean_dist]
            # [Provenance debug handles] triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_0:2
            stream0 = get_raw_stream(0)
            triton_poi_fused__euclidean_dist_expand_gather_unsqueeze_0.run(primals_5, primals_4, buf1, buf2, 1920, stream=stream0)
            del primals_4
            del primals_5
            buf3 = empty_strided_cuda((384, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [molecule_atom_indices, pred_molecule_pos, cdist, ], Original ATen: [aten.unsqueeze, aten.expand, aten.gather, aten._euclidean_dist]
            # [Provenance debug handles] extern_kernels.mm:3
            extern_kernels.mm(reinterpret_tensor(buf1, (384, 5), (5, 1), 0), reinterpret_tensor(buf2, (5, 384), (1, 5), 0), out=buf3)
            del buf1
            del buf2
            buf4 = empty_strided_cuda((1, 384, 384), (147456, 384, 1), torch.int64)
            # Topologically Sorted Source Nodes: [, cdist, distance, bins, low, high, unsqueeze, ge, lt, and_, one_hot, dist_bin_indices], Original ATen: [aten._euclidean_dist, aten.abs, aten.constant_pad_nd, aten.slice, aten.unsqueeze, aten.ge, aten.lt, aten.bitwise_and, aten._to_copy, aten.argmax]
            # [Provenance debug handles] triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_constant_pad_nd_ge_lt_slice_unsqueeze_1:4
            stream0 = get_raw_stream(0)
            triton_per_fused__euclidean_dist__to_copy_abs_argmax_bitwise_and_constant_pad_nd_ge_lt_slice_unsqueeze_1.run(buf3, primals_6, buf4, 147456, 16, stream=stream0)
            del buf3
            del primals_6
            buf5 = empty_strided_cuda((1, 384, 384, 128), (18874368, 49152, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, chunk, getitem_2, getitem_3, out, pairwise_repr, embedding, pairwise_repr_1], Original ATen: [aten._unsafe_view, aten.split, aten.unsqueeze, aten.add, aten.embedding]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_2:5
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_2.run(primals_3, buf0, buf4, primals_7, buf5, 18874368, stream=stream0)
            del buf0
            del primals_3
            del primals_7
        return (buf5, reinterpret_tensor(primals_2, (384, 417), (417, 1), 0), buf4, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((256, 417), (417, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((1, 384, 417), (160128, 417, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 384, 384, 128), (18874368, 49152, 128, 1), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((1, 3481, 3), (10443, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    primals_6 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((16, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
