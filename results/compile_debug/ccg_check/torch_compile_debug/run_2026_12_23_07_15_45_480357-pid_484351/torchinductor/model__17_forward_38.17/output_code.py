# AOT ID: ['17_forward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/nh/cnh7ir67tiqlw2vvuq2acljekiwjhl24lrp4ddozfsvfg2rykf3i.py
# Topologically Sorted Source Nodes: [unbind, unsqueeze, unsqueeze_1, diff_res_idx, unsqueeze_2, unsqueeze_3, diff_token_idx, unsqueeze_6, unsqueeze_7, sub_3, mask_same_chain, mask_same_res, add, clip, d_res, mul, add_1, clip_1, d_token, r_arange, unsqueeze_11, dist_from_bins, abs_1, min_1, unsqueeze_12, dist_from_bins_1, abs_2, min_2], Original ATen: [aten.unbind, aten.unsqueeze, aten.sub, aten.eq, aten.add, aten.clamp, aten.scalar_tensor, aten.where, aten.mul, aten.arange, aten.abs, aten.min]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_2
#   add => add
#   add_1 => add_1
#   clip => clamp_max, clamp_min
#   clip_1 => clamp_max_1, clamp_min_1
#   d_res => full_default, where
#   d_token => where_1
#   diff_res_idx => sub
#   diff_token_idx => sub_1
#   dist_from_bins => sub_5
#   dist_from_bins_1 => sub_6
#   mask_same_chain => eq
#   mask_same_res => eq_1
#   min_1 => min_1
#   min_2 => min_2
#   mul => mul
#   r_arange => iota
#   sub_3 => sub_3
#   unbind => unbind
#   unsqueeze => unsqueeze
#   unsqueeze_1 => unsqueeze_1
#   unsqueeze_11 => unsqueeze_11
#   unsqueeze_12 => unsqueeze_13
#   unsqueeze_2 => unsqueeze_2
#   unsqueeze_3 => unsqueeze_3
#   unsqueeze_6 => unsqueeze_6
#   unsqueeze_7 => unsqueeze_7
# Graph fragment:
#   %primals_2 : Tensor "i64[1, 384, 5][1920, 5, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %where_1 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=where_1]
#   %unbind : [num_users=5] = call_function[target=torch.ops.aten.unbind.int](args = (%primals_2, -1), kwargs = {})
#   %unsqueeze : Tensor "i64[1, 384, 1][1920, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 1, 384][1920, 1920, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, -2), kwargs = {})
#   %sub : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze, %unsqueeze_1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[1, 384, 1][1920, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[1, 1, 384][1920, 1920, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, -2), kwargs = {})
#   %sub_1 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_2, %unsqueeze_3), kwargs = {})
#   %unsqueeze_6 : Tensor "i64[1, 384, 1][1920, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "i64[1, 1, 384][1920, 1920, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, -2), kwargs = {})
#   %sub_3 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_6, %unsqueeze_7), kwargs = {})
#   %eq : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sub_3, 0), kwargs = {})
#   %eq_1 : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sub, 0), kwargs = {})
#   %add : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub, 32), kwargs = {})
#   %clamp_min : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add, 0), kwargs = {})
#   %clamp_max : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min, 64), kwargs = {})
#   %full_default : Tensor "i64[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 65), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq, %clamp_max, %full_default), kwargs = {})
#   %mul : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq, %eq_1), kwargs = {})
#   %add_1 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_1, 32), kwargs = {})
#   %clamp_min_1 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_1, 0), kwargs = {})
#   %clamp_max_1 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_1, 64), kwargs = {})
#   %where_1 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%mul, %clamp_max_1, %full_default), kwargs = {})
#   %iota : Tensor "i64[66][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.iota.default](args = (66,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_11 : Tensor "i64[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where, -1), kwargs = {})
#   %sub_5 : Tensor "i64[1, 384, 384, 66][9732096, 25344, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_11, %iota), kwargs = {})
#   %abs_1 : Tensor "i64[1, 384, 384, 66][9732096, 25344, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_5,), kwargs = {})
#   %min_1 : [num_users=1] = call_function[target=torch.ops.aten.min.dim](args = (%abs_1, -1, True), kwargs = {})
#   %unsqueeze_13 : Tensor "i64[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_1, -1), kwargs = {})
#   %sub_6 : Tensor "i64[1, 384, 384, 66][9732096, 25344, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_13, %iota), kwargs = {})
#   %abs_2 : Tensor "i64[1, 384, 384, 66][9732096, 25344, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_6,), kwargs = {})
#   %min_2 : [num_users=1] = call_function[target=torch.ops.aten.min.dim](args = (%abs_2, -1, True), kwargs = {})
#   return %getitem_6,%where_1,%getitem_8
triton_red_fused_abs_add_arange_clamp_eq_min_mul_scalar_tensor_sub_unbind_unsqueeze_where_0 = async_compile.triton('triton_red_fused_abs_add_arange_clamp_eq_min_mul_scalar_tensor_sub_unbind_unsqueeze_where_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 262144, 'r0_': 128},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i64', 'in_ptr0': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_abs_add_arange_clamp_eq_min_mul_scalar_tensor_sub_unbind_unsqueeze_where_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4718592, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_abs_add_arange_clamp_eq_min_mul_scalar_tensor_sub_unbind_unsqueeze_where_0(in_out_ptr0, in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 147456
    r0_numel = 66
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 384
    tmp0 = tl.load(in_ptr0 + (2 + 5*x1), None, eviction_policy='evict_last')
    x0 = (xindex % 384)
    tmp1 = tl.load(in_ptr0 + (2 + 5*x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (5*x1), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (5*x0), None, eviction_policy='evict_last')
    _tmp19 = tl.full([XBLOCK, R0_BLOCK], 9223372036854775807, tl.int64)
    _tmp19_index = tl.full([XBLOCK, R0_BLOCK], 2147483647, tl.int32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp2 = tmp0 - tmp1
        tmp3 = tl.full([1, 1], 0, tl.int64)
        tmp4 = tmp2 == tmp3
        tmp7 = tmp5 - tmp6
        tmp8 = tl.full([1, 1], 32, tl.int64)
        tmp9 = tmp7 + tmp8
        tmp10 = triton_helpers.maximum(tmp9, tmp3)
        tmp11 = tl.full([1, 1], 64, tl.int64)
        tmp12 = triton_helpers.minimum(tmp10, tmp11)
        tmp13 = tl.full([1, 1], 65, tl.int64)
        tmp14 = tl.where(tmp4, tmp12, tmp13)
        tmp15 = r0_2
        tmp16 = tmp14 - tmp15
        tmp17 = tl_math.abs(tmp16)
        tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
        _tmp19_next, _tmp19_index_next = triton_helpers.minimum_with_index(
            _tmp19, _tmp19_index, tmp18, rindex
        )
        _tmp19 = tl.where(r0_mask, _tmp19_next, _tmp19)
        _tmp19_index = tl.where(r0_mask, _tmp19_index_next, _tmp19_index)
    tmp19_val, tmp19_idx = triton_helpers.min_with_index(_tmp19, _tmp19_index, 1)
    tmp19 = tmp19_idx[:, None]
    tl.store(out_ptr0 + (x3), tmp19, None)
    tmp26 = tl.load(in_ptr0 + (1 + 5*x1), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr0 + (1 + 5*x0), None, eviction_policy='evict_last')
    tmp20 = tmp0 - tmp1
    tmp21 = tl.full([1, 1], 0, tl.int64)
    tmp22 = tmp20 == tmp21
    tmp23 = tmp5 - tmp6
    tmp24 = tmp23 == tmp21
    tmp25 = tmp22 & tmp24
    tmp28 = tmp26 - tmp27
    tmp29 = tl.full([1, 1], 32, tl.int64)
    tmp30 = tmp28 + tmp29
    tmp31 = triton_helpers.maximum(tmp30, tmp21)
    tmp32 = tl.full([1, 1], 64, tl.int64)
    tmp33 = triton_helpers.minimum(tmp31, tmp32)
    tmp34 = tl.full([1, 1], 65, tl.int64)
    tmp35 = tl.where(tmp25, tmp33, tmp34)
    _tmp40 = tl.full([XBLOCK, R0_BLOCK], 9223372036854775807, tl.int64)
    _tmp40_index = tl.full([XBLOCK, R0_BLOCK], 2147483647, tl.int32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp36 = r0_2
        tmp37 = tmp35 - tmp36
        tmp38 = tl_math.abs(tmp37)
        tmp39 = tl.broadcast_to(tmp38, [XBLOCK, R0_BLOCK])
        _tmp40_next, _tmp40_index_next = triton_helpers.minimum_with_index(
            _tmp40, _tmp40_index, tmp39, rindex
        )
        _tmp40 = tl.where(r0_mask, _tmp40_next, _tmp40)
        _tmp40_index = tl.where(r0_mask, _tmp40_index_next, _tmp40_index)
    tmp40_val, tmp40_idx = triton_helpers.min_with_index(_tmp40, _tmp40_index, 1)
    tmp40 = tmp40_idx[:, None]
    tl.store(in_out_ptr0 + (x3), tmp40, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/6s/c6szsdojsyizomb36g3cspcx3nfdswcjufqzrwiyfz4e5mgtywgf.py
# Topologically Sorted Source Nodes: [unbind, unsqueeze_4, unsqueeze_5, diff_sym_id, unsqueeze_8, unsqueeze_9, sub_4, unsqueeze_10, mask_same_entity, squeeze, add_2, clip_2, d_chain, s_arange, unsqueeze_13, dist_from_bins_2, abs_3, min_3], Original ATen: [aten.unbind, aten.unsqueeze, aten.sub, aten.eq, aten.squeeze, aten.add, aten.clamp, aten.scalar_tensor, aten.where, aten.arange, aten.abs, aten.min]
# Source node to ATen node mapping:
#   abs_3 => abs_3
#   add_2 => add_2
#   clip_2 => clamp_max_2, clamp_min_2
#   d_chain => full_default_2, where_2
#   diff_sym_id => sub_2
#   dist_from_bins_2 => sub_7
#   mask_same_entity => eq_2
#   min_3 => min_3
#   s_arange => iota_1
#   squeeze => squeeze
#   sub_4 => sub_4
#   unbind => unbind
#   unsqueeze_10 => unsqueeze_10
#   unsqueeze_13 => unsqueeze_15
#   unsqueeze_4 => unsqueeze_4
#   unsqueeze_5 => unsqueeze_5
#   unsqueeze_8 => unsqueeze_8
#   unsqueeze_9 => unsqueeze_9
# Graph fragment:
#   %primals_2 : Tensor "i64[1, 384, 5][1920, 5, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %unbind : [num_users=5] = call_function[target=torch.ops.aten.unbind.int](args = (%primals_2, -1), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 384, 1][1920, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 384][1920, 1920, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, -2), kwargs = {})
#   %sub_2 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_4, %unsqueeze_5), kwargs = {})
#   %unsqueeze_8 : Tensor "i64[1, 384, 1][1920, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "i64[1, 1, 384][1920, 1920, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, -2), kwargs = {})
#   %sub_4 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_8, %unsqueeze_9), kwargs = {})
#   %unsqueeze_10 : Tensor "i64[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_4, -1), kwargs = {})
#   %eq_2 : Tensor "b8[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.eq.Scalar](args = (%unsqueeze_10, 0), kwargs = {})
#   %squeeze : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%eq_2, -1), kwargs = {})
#   %add_2 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_2, 2), kwargs = {})
#   %clamp_min_2 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_2, 0), kwargs = {})
#   %clamp_max_2 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_2, 4), kwargs = {})
#   %full_default_2 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 5), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%squeeze, %clamp_max_2, %full_default_2), kwargs = {})
#   %iota_1 : Tensor "i64[6][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (6,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_15 : Tensor "i64[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_2, -1), kwargs = {})
#   %sub_7 : Tensor "i64[1, 384, 384, 6][884736, 2304, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_15, %iota_1), kwargs = {})
#   %abs_3 : Tensor "i64[1, 384, 384, 6][884736, 2304, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%sub_7,), kwargs = {})
#   %min_3 : [num_users=1] = call_function[target=torch.ops.aten.min.dim](args = (%abs_3, -1, True), kwargs = {})
#   return %getitem_10
triton_poi_fused_abs_add_arange_clamp_eq_min_scalar_tensor_squeeze_sub_unbind_unsqueeze_where_1 = async_compile.triton('triton_poi_fused_abs_add_arange_clamp_eq_min_scalar_tensor_squeeze_sub_unbind_unsqueeze_where_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_abs_add_arange_clamp_eq_min_scalar_tensor_squeeze_sub_unbind_unsqueeze_where_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2359296}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_arange_clamp_eq_min_scalar_tensor_squeeze_sub_unbind_unsqueeze_where_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 147456
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 384
    x0 = (xindex % 384)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (3 + 5*x1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (3 + 5*x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (4 + 5*x1), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (4 + 5*x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp3 = tl.full([1], 0, tl.int64)
    tmp4 = tmp2 == tmp3
    tmp7 = tmp5 - tmp6
    tmp8 = tl.full([1], 2, tl.int64)
    tmp9 = tmp7 + tmp8
    tmp10 = triton_helpers.maximum(tmp9, tmp3)
    tmp11 = tl.full([1], 4, tl.int64)
    tmp12 = triton_helpers.minimum(tmp10, tmp11)
    tmp13 = tl.full([1], 5, tl.int64)
    tmp14 = tl.where(tmp4, tmp12, tmp13)
    tmp15 = tmp14 - tmp3
    tmp16 = tl_math.abs(tmp15)
    tmp17 = tl.full([1], 1, tl.int64)
    tmp18 = tmp14 - tmp17
    tmp19 = tl_math.abs(tmp18)
    tmp20 = tmp16 < tmp19
    tmp21 = tmp16 == tmp19
    tmp22 = tmp3 < tmp17
    tmp23 = tmp21 & tmp22
    tmp24 = tmp20 | tmp23
    tmp25 = tl.where(tmp24, tmp16, tmp19)
    tmp26 = tl.where(tmp24, tmp3, tmp17)
    tmp27 = tmp14 - tmp8
    tmp28 = tl_math.abs(tmp27)
    tmp29 = tmp25 < tmp28
    tmp30 = tmp25 == tmp28
    tmp31 = tmp26 < tmp8
    tmp32 = tmp30 & tmp31
    tmp33 = tmp29 | tmp32
    tmp34 = tl.where(tmp33, tmp25, tmp28)
    tmp35 = tl.where(tmp33, tmp26, tmp8)
    tmp36 = tl.full([1], 3, tl.int64)
    tmp37 = tmp14 - tmp36
    tmp38 = tl_math.abs(tmp37)
    tmp39 = tmp34 < tmp38
    tmp40 = tmp34 == tmp38
    tmp41 = tmp35 < tmp36
    tmp42 = tmp40 & tmp41
    tmp43 = tmp39 | tmp42
    tmp44 = tl.where(tmp43, tmp34, tmp38)
    tmp45 = tl.where(tmp43, tmp35, tmp36)
    tmp46 = tmp14 - tmp11
    tmp47 = tl_math.abs(tmp46)
    tmp48 = tmp44 < tmp47
    tmp49 = tmp44 == tmp47
    tmp50 = tmp45 < tmp11
    tmp51 = tmp49 & tmp50
    tmp52 = tmp48 | tmp51
    tmp53 = tl.where(tmp52, tmp44, tmp47)
    tmp54 = tl.where(tmp52, tmp45, tmp11)
    tmp55 = tmp14 - tmp13
    tmp56 = tl_math.abs(tmp55)
    tmp57 = tmp53 < tmp56
    tmp58 = tmp53 == tmp56
    tmp59 = tmp54 < tmp13
    tmp60 = tmp58 & tmp59
    tmp61 = tmp57 | tmp60
    tmp62 = tl.where(tmp61, tmp53, tmp56)
    tmp63 = tl.where(tmp61, tmp54, tmp13)
    tl.store(out_ptr0 + (x2), tmp63, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/ap/capbq3i64kzh2rfnpwbleudxqswuzf7egiigmtozzhijwulw7bif.py
# Topologically Sorted Source Nodes: [unbind, unsqueeze_8, unsqueeze_9, sub_4, unsqueeze_10, mask_same_entity, r_arange, s_arange, one_hots, a_rel_pos, one_hots_1, a_rel_token, one_hots_2, a_rel_chain, pack, linear], Original ATen: [aten.unbind, aten.unsqueeze, aten.sub, aten.eq, aten.arange, aten._to_copy, aten.view, aten.cat]
# Source node to ATen node mapping:
#   a_rel_chain => convert_element_type_5
#   a_rel_pos => convert_element_type_1
#   a_rel_token => convert_element_type_3
#   linear => convert_element_type_6
#   mask_same_entity => eq_2
#   one_hots => convert_element_type, eq_3, unsqueeze_12
#   one_hots_1 => convert_element_type_2, eq_4, unsqueeze_14
#   one_hots_2 => convert_element_type_4, eq_5, unsqueeze_16
#   pack => cat, view, view_1, view_3
#   r_arange => iota
#   s_arange => iota_1
#   sub_4 => sub_4
#   unbind => unbind
#   unsqueeze_10 => unsqueeze_10
#   unsqueeze_8 => unsqueeze_8
#   unsqueeze_9 => unsqueeze_9
# Graph fragment:
#   %getitem_6 : Tensor "i64[1, 384, 384, 1][147456, 384, 1, 1]cuda:0" = PlaceHolder[target=getitem_6]
#   %getitem_8 : Tensor "i64[1, 384, 384, 1][147456, 384, 1, 1]cuda:0" = PlaceHolder[target=getitem_8]
#   %primals_2 : Tensor "i64[1, 384, 5][1920, 5, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %getitem_10 : Tensor "i64[1, 384, 384, 1][147456, 384, 1, 1]cuda:0" = PlaceHolder[target=getitem_10]
#   %cat : Tensor "f32[1, 384, 384, 139][20496384, 53376, 139, 1]cuda:0" = PlaceHolder[target=cat]
#   %unbind : [num_users=5] = call_function[target=torch.ops.aten.unbind.int](args = (%primals_2, -1), kwargs = {})
#   %unsqueeze_8 : Tensor "i64[1, 384, 1][1920, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "i64[1, 1, 384][1920, 1920, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, -2), kwargs = {})
#   %sub_4 : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_8, %unsqueeze_9), kwargs = {})
#   %unsqueeze_10 : Tensor "i64[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_4, -1), kwargs = {})
#   %eq_2 : Tensor "b8[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.eq.Scalar](args = (%unsqueeze_10, 0), kwargs = {})
#   %iota : Tensor "i64[66][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.iota.default](args = (66,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %iota_1 : Tensor "i64[6][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (6,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_12 : Tensor "i64[1, 384, 384, 1, 1][147456, 384, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, -1), kwargs = {})
#   %eq_3 : Tensor "b8[1, 384, 384, 1, 66][9732096, 25344, 66, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_12, %iota), kwargs = {})
#   %convert_element_type : Tensor "i64[1, 384, 384, 1, 66][9732096, 25344, 66, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_3, torch.int64), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[1, 384, 384, 1, 66][9732096, 25344, 66, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%convert_element_type, torch.float32), kwargs = {})
#   %unsqueeze_14 : Tensor "i64[1, 384, 384, 1, 1][147456, 384, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, -1), kwargs = {})
#   %eq_4 : Tensor "b8[1, 384, 384, 1, 66][9732096, 25344, 66, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_14, %iota), kwargs = {})
#   %convert_element_type_2 : Tensor "i64[1, 384, 384, 1, 66][9732096, 25344, 66, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_4, torch.int64), kwargs = {})
#   %convert_element_type_3 : Tensor "f32[1, 384, 384, 1, 66][9732096, 25344, 66, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%convert_element_type_2, torch.float32), kwargs = {})
#   %unsqueeze_16 : Tensor "i64[1, 384, 384, 1, 1][147456, 384, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_10, -1), kwargs = {})
#   %eq_5 : Tensor "b8[1, 384, 384, 1, 6][884736, 2304, 6, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_16, %iota_1), kwargs = {})
#   %convert_element_type_4 : Tensor "i64[1, 384, 384, 1, 6][884736, 2304, 6, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_5, torch.int64), kwargs = {})
#   %convert_element_type_5 : Tensor "f32[1, 384, 384, 1, 6][884736, 2304, 6, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%convert_element_type_4, torch.float32), kwargs = {})
#   %view : Tensor "f32[1, 384, 384, 66][9732096, 25344, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_1, [1, 384, 384, -1]), kwargs = {})
#   %view_1 : Tensor "f32[1, 384, 384, 66][9732096, 25344, 66, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_3, [1, 384, 384, -1]), kwargs = {})
#   %view_3 : Tensor "f32[1, 384, 384, 6][884736, 2304, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_5, [1, 384, 384, -1]), kwargs = {})
#   %cat : Tensor "f32[1, 384, 384, 139][20496384, 53376, 139, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view, %view_1, %eq_2, %view_3], 3), kwargs = {})
#   %convert_element_type_6 : Tensor "bf16[1, 384, 384, 139][20496384, 53376, 139, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%cat, torch.bfloat16), kwargs = {})
#   return %cat,%convert_element_type_6
triton_poi_fused__to_copy_arange_cat_eq_sub_unbind_unsqueeze_view_2 = async_compile.triton('triton_poi_fused__to_copy_arange_cat_eq_sub_unbind_unsqueeze_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'in_ptr3': '*i64', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_arange_cat_eq_sub_unbind_unsqueeze_view_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 81985536}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_arange_cat_eq_sub_unbind_unsqueeze_view_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 20496384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 139)
    x4 = xindex // 139
    x2 = xindex // 53376
    x1 = ((xindex // 139) % 384)
    x3 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 66, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x4), tmp4, eviction_policy='evict_last', other=0.0)
    tmp6 = x0
    tmp7 = tmp5 == tmp6
    tmp8 = tmp7.to(tl.int64)
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp4, tmp9, tmp10)
    tmp12 = tmp0 >= tmp3
    tmp13 = tl.full([1], 132, tl.int64)
    tmp14 = tmp0 < tmp13
    tmp15 = tmp12 & tmp14
    tmp16 = tl.load(in_ptr1 + (x4), tmp15, eviction_policy='evict_last', other=0.0)
    tmp17 = (-66) + x0
    tmp18 = tmp16 == tmp17
    tmp19 = tmp18.to(tl.int64)
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp15, tmp20, tmp21)
    tmp23 = tmp0 >= tmp13
    tmp24 = tl.full([1], 133, tl.int64)
    tmp25 = tmp0 < tmp24
    tmp26 = tmp23 & tmp25
    tmp27 = tl.load(in_ptr2 + (3 + 5*x2), tmp26, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.load(in_ptr2 + (3 + 5*x1), tmp26, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp27 - tmp28
    tmp30 = tl.full([1], 0, tl.int64)
    tmp31 = tmp29 == tmp30
    tmp32 = tmp31.to(tl.float32)
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp26, tmp32, tmp33)
    tmp35 = tmp0 >= tmp24
    tmp36 = tl.full([1], 139, tl.int64)
    tmp37 = tmp0 < tmp36
    tmp38 = tl.load(in_ptr3 + (x4), tmp35, eviction_policy='evict_last', other=0.0)
    tmp39 = (-133) + x0
    tmp40 = tmp38 == tmp39
    tmp41 = tmp40.to(tl.int64)
    tmp42 = tmp41.to(tl.float32)
    tmp43 = tl.full(tmp42.shape, 0.0, tmp42.dtype)
    tmp44 = tl.where(tmp35, tmp42, tmp43)
    tmp45 = tl.where(tmp26, tmp34, tmp44)
    tmp46 = tl.where(tmp15, tmp22, tmp45)
    tmp47 = tl.where(tmp4, tmp11, tmp46)
    tmp48 = tmp47.to(tl.float32)
    tl.store(out_ptr1 + (x3), tmp48, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/iv/civtuzjdrz3z6axpx27tujuxfcmcbjy22jfzv5b2kavgldnzo3oy.py
# Topologically Sorted Source Nodes: [linear], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   linear => convert_element_type_7
# Graph fragment:
#   %primals_1 : Tensor "f32[128, 139][139, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %convert_element_type_7 : Tensor "bf16[128, 139][139, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_1, torch.bfloat16), kwargs = {})
#   return %convert_element_type_7
triton_poi_fused__to_copy_3 = async_compile.triton('triton_poi_fused__to_copy_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 142336}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 17792
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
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
        primals_1, primals_2 = args
        args.clear()
        assert_size_stride(primals_1, (128, 139), (139, 1))
        assert_size_stride(primals_2, (1, 384, 5), (1920, 5, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf1 = empty_strided_cuda((1, 384, 384, 1), (147456, 384, 1, 1), torch.int64)
            buf2 = empty_strided_cuda((1, 384, 384), (147456, 384, 1), torch.int64)
            buf4 = reinterpret_tensor(buf2, (1, 384, 384, 1), (147456, 384, 1, 1), 0); del buf2  # reuse
            # Topologically Sorted Source Nodes: [unbind, unsqueeze, unsqueeze_1, diff_res_idx, unsqueeze_2, unsqueeze_3, diff_token_idx, unsqueeze_6, unsqueeze_7, sub_3, mask_same_chain, mask_same_res, add, clip, d_res, mul, add_1, clip_1, d_token, r_arange, unsqueeze_11, dist_from_bins, abs_1, min_1, unsqueeze_12, dist_from_bins_1, abs_2, min_2], Original ATen: [aten.unbind, aten.unsqueeze, aten.sub, aten.eq, aten.add, aten.clamp, aten.scalar_tensor, aten.where, aten.mul, aten.arange, aten.abs, aten.min]
            # [Provenance debug handles] triton_red_fused_abs_add_arange_clamp_eq_min_mul_scalar_tensor_sub_unbind_unsqueeze_where_0:1
            stream0 = get_raw_stream(0)
            triton_red_fused_abs_add_arange_clamp_eq_min_mul_scalar_tensor_sub_unbind_unsqueeze_where_0.run(buf4, primals_2, buf1, 147456, 66, stream=stream0)
            buf5 = empty_strided_cuda((1, 384, 384, 1), (147456, 384, 1, 1), torch.int64)
            # Topologically Sorted Source Nodes: [unbind, unsqueeze_4, unsqueeze_5, diff_sym_id, unsqueeze_8, unsqueeze_9, sub_4, unsqueeze_10, mask_same_entity, squeeze, add_2, clip_2, d_chain, s_arange, unsqueeze_13, dist_from_bins_2, abs_3, min_3], Original ATen: [aten.unbind, aten.unsqueeze, aten.sub, aten.eq, aten.squeeze, aten.add, aten.clamp, aten.scalar_tensor, aten.where, aten.arange, aten.abs, aten.min]
            # [Provenance debug handles] triton_poi_fused_abs_add_arange_clamp_eq_min_scalar_tensor_squeeze_sub_unbind_unsqueeze_where_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_abs_add_arange_clamp_eq_min_scalar_tensor_squeeze_sub_unbind_unsqueeze_where_1.run(primals_2, buf5, 147456, stream=stream0)
            buf7 = empty_strided_cuda((1, 384, 384, 139), (20496384, 53376, 139, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [unbind, unsqueeze_8, unsqueeze_9, sub_4, unsqueeze_10, mask_same_entity, r_arange, s_arange, one_hots, a_rel_pos, one_hots_1, a_rel_token, one_hots_2, a_rel_chain, pack, linear], Original ATen: [aten.unbind, aten.unsqueeze, aten.sub, aten.eq, aten.arange, aten._to_copy, aten.view, aten.cat]
            # [Provenance debug handles] triton_poi_fused__to_copy_arange_cat_eq_sub_unbind_unsqueeze_view_2:3
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_arange_cat_eq_sub_unbind_unsqueeze_view_2.run(buf1, buf4, primals_2, buf5, buf7, 20496384, stream=stream0)
            del buf1
            del buf4
            del buf5
            del primals_2
            buf8 = empty_strided_cuda((128, 139), (139, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [linear], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_3:4
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_3.run(primals_1, buf8, 17792, stream=stream0)
            del primals_1
            buf9 = empty_strided_cuda((147456, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [linear], Original ATen: [aten._to_copy, aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:5
            extern_kernels.mm(reinterpret_tensor(buf7, (147456, 139), (139, 1), 0), reinterpret_tensor(buf8, (139, 128), (1, 139), 0), out=buf9)
            del buf8
        return (reinterpret_tensor(buf9, (1, 384, 384, 128), (18874368, 49152, 128, 1), 0), reinterpret_tensor(buf7, (147456, 139), (139, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((128, 139), (139, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((1, 384, 5), (1920, 5, 1), device='cuda:0', dtype=torch.int64)
    fn = lambda: call([primals_1, primals_2])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
