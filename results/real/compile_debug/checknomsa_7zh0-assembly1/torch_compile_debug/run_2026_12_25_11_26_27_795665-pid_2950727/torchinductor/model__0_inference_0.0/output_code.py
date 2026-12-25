# AOT ID: ['0_inference']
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


# kernel path: /tmp/mf_real_inductor_3857048/jb/cjbbspn6t56qxp7fycqdwj47oui3an57djrzpffnbgef4a2a4oc6.py
# Topologically Sorted Source Nodes: [valid_molecule_atom_mask, invert, molecule_atom_lens, total_atoms, valid_atom_indices_for_frame, ge_3, all_1, and__2, valid_atom_indices_for_frame_1, and__1, valid_distogram_mask, invert_2, distogram_atom_indices, and_, valid_molecule_atom_mask_1, invert_1, molecule_atom_indices], Original ATen: [aten.ge, aten.bitwise_not, aten.masked_fill, aten.sum, aten._to_copy, aten.all, aten.bitwise_and]
# Source node to ATen node mapping:
#   all_1 => any_1, logical_not, logical_not_1
#   and_ => bitwise_and
#   and__1 => bitwise_and_1
#   and__2 => bitwise_and_2
#   distogram_atom_indices => full_default_2, where_2
#   ge_3 => ge_3
#   invert => bitwise_not
#   invert_1 => bitwise_not_1
#   invert_2 => bitwise_not_2
#   molecule_atom_indices => full_default_1, where_1
#   molecule_atom_lens => full_default, where
#   total_atoms => sum_1
#   valid_atom_indices_for_frame => full_default_3
#   valid_atom_indices_for_frame_1 => bitwise_and_3
#   valid_distogram_mask => ge_2
#   valid_molecule_atom_mask => ge
#   valid_molecule_atom_mask_1 => ge_1
# Graph fragment:
#   %arg0_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg3_1 : Tensor "i64[1, 384, 3][1152, 3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg2_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %ge_2 : Tensor "b8[1, 384][384, 1]cuda:0" = PlaceHolder[target=ge_2]
#   %arg1_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %ge_1 : Tensor "b8[1, 384][384, 1]cuda:0" = PlaceHolder[target=ge_1]
#   %where : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=where]
#   %ge : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.ge.Scalar](args = (%arg0_1, 0), kwargs = {})
#   %bitwise_not : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%ge,), kwargs = {})
#   %full_default : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %arg0_1), kwargs = {})
#   %sum_1 : Tensor "i64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%where, [-1]), kwargs = {})
#   %full_default_3 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 384], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %ge_3 : Tensor "b8[1, 384, 3][1152, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%arg3_1, 0), kwargs = {})
#   %logical_not : Tensor "b8[1, 384, 3][1152, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%ge_3,), kwargs = {})
#   %any_1 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not, -1), kwargs = {})
#   %logical_not_1 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %bitwise_and_2 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default_3, %logical_not_1), kwargs = {})
#   %bitwise_and_3 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %ge), kwargs = {})
#   %bitwise_and_1 : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Scalar](args = (%ge, 0), kwargs = {})
#   %ge_2 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.ge.Tensor](args = (%arg2_1, %bitwise_and_1), kwargs = {})
#   %bitwise_not_2 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%ge_2,), kwargs = {})
#   %full_default_2 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not_2, %full_default_2, %arg2_1), kwargs = {})
#   %bitwise_and : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Scalar](args = (%ge, 0), kwargs = {})
#   %ge_1 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.ge.Tensor](args = (%arg1_1, %bitwise_and), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%ge_1,), kwargs = {})
#   %full_default_1 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not_1, %full_default_1, %arg1_1), kwargs = {})
#   return %where,%bitwise_and_3,%ge_2,%where_2,%ge_1,%where_1,%sum_1
triton_red_fused__to_copy_all_bitwise_and_bitwise_not_ge_masked_fill_sum_0 = async_compile.triton('triton_red_fused__to_copy_all_bitwise_and_bitwise_not_ge_masked_fill_sum_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'in_ptr3': '*i64', 'out_ptr0': '*i64', 'out_ptr1': '*i1', 'out_ptr2': '*i1', 'out_ptr3': '*i64', 'out_ptr4': '*i1', 'out_ptr5': '*i64', 'out_ptr6': '*i64', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_all_bitwise_and_bitwise_not_ge_masked_fill_sum_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 7, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 29952}}
)
@triton.jit
def triton_red_fused__to_copy_all_bitwise_and_bitwise_not_ge_masked_fill_sum_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 384
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    _tmp37 = tl.full([XBLOCK, R0_BLOCK], 0, tl.int64)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp5 = tl.load(in_ptr1 + (3*r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp10 = tl.load(in_ptr1 + (1 + 3*r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp16 = tl.load(in_ptr1 + (2 + 3*r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp32 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = tmp2 == 0
        tmp4 = tl.where(tmp3, tmp1, tmp0)
        tmp6 = tmp5 >= tmp1
        tmp7 = tmp6 == 0
        tmp8 = tmp7.to(tl.int64)
        tmp9 = (tmp8 != 0)
        tmp11 = tmp10 >= tmp1
        tmp12 = tmp11 == 0
        tmp13 = tmp12.to(tl.int64)
        tmp14 = (tmp13 != 0)
        tmp15 = tmp9 | tmp14
        tmp17 = tmp16 >= tmp1
        tmp18 = tmp17 == 0
        tmp19 = tmp18.to(tl.int64)
        tmp20 = (tmp19 != 0)
        tmp21 = tmp15 | tmp20
        tmp22 = tmp21 == 0
        tmp23 = tl.full([1, 1], True, tl.int1)
        tmp24 = tmp23 & tmp22
        tmp25 = tmp24 & tmp2
        tmp27 = tmp2.to(tl.int64)
        tmp28 = tmp27 & tmp1
        tmp29 = tmp26 >= tmp28
        tmp30 = tmp29 == 0
        tmp31 = tl.where(tmp30, tmp1, tmp26)
        tmp33 = tmp32 >= tmp28
        tmp34 = tmp33 == 0
        tmp35 = tl.where(tmp34, tmp1, tmp32)
        tmp36 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp38 = _tmp37 + tmp36
        _tmp37 = tl.where(r0_mask, tmp38, _tmp37)
        tl.store(out_ptr0 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp4, r0_mask)
        tl.store(out_ptr1 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp25, r0_mask)
        tl.store(out_ptr2 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp29, r0_mask)
        tl.store(out_ptr3 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp31, r0_mask)
        tl.store(out_ptr4 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp33, r0_mask)
        tl.store(out_ptr5 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp35, r0_mask)
    tmp37 = tl.sum(_tmp37, 1)[:, None]
    tl.store(out_ptr6 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp37, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/2l/c2lugsjneh3j3i4e3omdzaxo5brukh4v2b6isc23jczg5rajhkkj.py
# Topologically Sorted Source Nodes: [arange, unsqueeze_1, unsqueeze_2, atom_mask, invert_4, atom_mask_1], Original ATen: [aten.arange, aten.unsqueeze, aten.lt, aten.bitwise_not, aten.bitwise_and]
# Source node to ATen node mapping:
#   arange => iota
#   atom_mask => lt
#   atom_mask_1 => bitwise_and_4
#   invert_4 => bitwise_not_4
#   unsqueeze_1 => unsqueeze_1
#   unsqueeze_2 => unsqueeze_2
# Graph fragment:
#   %sum_1 : Tensor "i64[1][1]cuda:0" = PlaceHolder[target=sum_1]
#   %arg4_1 : Tensor "b8[1, 3024][3024, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %iota : Tensor "i64[3024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3024,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_1 : Tensor "i64[1, 3024][3024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_1, -1), kwargs = {})
#   %lt : Tensor "b8[1, 3024][3024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Tensor](args = (%unsqueeze_1, %unsqueeze_2), kwargs = {})
#   %bitwise_not_4 : Tensor "b8[1, 3024][3024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg4_1,), kwargs = {})
#   %bitwise_and_4 : Tensor "b8[1, 3024][3024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%lt, %bitwise_not_4), kwargs = {})
#   return %bitwise_and_4
triton_poi_fused_arange_bitwise_and_bitwise_not_lt_unsqueeze_1 = async_compile.triton('triton_poi_fused_arange_bitwise_and_bitwise_not_lt_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i1', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_arange_bitwise_and_bitwise_not_lt_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 9072}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_arange_bitwise_and_bitwise_not_lt_unsqueeze_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask).to(tl.int1)
    tmp2 = x0
    tmp3 = tmp2 < tmp1
    tmp5 = tmp4 == 0
    tmp6 = tmp3 & tmp5
    tl.store(out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/hh/chhyptequb6vnbhtnsx4qcg6vz5snoak3e3isc7nedvsa7ci6bua.py
# Topologically Sorted Source Nodes: [unsqueeze, invert_3, atom_indices_for_frame], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill]
# Source node to ATen node mapping:
#   atom_indices_for_frame => full_default_4, where_3
#   invert_3 => bitwise_not_3
#   unsqueeze => unsqueeze
# Graph fragment:
#   %bitwise_and_3 : Tensor "b8[1, 384][384, 1]cuda:0" = PlaceHolder[target=bitwise_and_3]
#   %arg3_1 : Tensor "i64[1, 384, 3][1152, 3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %unsqueeze : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%bitwise_and_3, -1), kwargs = {})
#   %bitwise_not_3 : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze,), kwargs = {})
#   %full_default_4 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_3 : Tensor "i64[1, 384, 3][1152, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not_3, %full_default_4, %arg3_1), kwargs = {})
#   return %where_3
triton_poi_fused_bitwise_not_masked_fill_unsqueeze_2 = async_compile.triton('triton_poi_fused_bitwise_not_masked_fill_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_bitwise_not_masked_fill_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 27648}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_not_masked_fill_unsqueeze_2(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tl.load(in_ptr1 + (x2), xmask)
    tmp1 = tmp0 == 0
    tmp3 = tl.full([1], 0, tl.int64)
    tmp4 = tl.where(tmp1, tmp3, tmp2)
    tl.store(out_ptr0 + (x2), tmp4, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1 = args
        args.clear()
        assert_size_stride(arg0_1, (1, 384), (384, 1))
        assert_size_stride(arg1_1, (1, 384), (384, 1))
        assert_size_stride(arg2_1, (1, 384), (384, 1))
        assert_size_stride(arg3_1, (1, 384, 3), (1152, 3, 1))
        assert_size_stride(arg4_1, (1, 3024), (3024, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 384), (384, 1), torch.int64)
            buf3 = empty_strided_cuda((1, 384), (384, 1), torch.bool)
            buf5 = empty_strided_cuda((1, 384), (384, 1), torch.bool)
            buf6 = empty_strided_cuda((1, 384), (384, 1), torch.int64)
            buf7 = empty_strided_cuda((1, 384), (384, 1), torch.bool)
            buf8 = empty_strided_cuda((1, 384), (384, 1), torch.int64)
            buf1 = empty_strided_cuda((1, ), (1, ), torch.int64)
            # Topologically Sorted Source Nodes: [valid_molecule_atom_mask, invert, molecule_atom_lens, total_atoms, valid_atom_indices_for_frame, ge_3, all_1, and__2, valid_atom_indices_for_frame_1, and__1, valid_distogram_mask, invert_2, distogram_atom_indices, and_, valid_molecule_atom_mask_1, invert_1, molecule_atom_indices], Original ATen: [aten.ge, aten.bitwise_not, aten.masked_fill, aten.sum, aten._to_copy, aten.all, aten.bitwise_and]
            # [Provenance debug handles] triton_red_fused__to_copy_all_bitwise_and_bitwise_not_ge_masked_fill_sum_0:1
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_all_bitwise_and_bitwise_not_ge_masked_fill_sum_0.run(arg0_1, arg3_1, arg2_1, arg1_1, buf0, buf3, buf5, buf6, buf7, buf8, buf1, 1, 384, stream=stream0)
            del arg0_1
            del arg1_1
            del arg2_1
            buf2 = empty_strided_cuda((1, 3024), (3024, 1), torch.bool)
            # Topologically Sorted Source Nodes: [arange, unsqueeze_1, unsqueeze_2, atom_mask, invert_4, atom_mask_1], Original ATen: [aten.arange, aten.unsqueeze, aten.lt, aten.bitwise_not, aten.bitwise_and]
            # [Provenance debug handles] triton_poi_fused_arange_bitwise_and_bitwise_not_lt_unsqueeze_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_arange_bitwise_and_bitwise_not_lt_unsqueeze_1.run(buf1, arg4_1, buf2, 3024, stream=stream0)
            del arg4_1
            del buf1
            buf4 = empty_strided_cuda((1, 384, 3), (1152, 3, 1), torch.int64)
            # Topologically Sorted Source Nodes: [unsqueeze, invert_3, atom_indices_for_frame], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill]
            # [Provenance debug handles] triton_poi_fused_bitwise_not_masked_fill_unsqueeze_2:3
            stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_not_masked_fill_unsqueeze_2.run(buf3, arg3_1, buf4, 1152, stream=stream0)
            del arg3_1
        return (buf0, buf2, buf4, buf3, buf6, buf8, buf7, buf5, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    arg2_1 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((1, 384, 3), (1152, 3, 1), device='cuda:0', dtype=torch.int64)
    arg4_1 = rand_strided((1, 3024), (3024, 1), device='cuda:0', dtype=torch.bool)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
