# AOT ID: ['78_forward']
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


# kernel path: /tmp/mf_real_inductor_3857048/3p/c3prlplc2tp4gqg4up2it73lgwkscxxvdgro227xaitqlfoqqt2q.py
# Topologically Sorted Source Nodes: [t_6, t_7, getitem_20, getitem_21, t_8, getitem_22, getitem_23, windowed_mask], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.unsqueeze, aten.eq]
# Source node to ATen node mapping:
#   getitem_20 => slice_5
#   getitem_21 => slice_6
#   getitem_22 => unsqueeze_3
#   getitem_23 => unsqueeze_4
#   t_6 => view_16
#   t_7 => constant_pad_nd_2
#   t_8 => cat_2
#   windowed_mask => eq
# Graph fragment:
#   %primals_11 : Tensor "i64[1, 3024][3024, 1]cuda:0" = PlaceHolder[target=primals_11]
#   %view_16 : Tensor "i64[1, 112, 27][3024, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_11, [1, 112, 27]), kwargs = {})
#   %constant_pad_nd_2 : Tensor "i64[1, 113, 27][3051, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_16, [0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_5 : Tensor "i64[1, 112, 27][3051, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_2, 1, 0, -1), kwargs = {})
#   %slice_6 : Tensor "i64[1, 112, 27][3051, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_2, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_2 : Tensor "i64[1, 112, 54][6048, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_5, %slice_6], 2), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[1, 112, 27, 1][3024, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_16, 3), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 112, 1, 54][6048, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_2, 2), kwargs = {})
#   %eq : Tensor "b8[1, 112, 27, 54][163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   return %eq
triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0 = async_compile.triton('triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4096, 'x': 64}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i1', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 24192, 'x': 350784}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 3024
    xnumel = 54
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y3 = yindex
    x2 = xindex
    y1 = yindex // 27
    tmp0 = tl.load(in_ptr0 + (y3), ymask, eviction_policy='evict_last')
    tmp1 = x2
    tmp2 = tl.full([1, 1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1, 1], 27, tl.int64)
    tmp5 = tmp1 < tmp4
    tmp6 = tl.broadcast_to((-1) + y1, [YBLOCK, XBLOCK])
    tmp7 = tl.full([1, 1], 0, tl.int64)
    tmp8 = tmp6 >= tmp7
    tmp9 = tmp8 & tmp5
    tmp10 = tl.load(in_ptr0 + ((-27) + 27*y1 + (x2)), tmp9 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp5, tmp10, tmp11)
    tmp13 = tmp1 >= tmp4
    tmp14 = tl.full([1, 1], 54, tl.int64)
    tmp15 = tmp1 < tmp14
    tmp16 = tl.broadcast_to(y1, [YBLOCK, XBLOCK])
    tmp17 = tl.full([1, 1], 0, tl.int64)
    tmp18 = tmp16 >= tmp17
    tmp19 = tmp18 & tmp13
    tmp20 = tl.load(in_ptr0 + (27*y1 + ((-27) + x2)), tmp19 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp13, tmp20, tmp21)
    tmp23 = tl.where(tmp5, tmp12, tmp22)
    tmp24 = tmp0 == tmp23
    tl.store(out_ptr0 + (x2 + 54*y3), tmp24, xmask & ymask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/7r/c7rpekpldlsic66czkaa2bvuixxyyjizbkabt7txndbvvrckhoze.py
# Topologically Sorted Source Nodes: [t, row_indices, col_indices, t_1, getitem, getitem_1, t_2, broadcast_tensors, pack, pack_1, mul, rowcol_indices], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   broadcast_tensors => expand, expand_1
#   col_indices => view_2
#   getitem => slice_1
#   getitem_1 => slice_2
#   mul => mul
#   pack => clone, view_3
#   pack_1 => clone_2, view_4
#   row_indices => view_1
#   rowcol_indices => add
#   t => view
#   t_1 => constant_pad_nd
#   t_2 => cat
# Graph fragment:
#   %primals_1 : Tensor "i64[1, 3024][3024, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %view : Tensor "i64[1, 112, 27][3024, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_1, [1, 112, 27]), kwargs = {})
#   %view_1 : Tensor "i64[1, 112, 27, 1][3024, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 112, 27, 1]), kwargs = {})
#   %view_2 : Tensor "i64[1, 112, 1, 27][3024, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 112, 1, 27]), kwargs = {})
#   %constant_pad_nd : Tensor "i64[1, 113, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_2, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "i64[1, 112, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "i64[1, 112, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 1, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "i64[1, 112, 1, 54][6048, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], -1), kwargs = {})
#   %expand : Tensor "i64[1, 112, 27, 54][3024, 27, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_1, [1, 112, 27, 54]), kwargs = {})
#   %expand_1 : Tensor "i64[1, 112, 27, 54][6048, 54, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%cat, [1, 112, 27, 54]), kwargs = {})
#   %clone : Tensor "i64[1, 112, 27, 54][163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_3 : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 163296]), kwargs = {})
#   %clone_2 : Tensor "i64[1, 112, 27, 54][163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {memory_format: torch.contiguous_format})
#   %view_4 : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 163296]), kwargs = {})
#   %mul : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, 384), kwargs = {})
#   %add : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_4, %mul), kwargs = {})
#   return %add
triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2661120}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 163296
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp23 = tl.load(in_ptr0 + (x0 // 54), xmask, eviction_policy='evict_last')
    tmp0 = (x0 % 54)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 27, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = (-1) + (x0 // 1458)
    tmp6 = tl.full([1], 0, tl.int64)
    tmp7 = tmp5 >= tmp6
    tmp8 = tmp7 & tmp4
    tmp9 = tl.load(in_ptr0 + ((-27) + 27*(x0 // 1458) + ((x0 % 54))), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp4, tmp9, tmp10)
    tmp12 = tmp0 >= tmp3
    tmp13 = tl.full([1], 54, tl.int64)
    tmp14 = tmp0 < tmp13
    tmp15 = x0 // 1458
    tmp16 = tl.full([1], 0, tl.int64)
    tmp17 = tmp15 >= tmp16
    tmp18 = tmp17 & tmp12
    tmp19 = tl.load(in_ptr0 + (27*(x0 // 1458) + ((-27) + ((x0 % 54)))), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp12, tmp19, tmp20)
    tmp22 = tl.where(tmp4, tmp11, tmp21)
    tmp24 = tl.full([1], 384, tl.int64)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tl.store(out_ptr0 + (x0), tmp26, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/lu/cluzpeyvvloscfy24wrq23fzqeloiecx2kpzgf5kzefu6hglsoic.py
# Topologically Sorted Source Nodes: [layer_norm], Original ATen: [aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm => add_2, add_3, mul_1, mul_2, rsqrt, sub, var_mean
# Graph fragment:
#   %primals_4 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %buf2 : Tensor "f32[4, 3024, 1][3040, 1, 12160]cuda:0" = PlaceHolder[target=buf2]
#   %getitem_1 : Tensor "f32[4, 3024, 1][3040, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[4, 3024, 1][3040, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_5 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_5]
#   %primals_6 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_6]
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%primals_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_2 : Tensor "f32[4, 3024, 1][3024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[4, 3024, 1][3024, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %sub : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul_1 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_2 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %primals_5), kwargs = {})
#   %add_3 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %primals_6), kwargs = {})
#   return %getitem_1,%buf2,%rsqrt,%add_3
triton_red_fused_native_layer_norm_2 = async_compile.triton('triton_red_fused_native_layer_norm_2', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_native_layer_norm_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 3, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 193536, 'r0_': 18580480}}
)
@triton.jit
def triton_red_fused_native_layer_norm_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x0 = (xindex % 3024)
    x1 = xindex // 3024
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_2 + 128*x3), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x0 + 3040*x1), tmp2, xmask)
    tmp8 = 128.0
    tmp9 = (tmp6 / tmp8)
    tmp10 = 1e-05
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0 + 3040*x1), tmp12, xmask)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp13 = tl.load(in_ptr0 + (r0_2 + 128*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp16 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp18 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp14 = tmp13 - tmp2
        tmp15 = tmp14 * tmp12
        tmp17 = tmp15 * tmp16
        tmp19 = tmp17 + tmp18
        tl.store(out_ptr1 + (r0_2 + 128*x3), tmp19, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ld/cldu6swswz7dltqzierr32bnofayfdwlgd5b4nl7zxcjxrexfuty.py
# Topologically Sorted Source Nodes: [input_1, input_2, le_2], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
# Source node to ATen node mapping:
#   input_1 => view_8
#   input_2 => relu
#   le_2 => le_2
# Graph fragment:
#   %mm : Tensor "f32[12096, 32][32, 1]cuda:0" = PlaceHolder[target=mm]
#   %view_8 : Tensor "f32[4, 3024, 32][96768, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [4, 3024, 32]), kwargs = {})
#   %relu : Tensor "f32[4, 3024, 32][96768, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_8,), kwargs = {})
#   %le_2 : Tensor "b8[4, 3024, 32][96768, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
#   return %le_2
triton_poi_fused__unsafe_view_relu_threshold_backward_3 = async_compile.triton('triton_poi_fused__unsafe_view_relu_threshold_backward_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_relu_threshold_backward_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2322432}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_threshold_backward_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 387072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = triton_helpers.maximum(tmp1, tmp0)
    tmp3 = 0.0
    tmp4 = tmp2 <= tmp3
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ng/cngzpzovpkre3gaqiuric4otltv54povc7ak75di57u67uzn6wbx.py
# Topologically Sorted Source Nodes: [t, row_indices, col_indices, t_1, getitem, getitem_1, t_2, broadcast_tensors, pack, pack_1, mul, rowcol_indices, rowcol_indices_1, pack_2, pairwise_repr_cond, unpack, atompair_feats, input_1, input_2, t_3, chunk, t_4, getitem_16, getitem_17, t_5, getitem_18, atompair_feats_1, getitem_19, atompair_feats_2], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add, aten.unsqueeze, aten.gather, aten.relu, aten.split]
# Source node to ATen node mapping:
#   atompair_feats => add_1
#   atompair_feats_1 => add_4
#   atompair_feats_2 => add_5
#   broadcast_tensors => expand, expand_1
#   chunk => split
#   col_indices => view_2
#   getitem => slice_1
#   getitem_1 => slice_2
#   getitem_16 => slice_3
#   getitem_17 => slice_4
#   getitem_18 => unsqueeze_1
#   getitem_19 => unsqueeze_2
#   input_1 => view_8
#   input_2 => relu
#   mul => mul
#   pack => clone, view_3
#   pack_1 => clone_2, view_4
#   pack_2 => view_5
#   pairwise_repr_cond => gather
#   row_indices => view_1
#   rowcol_indices => add
#   rowcol_indices_1 => expand_2, unsqueeze
#   t => view
#   t_1 => constant_pad_nd
#   t_2 => cat
#   t_3 => view_9
#   t_4 => constant_pad_nd_1
#   t_5 => cat_1
#   unpack => view_6
# Graph fragment:
#   %add : Tensor "i64[1, 163296][163296, 1]cuda:0" = PlaceHolder[target=add]
#   %primals_2 : Tensor "f32[1, 384, 384, 16][2359296, 6144, 16, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %mm : Tensor "f32[12096, 32][32, 1]cuda:0" = PlaceHolder[target=mm]
#   %view : Tensor "i64[1, 112, 27][3024, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_1, [1, 112, 27]), kwargs = {})
#   %view_1 : Tensor "i64[1, 112, 27, 1][3024, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 112, 27, 1]), kwargs = {})
#   %view_2 : Tensor "i64[1, 112, 1, 27][3024, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 112, 1, 27]), kwargs = {})
#   %constant_pad_nd : Tensor "i64[1, 113, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_2, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "i64[1, 112, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "i64[1, 112, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 1, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "i64[1, 112, 1, 54][6048, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], -1), kwargs = {})
#   %expand : Tensor "i64[1, 112, 27, 54][3024, 27, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_1, [1, 112, 27, 54]), kwargs = {})
#   %expand_1 : Tensor "i64[1, 112, 27, 54][6048, 54, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%cat, [1, 112, 27, 54]), kwargs = {})
#   %clone : Tensor "i64[1, 112, 27, 54][163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_3 : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 163296]), kwargs = {})
#   %clone_2 : Tensor "i64[1, 112, 27, 54][163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {memory_format: torch.contiguous_format})
#   %view_4 : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 163296]), kwargs = {})
#   %mul : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, 384), kwargs = {})
#   %add : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_4, %mul), kwargs = {})
#   %unsqueeze : Tensor "i64[1, 163296, 1][163296, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add, 2), kwargs = {})
#   %expand_2 : Tensor "i64[1, 163296, 16][163296, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 16]), kwargs = {})
#   %view_5 : Tensor "f32[1, 147456, 16][2359296, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_2, [1, -1, 16]), kwargs = {})
#   %gather : Tensor "f32[1, 163296, 16][2612736, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%view_5, 1, %expand_2), kwargs = {})
#   %view_6 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%gather, [1, 112, 27, 54, 16]), kwargs = {})
#   %add_1 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_6, %primals_3), kwargs = {})
#   %view_8 : Tensor "f32[4, 3024, 32][96768, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [4, 3024, 32]), kwargs = {})
#   %relu : Tensor "f32[4, 3024, 32][96768, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_8,), kwargs = {})
#   %view_9 : Tensor "f32[4, 112, 27, 32][96768, 864, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu, [4, 112, 27, 32]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_9, 16, -1), kwargs = {})
#   %constant_pad_nd_1 : Tensor "f32[4, 113, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%getitem_3, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_3 : Tensor "f32[4, 112, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 0, -1), kwargs = {})
#   %slice_4 : Tensor "f32[4, 112, 27, 16][48816, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_1 : Tensor "f32[4, 112, 54, 16][96768, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_3, %slice_4], 2), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[4, 112, 27, 1, 16][96768, 864, 32, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 3), kwargs = {})
#   %add_4 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1, %unsqueeze_1), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[4, 112, 1, 54, 16][96768, 864, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_1, 2), kwargs = {})
#   %add_5 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %unsqueeze_2), kwargs = {})
#   return %add_5
triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_relu_slice_split_unsqueeze_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_relu_slice_split_unsqueeze_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_relu_slice_split_unsqueeze_view_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_relu_slice_split_unsqueeze_view_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10450944
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x5 = ((xindex // 16) % 163296)
    x0 = (xindex % 16)
    x7 = (xindex % 2612736)
    x8 = xindex // 864
    x1 = ((xindex // 16) % 54)
    x3 = ((xindex // 23328) % 112)
    x10 = xindex // 23328
    x11 = xindex
    tmp0 = tl.load(in_ptr0 + (x5), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x7), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr3 + (x0 + 32*x8), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([XBLOCK], 147456, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 147456)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 147456")
    tmp6 = tl.load(in_ptr1 + (x0 + 16*tmp4), xmask)
    tmp8 = tmp6 + tmp7
    tmp10 = tl.full([1], 0, tl.int32)
    tmp11 = triton_helpers.maximum(tmp10, tmp9)
    tmp12 = tmp8 + tmp11
    tmp13 = x1
    tmp14 = tl.full([1], 0, tl.int64)
    tmp15 = tmp13 >= tmp14
    tmp16 = tl.full([1], 27, tl.int64)
    tmp17 = tmp13 < tmp16
    tmp18 = (-1) + x3
    tmp19 = tl.full([1], 0, tl.int64)
    tmp20 = tmp18 >= tmp19
    tmp21 = tmp20 & tmp17
    tmp22 = tl.load(in_ptr3 + ((-848) + x0 + 32*(x1) + 864*x10), tmp21 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tl.full([1], 0, tl.int32)
    tmp24 = triton_helpers.maximum(tmp23, tmp22)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp21, tmp24, tmp25)
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp17, tmp26, tmp27)
    tmp29 = tmp13 >= tmp16
    tmp30 = tl.full([1], 54, tl.int64)
    tmp31 = tmp13 < tmp30
    tmp32 = x3
    tmp33 = tl.full([1], 0, tl.int64)
    tmp34 = tmp32 >= tmp33
    tmp35 = tmp34 & tmp29
    tmp36 = tl.load(in_ptr3 + (16 + x0 + 32*((-27) + x1) + 864*x10), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = tl.full([1], 0, tl.int32)
    tmp38 = triton_helpers.maximum(tmp37, tmp36)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp35, tmp38, tmp39)
    tmp41 = tl.full(tmp40.shape, 0.0, tmp40.dtype)
    tmp42 = tl.where(tmp29, tmp40, tmp41)
    tmp43 = tl.where(tmp17, tmp28, tmp42)
    tmp44 = tmp12 + tmp43
    tl.store(out_ptr0 + (x11), tmp44, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/5t/c5tuwhtbjyr7eruxnumz7ea3hj6n2b5l6usqwgybgg5odm5rkfoq.py
# Topologically Sorted Source Nodes: [input_3, input_4, le_1], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
# Source node to ATen node mapping:
#   input_3 => view_11
#   input_4 => relu_1
#   le_1 => le_1
# Graph fragment:
#   %mm_1 : Tensor "f32[653184, 16][16, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %relu_1 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=relu_1]
#   %view_11 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [4, 112, 27, 54, 16]), kwargs = {})
#   %relu_1 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_11,), kwargs = {})
#   %le_1 : Tensor "b8[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_1, 0), kwargs = {})
#   return %relu_1,%le_1
triton_poi_fused__unsafe_view_relu_threshold_backward_5 = async_compile.triton('triton_poi_fused__unsafe_view_relu_threshold_backward_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_relu_threshold_backward_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 146313216}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_threshold_backward_5(in_out_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10450944
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    x1 = (xindex % 23328)
    x2 = xindex // 23328
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = triton_helpers.maximum(tmp1, tmp0)
    tmp3 = 0.0
    tmp4 = tmp2 <= tmp3
    tl.store(in_out_ptr0 + (x0), tmp2, xmask)
    tl.store(out_ptr0 + (x1 + 23424*x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/yn/cynikys7dmm6q6patx56kmsxw24bbhlb3hjjjcv5ryodfbve4l73.py
# Topologically Sorted Source Nodes: [input_7, atompair_feats_3], Original ATen: [aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   atompair_feats_3 => add_6
#   input_7 => view_15
# Graph fragment:
#   %mm_3 : Tensor "f32[653184, 16][16, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %add_5 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=add_5]
#   %view_15 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [4, 112, 27, 54, 16]), kwargs = {})
#   %add_6 : Tensor "f32[4, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_15, %add_5), kwargs = {})
#   return %add_6
triton_poi_fused__unsafe_view_add_6 = async_compile.triton('triton_poi_fused__unsafe_view_add_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 167215104}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_6(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10450944
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11 = args
        args.clear()
        assert_size_stride(primals_1, (1, 3024), (3024, 1))
        assert_size_stride(primals_2, (1, 384, 384, 16), (2359296, 6144, 16, 1))
        assert_size_stride(primals_3, (1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1))
        assert_size_stride(primals_4, (4, 3024, 128), (387072, 128, 1))
        assert_size_stride(primals_5, (128, ), (1, ))
        assert_size_stride(primals_6, (128, ), (1, ))
        assert_size_stride(primals_7, (128, 32), (32, 1))
        assert_size_stride(primals_8, (16, 16), (16, 1))
        assert_size_stride(primals_9, (16, 16), (16, 1))
        assert_size_stride(primals_10, (16, 16), (16, 1))
        assert_size_stride(primals_11, (1, 3024), (3024, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf14 = empty_strided_cuda((1, 112, 27, 54), (163296, 1458, 54, 1), torch.bool)
            # Topologically Sorted Source Nodes: [t_6, t_7, getitem_20, getitem_21, t_8, getitem_22, getitem_23, windowed_mask], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.unsqueeze, aten.eq]
            # [Provenance debug handles] triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0.run(primals_11, buf14, 3024, 54, stream=stream0)
            del primals_11
            buf0 = empty_strided_cuda((1, 163296), (163296, 1), torch.int64)
            # Topologically Sorted Source Nodes: [t, row_indices, col_indices, t_1, getitem, getitem_1, t_2, broadcast_tensors, pack, pack_1, mul, rowcol_indices], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1.run(primals_1, buf0, 163296, stream=stream0)
            del primals_1
            buf1 = empty_strided_cuda((4, 3024, 1), (3040, 1, 1), torch.float32)
            buf2 = empty_strided_cuda((4, 3024, 1), (3040, 1, 12160), torch.float32)
            buf4 = reinterpret_tensor(buf2, (4, 3024, 1), (3040, 1, 1), 0); del buf2  # reuse
            buf5 = empty_strided_cuda((4, 3024, 128), (387072, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm], Original ATen: [aten.native_layer_norm]
            # [Provenance debug handles] triton_red_fused_native_layer_norm_2:3
            stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_2.run(buf4, primals_4, primals_5, primals_6, buf1, buf5, 12096, 128, stream=stream0)
            del primals_6
            buf6 = empty_strided_cuda((12096, 32), (32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm, input_1], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:4
            extern_kernels.mm(reinterpret_tensor(buf5, (12096, 128), (128, 1), 0), primals_7, out=buf6)
            buf17 = empty_strided_cuda((4, 3024, 32), (96768, 32, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_1, input_2, le_2], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_threshold_backward_3:5
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_threshold_backward_3.run(buf6, buf17, 387072, stream=stream0)
            buf7 = empty_strided_cuda((4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [t, row_indices, col_indices, t_1, getitem, getitem_1, t_2, broadcast_tensors, pack, pack_1, mul, rowcol_indices, rowcol_indices_1, pack_2, pairwise_repr_cond, unpack, atompair_feats, input_1, input_2, t_3, chunk, t_4, getitem_16, getitem_17, t_5, getitem_18, atompair_feats_1, getitem_19, atompair_feats_2], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add, aten.unsqueeze, aten.gather, aten.relu, aten.split]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_relu_slice_split_unsqueeze_view_4:6
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_relu_slice_split_unsqueeze_view_4.run(buf0, primals_2, primals_3, buf6, buf7, 10450944, stream=stream0)
            del buf6
            del primals_2
            del primals_3
            buf8 = empty_strided_cuda((653184, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_3], Original ATen: [aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:7
            extern_kernels.mm(reinterpret_tensor(buf7, (653184, 16), (16, 1), 0), reinterpret_tensor(primals_8, (16, 16), (1, 16), 0), out=buf8)
            buf9 = reinterpret_tensor(buf8, (4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), 0); del buf8  # reuse
            buf16 = empty_strided_cuda((4, 112, 27, 54, 16), (2623488, 23424, 864, 16, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_3, input_4, le_1], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_threshold_backward_5:8
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_threshold_backward_5.run(buf9, buf16, 10450944, stream=stream0)
            buf10 = empty_strided_cuda((653184, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_3, input_4, input_5], Original ATen: [aten._unsafe_view, aten.relu, aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:9
            extern_kernels.mm(reinterpret_tensor(buf9, (653184, 16), (16, 1), 0), reinterpret_tensor(primals_9, (16, 16), (1, 16), 0), out=buf10)
            buf11 = reinterpret_tensor(buf10, (4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), 0); del buf10  # reuse
            buf15 = empty_strided_cuda((4, 112, 27, 54, 16), (2623488, 23424, 864, 16, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_5, input_6, le], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_threshold_backward_5:10
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_threshold_backward_5.run(buf11, buf15, 10450944, stream=stream0)
            buf12 = empty_strided_cuda((653184, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_5, input_6, input_7], Original ATen: [aten._unsafe_view, aten.relu, aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:11
            extern_kernels.mm(reinterpret_tensor(buf11, (653184, 16), (16, 1), 0), reinterpret_tensor(primals_10, (16, 16), (1, 16), 0), out=buf12)
            buf13 = reinterpret_tensor(buf12, (4, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [input_7, atompair_feats_3], Original ATen: [aten._unsafe_view, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_6:12
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_6.run(buf13, buf7, 10450944, stream=stream0)
        return (buf14, buf13, primals_4, primals_5, primals_7, primals_8, primals_9, primals_10, reinterpret_tensor(buf0, (1, 163296, 1), (163296, 1, 1), 0), buf1, buf4, reinterpret_tensor(buf7, (653184, 16), (16, 1), 0), reinterpret_tensor(buf9, (653184, 16), (16, 1), 0), reinterpret_tensor(buf11, (653184, 16), (16, 1), 0), buf15, buf16, buf17, reinterpret_tensor(buf5, (128, 12096), (1, 128), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 3024), (3024, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((1, 384, 384, 16), (2359296, 6144, 16, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((4, 3024, 128), (387072, 128, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((128, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_11 = rand_strided((1, 3024), (3024, 1), device='cuda:0', dtype=torch.int64)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
