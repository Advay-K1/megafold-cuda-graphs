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


# kernel path: /tmp/mf_real_inductor_3857048/rt/crt6sx2h47tw6bgj7i6s7zn7eqicwasmastgidkukks2bdmuoesw.py
# Topologically Sorted Source Nodes: [t_8, t_9, t_10, getitem_20, getitem_21, t_11, getitem_22, getitem_23, windowed_mask], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat, aten.unsqueeze, aten.eq]
# Source node to ATen node mapping:
#   getitem_20 => slice_5
#   getitem_21 => slice_6
#   getitem_22 => unsqueeze_3
#   getitem_23 => unsqueeze_4
#   t_10 => constant_pad_nd_5
#   t_11 => cat_2
#   t_8 => constant_pad_nd_4
#   t_9 => view_16
#   windowed_mask => eq
# Graph fragment:
#   %primals_11 : Tensor "i64[1, 2891][2891, 1]cuda:0" = PlaceHolder[target=primals_11]
#   %constant_pad_nd_4 : Tensor "i64[1, 2916][2916, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_11, [0, 25], 0.0), kwargs = {})
#   %view_16 : Tensor "i64[1, 108, 27][2916, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd_4, [1, 108, 27]), kwargs = {})
#   %constant_pad_nd_5 : Tensor "i64[1, 109, 27][2943, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_16, [0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_5 : Tensor "i64[1, 108, 27][2943, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_5, 1, 0, -1), kwargs = {})
#   %slice_6 : Tensor "i64[1, 108, 27][2943, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_5, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_2 : Tensor "i64[1, 108, 54][5832, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_5, %slice_6], 2), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[1, 108, 27, 1][2916, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_16, 3), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 108, 1, 54][5832, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_2, 2), kwargs = {})
#   %eq : Tensor "b8[1, 108, 27, 54][157464, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i1', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 23128, 'x': 338056}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 2916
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
    tmp0 = y3
    tmp1 = tl.full([1, 1], 2891, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (tl.broadcast_to(y3, [YBLOCK, XBLOCK])), tmp2 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp4 = x2
    tmp5 = tl.full([1, 1], 0, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tl.full([1, 1], 27, tl.int64)
    tmp8 = tmp4 < tmp7
    tmp9 = tl.broadcast_to((-1) + y1, [YBLOCK, XBLOCK])
    tmp10 = tl.full([1, 1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tmp11 & tmp8
    tmp13 = (-27) + 27*y1 + (x2)
    tmp14 = tl.full([1, 1], 2891, tl.int64)
    tmp15 = tmp13 < tmp14
    tmp16 = tmp15 & tmp12
    tmp17 = tl.load(in_ptr0 + ((-27) + 27*y1 + (x2)), tmp16 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.full(tmp17.shape, 0, tmp17.dtype)
    tmp19 = tl.where(tmp12, tmp17, tmp18)
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp8, tmp19, tmp20)
    tmp22 = tmp4 >= tmp7
    tmp23 = tl.full([1, 1], 54, tl.int64)
    tmp24 = tmp4 < tmp23
    tmp25 = tl.broadcast_to(y1, [YBLOCK, XBLOCK])
    tmp26 = tl.full([1, 1], 0, tl.int64)
    tmp27 = tmp25 >= tmp26
    tmp28 = tmp27 & tmp22
    tmp29 = 27*y1 + ((-27) + x2)
    tmp30 = tl.full([1, 1], 2891, tl.int64)
    tmp31 = tmp29 < tmp30
    tmp32 = tmp31 & tmp28
    tmp33 = tl.load(in_ptr0 + (27*y1 + ((-27) + x2)), tmp32 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp34 = tl.full(tmp33.shape, 0, tmp33.dtype)
    tmp35 = tl.where(tmp28, tmp33, tmp34)
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp22, tmp35, tmp36)
    tmp38 = tl.where(tmp8, tmp21, tmp37)
    tmp39 = tmp3 == tmp38
    tl.store(out_ptr0 + (x2 + 54*y3), tmp39, xmask & ymask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/un/cunop2gl53qqs2jkp6vwbomwcieqz622xxn5xvyifw5yvrsh6lfy.py
# Topologically Sorted Source Nodes: [t, t_1, row_indices, col_indices, t_2, getitem, getitem_1, t_3, broadcast_tensors, pack, pack_1, mul, rowcol_indices], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add]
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
#   t => constant_pad_nd
#   t_1 => view
#   t_2 => constant_pad_nd_1
#   t_3 => cat
# Graph fragment:
#   %primals_1 : Tensor "i64[1, 2891][2891, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %constant_pad_nd : Tensor "i64[1, 2916][2916, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_1, [0, 25], 0.0), kwargs = {})
#   %view : Tensor "i64[1, 108, 27][2916, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd, [1, 108, 27]), kwargs = {})
#   %view_1 : Tensor "i64[1, 108, 27, 1][2916, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 108, 27, 1]), kwargs = {})
#   %view_2 : Tensor "i64[1, 108, 1, 27][2916, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 108, 1, 27]), kwargs = {})
#   %constant_pad_nd_1 : Tensor "i64[1, 109, 1, 27][2943, 27, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_2, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "i64[1, 108, 1, 27][2943, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "i64[1, 108, 1, 27][2943, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "i64[1, 108, 1, 54][5832, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], -1), kwargs = {})
#   %expand : Tensor "i64[1, 108, 27, 54][2916, 27, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_1, [1, 108, 27, 54]), kwargs = {})
#   %expand_1 : Tensor "i64[1, 108, 27, 54][5832, 54, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%cat, [1, 108, 27, 54]), kwargs = {})
#   %clone : Tensor "i64[1, 108, 27, 54][157464, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_3 : Tensor "i64[1, 157464][157464, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 157464]), kwargs = {})
#   %clone_2 : Tensor "i64[1, 108, 27, 54][157464, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {memory_format: torch.contiguous_format})
#   %view_4 : Tensor "i64[1, 157464][157464, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 157464]), kwargs = {})
#   %mul : Tensor "i64[1, 157464][157464, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, 384), kwargs = {})
#   %add : Tensor "i64[1, 157464][157464, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_4, %mul), kwargs = {})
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2565680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 157464
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = (x0 % 54)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 27, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = (-1) + (x0 // 1458)
    tmp6 = tl.full([1], 0, tl.int64)
    tmp7 = tmp5 >= tmp6
    tmp8 = tmp7 & tmp4
    tmp9 = (-27) + 27*(x0 // 1458) + ((x0 % 54))
    tmp10 = tl.full([1], 2891, tl.int64)
    tmp11 = tmp9 < tmp10
    tmp12 = tmp11 & tmp8
    tmp13 = tl.load(in_ptr0 + ((-27) + 27*(x0 // 1458) + ((x0 % 54))), tmp12 & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tl.full(tmp13.shape, 0, tmp13.dtype)
    tmp15 = tl.where(tmp8, tmp13, tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp4, tmp15, tmp16)
    tmp18 = tmp0 >= tmp3
    tmp19 = tl.full([1], 54, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = x0 // 1458
    tmp22 = tl.full([1], 0, tl.int64)
    tmp23 = tmp21 >= tmp22
    tmp24 = tmp23 & tmp18
    tmp25 = 27*(x0 // 1458) + ((-27) + ((x0 % 54)))
    tmp26 = tl.full([1], 2891, tl.int64)
    tmp27 = tmp25 < tmp26
    tmp28 = tmp27 & tmp24
    tmp29 = tl.load(in_ptr0 + (27*(x0 // 1458) + ((-27) + ((x0 % 54)))), tmp28 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.full(tmp29.shape, 0, tmp29.dtype)
    tmp31 = tl.where(tmp24, tmp29, tmp30)
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp18, tmp31, tmp32)
    tmp34 = tl.where(tmp4, tmp17, tmp33)
    tmp35 = x0 // 54
    tmp36 = tl.full([1], 2891, tl.int64)
    tmp37 = tmp35 < tmp36
    tmp38 = tl.load(in_ptr0 + (x0 // 54), tmp37 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = tl.full([1], 384, tl.int64)
    tmp40 = tmp38 * tmp39
    tmp41 = tmp34 + tmp40
    tl.store(out_ptr0 + (x0), tmp41, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/sy/csylxxdex5lvnzw2ixixwkyah3l7inccbdk3zw7ijxxksydwqabr.py
# Topologically Sorted Source Nodes: [layer_norm], Original ATen: [aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm => add_2, add_3, mul_1, mul_2, rsqrt, sub, var_mean
# Graph fragment:
#   %primals_4 : Tensor "f32[4, 2891, 128][370048, 128, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %buf2 : Tensor "f32[4, 2891, 1][2912, 1, 11648]cuda:0" = PlaceHolder[target=buf2]
#   %getitem_1 : Tensor "f32[4, 2891, 1][2912, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[4, 2891, 1][2912, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_5 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_5]
#   %primals_6 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_6]
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%primals_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_2 : Tensor "f32[4, 2891, 1][2891, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[4, 2891, 1][2891, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %sub : Tensor "f32[4, 2891, 128][370048, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul_1 : Tensor "f32[4, 2891, 128][370048, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_2 : Tensor "f32[4, 2891, 128][370048, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %primals_5), kwargs = {})
#   %add_3 : Tensor "f32[4, 2891, 128][370048, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %primals_6), kwargs = {})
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_native_layer_norm_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 3, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 185024, 'r0_': 17763328}}
)
@triton.jit
def triton_red_fused_native_layer_norm_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 11564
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
    x0 = (xindex % 2891)
    x1 = xindex // 2891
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
    tl.store(out_ptr0 + (x0 + 2912*x1), tmp2, xmask)
    tmp8 = 128.0
    tmp9 = (tmp6 / tmp8)
    tmp10 = 1e-05
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0 + 2912*x1), tmp12, xmask)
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


# kernel path: /tmp/mf_real_inductor_3857048/yb/cybdhjy23lmgripin23gy7ybd24wopxzmdkjpcc5k3wxvmoxj4b4.py
# Topologically Sorted Source Nodes: [input_1, input_2, le_2], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
# Source node to ATen node mapping:
#   input_1 => view_8
#   input_2 => relu
#   le_2 => le_2
# Graph fragment:
#   %mm : Tensor "f32[11564, 32][32, 1]cuda:0" = PlaceHolder[target=mm]
#   %view_8 : Tensor "f32[4, 2891, 32][92512, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [4, 2891, 32]), kwargs = {})
#   %relu : Tensor "f32[4, 2891, 32][92512, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_8,), kwargs = {})
#   %le_2 : Tensor "b8[4, 2891, 32][92512, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_relu_threshold_backward_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2220288}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_threshold_backward_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 370048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 92512)
    x1 = xindex // 92512
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = triton_helpers.maximum(tmp1, tmp0)
    tmp3 = 0.0
    tmp4 = tmp2 <= tmp3
    tl.store(out_ptr0 + (x0 + 92544*x1), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ry/crypp75yhzd2lzvjbl2urapljdiwenfwloqx346qfrcppjyeg5sp.py
# Topologically Sorted Source Nodes: [rowcol_indices_1, pack_2, pairwise_repr_cond, unpack, atompair_feats, input_1, input_2, t_4, t_5, chunk, t_6, getitem_16, getitem_17, t_7, getitem_18, atompair_feats_1, getitem_19, atompair_feats_2], Original ATen: [aten.unsqueeze, aten.expand, aten.view, aten.gather, aten.add, aten._unsafe_view, aten.relu, aten.constant_pad_nd, aten.split, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   atompair_feats => add_1
#   atompair_feats_1 => add_4
#   atompair_feats_2 => add_5
#   chunk => split
#   getitem_16 => slice_3
#   getitem_17 => slice_4
#   getitem_18 => unsqueeze_1
#   getitem_19 => unsqueeze_2
#   input_1 => view_8
#   input_2 => relu
#   pack_2 => view_5
#   pairwise_repr_cond => gather
#   rowcol_indices_1 => expand_2, unsqueeze
#   t_4 => constant_pad_nd_2
#   t_5 => view_9
#   t_6 => constant_pad_nd_3
#   t_7 => cat_1
#   unpack => view_6
# Graph fragment:
#   %add : Tensor "i64[1, 157464][157472, 1]cuda:0" = PlaceHolder[target=add]
#   %primals_2 : Tensor "f32[1, 384, 384, 16][2359296, 6144, 16, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f32[1, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %mm : Tensor "f32[11564, 32][32, 1]cuda:0" = PlaceHolder[target=mm]
#   %unsqueeze : Tensor "i64[1, 157464, 1][157464, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add, 2), kwargs = {})
#   %expand_2 : Tensor "i64[1, 157464, 16][157464, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 16]), kwargs = {})
#   %view_5 : Tensor "f32[1, 147456, 16][2359296, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_2, [1, -1, 16]), kwargs = {})
#   %gather : Tensor "f32[1, 157464, 16][2519424, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%view_5, 1, %expand_2), kwargs = {})
#   %view_6 : Tensor "f32[1, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%gather, [1, 108, 27, 54, 16]), kwargs = {})
#   %add_1 : Tensor "f32[1, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_6, %primals_3), kwargs = {})
#   %view_8 : Tensor "f32[4, 2891, 32][92512, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [4, 2891, 32]), kwargs = {})
#   %relu : Tensor "f32[4, 2891, 32][92512, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_8,), kwargs = {})
#   %constant_pad_nd_2 : Tensor "f32[4, 2916, 32][93312, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%relu, [0, 0, 0, 25], 0.0), kwargs = {})
#   %view_9 : Tensor "f32[4, 108, 27, 32][93312, 864, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd_2, [4, 108, 27, 32]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_9, 16, -1), kwargs = {})
#   %constant_pad_nd_3 : Tensor "f32[4, 109, 27, 16][47088, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%getitem_3, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_3 : Tensor "f32[4, 108, 27, 16][47088, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_3, 1, 0, -1), kwargs = {})
#   %slice_4 : Tensor "f32[4, 108, 27, 16][47088, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_3, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_1 : Tensor "f32[4, 108, 54, 16][93312, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_3, %slice_4], 2), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[4, 108, 27, 1, 16][93312, 864, 32, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 3), kwargs = {})
#   %add_4 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1, %unsqueeze_1), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[4, 108, 1, 54, 16][93312, 864, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_1, 2), kwargs = {})
#   %add_5 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %unsqueeze_2), kwargs = {})
#   return %add_5
triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_expand_gather_relu_slice_split_unsqueeze_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_expand_gather_relu_slice_split_unsqueeze_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_expand_gather_relu_slice_split_unsqueeze_view_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_expand_gather_relu_slice_split_unsqueeze_view_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10077696
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x5 = ((xindex // 16) % 157464)
    x0 = (xindex % 16)
    x7 = (xindex % 2519424)
    x9 = ((xindex // 864) % 2916)
    x4 = xindex // 2519424
    x1 = ((xindex // 16) % 54)
    x3 = ((xindex // 23328) % 108)
    x11 = xindex
    tmp0 = tl.load(in_ptr0 + (x5), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x7), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([XBLOCK], 147456, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 147456)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 147456")
    tmp6 = tl.load(in_ptr1 + (x0 + 16*tmp4), xmask)
    tmp8 = tmp6 + tmp7
    tmp9 = x9
    tmp10 = tl.full([1], 2891, tl.int64)
    tmp11 = tmp9 < tmp10
    tmp12 = tl.load(in_ptr3 + (x0 + 32*x9 + 92512*x4), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.full([1], 0, tl.int32)
    tmp14 = triton_helpers.maximum(tmp13, tmp12)
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp11, tmp14, tmp15)
    tmp17 = tmp8 + tmp16
    tmp18 = x1
    tmp19 = tl.full([1], 0, tl.int64)
    tmp20 = tmp18 >= tmp19
    tmp21 = tl.full([1], 27, tl.int64)
    tmp22 = tmp18 < tmp21
    tmp23 = (-1) + x3
    tmp24 = tl.full([1], 0, tl.int64)
    tmp25 = tmp23 >= tmp24
    tmp26 = tmp25 & tmp22
    tmp27 = (-27) + 27*x3 + (x1)
    tmp28 = tl.full([1], 2891, tl.int64)
    tmp29 = tmp27 < tmp28
    tmp30 = tmp29 & tmp26
    tmp31 = tl.load(in_ptr3 + ((-848) + x0 + 32*(x1) + 864*x3 + 92512*x4), tmp30 & xmask, eviction_policy='evict_last', other=0.0)
    tmp32 = tl.full([1], 0, tl.int32)
    tmp33 = triton_helpers.maximum(tmp32, tmp31)
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp30, tmp33, tmp34)
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp26, tmp35, tmp36)
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp22, tmp37, tmp38)
    tmp40 = tmp18 >= tmp21
    tmp41 = tl.full([1], 54, tl.int64)
    tmp42 = tmp18 < tmp41
    tmp43 = x3
    tmp44 = tl.full([1], 0, tl.int64)
    tmp45 = tmp43 >= tmp44
    tmp46 = tmp45 & tmp40
    tmp47 = 27*x3 + ((-27) + x1)
    tmp48 = tl.full([1], 2891, tl.int64)
    tmp49 = tmp47 < tmp48
    tmp50 = tmp49 & tmp46
    tmp51 = tl.load(in_ptr3 + (16 + x0 + 32*((-27) + x1) + 864*x3 + 92512*x4), tmp50 & xmask, eviction_policy='evict_last', other=0.0)
    tmp52 = tl.full([1], 0, tl.int32)
    tmp53 = triton_helpers.maximum(tmp52, tmp51)
    tmp54 = tl.full(tmp53.shape, 0.0, tmp53.dtype)
    tmp55 = tl.where(tmp50, tmp53, tmp54)
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp46, tmp55, tmp56)
    tmp58 = tl.full(tmp57.shape, 0.0, tmp57.dtype)
    tmp59 = tl.where(tmp40, tmp57, tmp58)
    tmp60 = tl.where(tmp22, tmp39, tmp59)
    tmp61 = tmp17 + tmp60
    tl.store(out_ptr0 + (x11), tmp61, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/4r/c4riwnkipbcs7gdeamendtavbu24lzimdhwypai5ut3rmwjappdv.py
# Topologically Sorted Source Nodes: [input_3, input_4, le_1], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
# Source node to ATen node mapping:
#   input_3 => view_11
#   input_4 => relu_1
#   le_1 => le_1
# Graph fragment:
#   %mm_1 : Tensor "f32[629856, 16][16, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %relu_1 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=relu_1]
#   %view_11 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [4, 108, 27, 54, 16]), kwargs = {})
#   %relu_1 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_11,), kwargs = {})
#   %le_1 : Tensor "b8[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_1, 0), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_relu_threshold_backward_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 141087744}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_threshold_backward_5(in_out_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10077696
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


# kernel path: /tmp/mf_real_inductor_3857048/pj/cpjkn2657hhhpd4xwze6uvhpz2sau4q434bl74veknsjsaqqvsq4.py
# Topologically Sorted Source Nodes: [input_7, atompair_feats_3], Original ATen: [aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   atompair_feats_3 => add_6
#   input_7 => view_15
# Graph fragment:
#   %mm_3 : Tensor "f32[629856, 16][16, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %add_5 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=add_5]
#   %view_15 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [4, 108, 27, 54, 16]), kwargs = {})
#   %add_6 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_15, %add_5), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 161243136}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_6(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10077696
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
        assert_size_stride(primals_1, (1, 2891), (2891, 1))
        assert_size_stride(primals_2, (1, 384, 384, 16), (2359296, 6144, 16, 1))
        assert_size_stride(primals_3, (1, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1))
        assert_size_stride(primals_4, (4, 2891, 128), (370048, 128, 1))
        assert_size_stride(primals_5, (128, ), (1, ))
        assert_size_stride(primals_6, (128, ), (1, ))
        assert_size_stride(primals_7, (128, 32), (32, 1))
        assert_size_stride(primals_8, (16, 16), (16, 1))
        assert_size_stride(primals_9, (16, 16), (16, 1))
        assert_size_stride(primals_10, (16, 16), (16, 1))
        assert_size_stride(primals_11, (1, 2891), (2891, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf14 = empty_strided_cuda((1, 108, 27, 54), (157464, 1458, 54, 1), torch.bool)
            # Topologically Sorted Source Nodes: [t_8, t_9, t_10, getitem_20, getitem_21, t_11, getitem_22, getitem_23, windowed_mask], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat, aten.unsqueeze, aten.eq]
            # [Provenance debug handles] triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_0.run(primals_11, buf14, 2916, 54, stream=stream0)
            del primals_11
            buf0 = empty_strided_cuda((1, 157464), (157472, 1), torch.int64)
            # Topologically Sorted Source Nodes: [t, t_1, row_indices, col_indices, t_2, getitem, getitem_1, t_3, broadcast_tensors, pack, pack_1, mul, rowcol_indices], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_1.run(primals_1, buf0, 157464, stream=stream0)
            del primals_1
            buf1 = empty_strided_cuda((4, 2891, 1), (2912, 1, 1), torch.float32)
            buf2 = empty_strided_cuda((4, 2891, 1), (2912, 1, 11648), torch.float32)
            buf4 = reinterpret_tensor(buf2, (4, 2891, 1), (2912, 1, 1), 0); del buf2  # reuse
            buf5 = empty_strided_cuda((4, 2891, 128), (370048, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm], Original ATen: [aten.native_layer_norm]
            # [Provenance debug handles] triton_red_fused_native_layer_norm_2:3
            stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_2.run(buf4, primals_4, primals_5, primals_6, buf1, buf5, 11564, 128, stream=stream0)
            del primals_6
            buf6 = empty_strided_cuda((11564, 32), (32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm, input_1], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:4
            extern_kernels.mm(reinterpret_tensor(buf5, (11564, 128), (128, 1), 0), primals_7, out=buf6)
            buf17 = empty_strided_cuda((4, 2891, 32), (92544, 32, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_1, input_2, le_2], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_threshold_backward_3:5
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_threshold_backward_3.run(buf6, buf17, 370048, stream=stream0)
            buf7 = empty_strided_cuda((4, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [rowcol_indices_1, pack_2, pairwise_repr_cond, unpack, atompair_feats, input_1, input_2, t_4, t_5, chunk, t_6, getitem_16, getitem_17, t_7, getitem_18, atompair_feats_1, getitem_19, atompair_feats_2], Original ATen: [aten.unsqueeze, aten.expand, aten.view, aten.gather, aten.add, aten._unsafe_view, aten.relu, aten.constant_pad_nd, aten.split, aten.slice, aten.cat]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_expand_gather_relu_slice_split_unsqueeze_view_4:6
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_expand_gather_relu_slice_split_unsqueeze_view_4.run(buf0, primals_2, primals_3, buf6, buf7, 10077696, stream=stream0)
            del buf6
            del primals_2
            del primals_3
            buf8 = empty_strided_cuda((629856, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_3], Original ATen: [aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:7
            extern_kernels.mm(reinterpret_tensor(buf7, (629856, 16), (16, 1), 0), reinterpret_tensor(primals_8, (16, 16), (1, 16), 0), out=buf8)
            buf9 = reinterpret_tensor(buf8, (4, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1), 0); del buf8  # reuse
            buf16 = empty_strided_cuda((4, 108, 27, 54, 16), (2529792, 23424, 864, 16, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_3, input_4, le_1], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_threshold_backward_5:8
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_threshold_backward_5.run(buf9, buf16, 10077696, stream=stream0)
            buf10 = empty_strided_cuda((629856, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_3, input_4, input_5], Original ATen: [aten._unsafe_view, aten.relu, aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:9
            extern_kernels.mm(reinterpret_tensor(buf9, (629856, 16), (16, 1), 0), reinterpret_tensor(primals_9, (16, 16), (1, 16), 0), out=buf10)
            buf11 = reinterpret_tensor(buf10, (4, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1), 0); del buf10  # reuse
            buf15 = empty_strided_cuda((4, 108, 27, 54, 16), (2529792, 23424, 864, 16, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_5, input_6, le], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_threshold_backward_5:10
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_threshold_backward_5.run(buf11, buf15, 10077696, stream=stream0)
            buf12 = empty_strided_cuda((629856, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_5, input_6, input_7], Original ATen: [aten._unsafe_view, aten.relu, aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:11
            extern_kernels.mm(reinterpret_tensor(buf11, (629856, 16), (16, 1), 0), reinterpret_tensor(primals_10, (16, 16), (1, 16), 0), out=buf12)
            buf13 = reinterpret_tensor(buf12, (4, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [input_7, atompair_feats_3], Original ATen: [aten._unsafe_view, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_6:12
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_6.run(buf13, buf7, 10077696, stream=stream0)
        return (buf14, buf13, primals_4, primals_5, primals_7, primals_8, primals_9, primals_10, reinterpret_tensor(buf0, (1, 157464, 1), (157464, 1, 1), 0), buf1, buf4, reinterpret_tensor(buf7, (629856, 16), (16, 1), 0), reinterpret_tensor(buf9, (629856, 16), (16, 1), 0), reinterpret_tensor(buf11, (629856, 16), (16, 1), 0), buf15, buf16, buf17, reinterpret_tensor(buf5, (128, 11564), (1, 128), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 2891), (2891, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((1, 384, 384, 16), (2359296, 6144, 16, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((4, 2891, 128), (370048, 128, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((128, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_11 = rand_strided((1, 2891), (2891, 1), device='cuda:0', dtype=torch.int64)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
