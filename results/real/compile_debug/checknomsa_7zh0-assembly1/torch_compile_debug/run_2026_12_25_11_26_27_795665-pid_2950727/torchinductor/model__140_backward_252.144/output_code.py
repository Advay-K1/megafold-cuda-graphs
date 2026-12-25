# AOT ID: ['140_backward']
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


# kernel path: /tmp/mf_real_inductor_3857048/w4/cw4fv6gnedlqq3rxhdod6zbvbutszn6ntxms4twtkpwa5lrfghs5.py
# Topologically Sorted Source Nodes: [div_1, ne_3, distogram_loss_1, where_4, , where_5, mul_1, sum_6], Original ATen: [aten.nll_loss2d_backward, aten.nll_loss2d_forward, aten.arange, aten.view, aten.expand, aten.eq, aten.scalar_tensor, aten.where, aten._log_softmax_backward_data]
# Source node to ATen node mapping:
#    => eq_tensor, expand_default, iota_default, scalar_tensor_default, scalar_tensor_default_1, view_default, where_self
#   distogram_loss_1 => full_default_4, full_default_5
#   div_1 => div_1
#   mul_1 => mul_1
#   ne_3 => ne_3
#   sum_6 => sum_6
#   where_4 => where_4
#   where_5 => where_5
# Graph fragment:
#   %unsqueeze_8 : Tensor "i64[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0" = PlaceHolder[target=unsqueeze_8]
#   %tangents_1 : Tensor "f32[][]cuda:0" = PlaceHolder[target=tangents_1]
#   %convert_element_type_2 : Tensor "f32[][]cuda:0" = PlaceHolder[target=convert_element_type_2]
#   %div_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%tangents_1, %convert_element_type_2), kwargs = {})
#   %ne_3 : Tensor "b8[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.ne.Scalar](args = (%unsqueeze_8, -1), kwargs = {})
#   %full_default_4 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_4 : Tensor "i64[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne_3, %unsqueeze_8, %full_default_4), kwargs = {})
#   %iota_default : Tensor "i64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (64,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %view_default : Tensor "i64[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%iota_default, [1, 64, 1, 1]), kwargs = {})
#   %expand_default : Tensor "i64[1, 64, 384, 384][147456, 0, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%where_4, [1, 64, 384, 384]), kwargs = {})
#   %eq_tensor : Tensor "b8[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%expand_default, %view_default), kwargs = {})
#   %scalar_tensor_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scalar_tensor.default](args = (0,), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0})
#   %scalar_tensor_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scalar_tensor.default](args = (-1.0,), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0})
#   %where_self : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_tensor, %scalar_tensor_default_1, %scalar_tensor_default), kwargs = {})
#   %full_default_5 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_5 : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne_3, %div_1, %full_default_5), kwargs = {})
#   %mul_1 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_self, %where_5), kwargs = {})
#   %sum_6 : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_1, [1], True), kwargs = {})
#   return %sum_6
triton_per_fused__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_0 = async_compile.triton('triton_per_fused__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2359296, 'r0_': 0}}
)
@triton.jit
def triton_per_fused__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (0))
    tmp11 = tl.broadcast_to(tmp10, [1, 1])
    tmp12 = tl.load(in_ptr2 + (0))
    tmp13 = tl.broadcast_to(tmp12, [1, 1])
    tmp1 = tl.full([1, 1], -1, tl.int64)
    tmp2 = tmp0 != tmp1
    tmp3 = tl.full([1, 1], 0, tl.int64)
    tmp4 = tl.where(tmp2, tmp0, tmp3)
    tmp5 = r0_1
    tmp6 = tmp4 == tmp5
    tmp7 = -1.0
    tmp8 = 0.0
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tmp14 = (tmp11 / tmp13)
    tmp15 = tl.where(tmp2, tmp14, tmp8)
    tmp16 = tmp9 * tmp15
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.sum(tmp17, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp19, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/fu/cfu6elq7u4uz7edakkle3wxkunuqtkrslv7mhtmur7yt7ddh46qi.py
# Topologically Sorted Source Nodes: [div_1, ne_3, distogram_loss_1, where_4, , where_5, mul_1, exp_1, mul_2, sub_2], Original ATen: [aten.nll_loss2d_backward, aten.nll_loss2d_forward, aten.arange, aten.view, aten.expand, aten.eq, aten.scalar_tensor, aten.where, aten._log_softmax, aten._log_softmax_backward_data]
# Source node to ATen node mapping:
#    => eq_tensor, expand_default, iota_default, scalar_tensor_default, scalar_tensor_default_1, view_default, where_self
#   distogram_loss_1 => clone, full_default_4, full_default_5, sub, sub_1
#   div_1 => div_1
#   exp_1 => exp_1
#   mul_1 => mul_1
#   mul_2 => mul_2
#   ne_3 => ne_3
#   sub_2 => sub_2
#   where_4 => where_4
#   where_5 => where_5
# Graph fragment:
#   %unsqueeze_8 : Tensor "i64[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0" = PlaceHolder[target=unsqueeze_8]
#   %tangents_1 : Tensor "f32[][]cuda:0" = PlaceHolder[target=tangents_1]
#   %convert_element_type_2 : Tensor "f32[][]cuda:0" = PlaceHolder[target=convert_element_type_2]
#   %primals_3 : Tensor "f32[1, 64, 384, 384][64, 1, 24576, 64]cuda:0" = PlaceHolder[target=primals_3]
#   %amax : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0" = PlaceHolder[target=amax]
#   %log : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0" = PlaceHolder[target=log]
#   %sum_6 : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0" = PlaceHolder[target=sum_6]
#   %div_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%tangents_1, %convert_element_type_2), kwargs = {})
#   %ne_3 : Tensor "b8[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.ne.Scalar](args = (%unsqueeze_8, -1), kwargs = {})
#   %full_default_4 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_4 : Tensor "i64[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne_3, %unsqueeze_8, %full_default_4), kwargs = {})
#   %iota_default : Tensor "i64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (64,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %view_default : Tensor "i64[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%iota_default, [1, 64, 1, 1]), kwargs = {})
#   %expand_default : Tensor "i64[1, 64, 384, 384][147456, 0, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%where_4, [1, 64, 384, 384]), kwargs = {})
#   %eq_tensor : Tensor "b8[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%expand_default, %view_default), kwargs = {})
#   %scalar_tensor_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scalar_tensor.default](args = (0,), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0})
#   %scalar_tensor_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scalar_tensor.default](args = (-1.0,), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0})
#   %where_self : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_tensor, %scalar_tensor_default_1, %scalar_tensor_default), kwargs = {})
#   %full_default_5 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_5 : Tensor "f32[1, 1, 384, 384][147456, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne_3, %div_1, %full_default_5), kwargs = {})
#   %mul_1 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_self, %where_5), kwargs = {})
#   %clone : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%primals_3,), kwargs = {memory_format: torch.contiguous_format})
#   %sub : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %amax), kwargs = {})
#   %sub_1 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub, %log), kwargs = {})
#   %exp_1 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_1,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%exp_1, %sum_6), kwargs = {})
#   %sub_2 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_1, %mul_2), kwargs = {})
#   return %sub_2
triton_poi_fused__log_softmax__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_1 = async_compile.triton('triton_poi_fused__log_softmax__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 262144}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__log_softmax__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 37748736, 'x': 78446592}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__log_softmax__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 64
    xnumel = 147456
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = tl.full([XBLOCK], True, tl.int1)[None, :]
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (0))
    tmp11 = tl.broadcast_to(tmp10, [1, 1])
    tmp12 = tl.load(in_ptr2 + (0))
    tmp13 = tl.broadcast_to(tmp12, [1, 1])
    tmp17 = tl.load(in_ptr3 + (y0 + 64*x1), ymask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr4 + (x1), None, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr5 + (x1), None, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr6 + (x1), None, eviction_policy='evict_last')
    tmp1 = tl.full([1, 1], -1, tl.int64)
    tmp2 = tmp0 != tmp1
    tmp3 = tl.full([1, 1], 0, tl.int64)
    tmp4 = tl.where(tmp2, tmp0, tmp3)
    tmp5 = y0
    tmp6 = tmp4 == tmp5
    tmp7 = -1.0
    tmp8 = 0.0
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tmp14 = (tmp11 / tmp13)
    tmp15 = tl.where(tmp2, tmp14, tmp8)
    tmp16 = tmp9 * tmp15
    tmp19 = tmp17 - tmp18
    tmp21 = tmp19 - tmp20
    tmp22 = libdevice.exp(tmp21)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp16 - tmp24
    tl.store(out_ptr0 + (x1 + 147456*y0), tmp25, ymask)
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
        primals_3, amax, log, convert_element_type_2, unsqueeze_8, tangents_1 = args
        args.clear()
        assert_size_stride(primals_3, (1, 64, 384, 384), (64, 1, 24576, 64))
        assert_size_stride(amax, (1, 1, 384, 384), (147456, 147456, 384, 1))
        assert_size_stride(log, (1, 1, 384, 384), (147456, 147456, 384, 1))
        assert_size_stride(convert_element_type_2, (), ())
        assert_size_stride(unsqueeze_8, (1, 1, 384, 384), (147456, 147456, 384, 1))
        assert_size_stride(tangents_1, (), ())
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 1, 384, 384), (147456, 147456, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [div_1, ne_3, distogram_loss_1, where_4, , where_5, mul_1, sum_6], Original ATen: [aten.nll_loss2d_backward, aten.nll_loss2d_forward, aten.arange, aten.view, aten.expand, aten.eq, aten.scalar_tensor, aten.where, aten._log_softmax_backward_data]
            # [Provenance debug handles] triton_per_fused__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_0:8
            stream0 = get_raw_stream(0)
            triton_per_fused__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_0.run(unsqueeze_8, tangents_1, convert_element_type_2, buf0, 147456, 64, stream=stream0)
            buf1 = empty_strided_cuda((1, 64, 384, 384), (9437184, 147456, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [div_1, ne_3, distogram_loss_1, where_4, , where_5, mul_1, exp_1, mul_2, sub_2], Original ATen: [aten.nll_loss2d_backward, aten.nll_loss2d_forward, aten.arange, aten.view, aten.expand, aten.eq, aten.scalar_tensor, aten.where, aten._log_softmax, aten._log_softmax_backward_data]
            # [Provenance debug handles] triton_poi_fused__log_softmax__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_1:9
            stream0 = get_raw_stream(0)
            triton_poi_fused__log_softmax__log_softmax_backward_data_arange_eq_expand_nll_loss2d_backward_nll_loss2d_forward_scalar_tensor_view_where_1.run(unsqueeze_8, tangents_1, convert_element_type_2, primals_3, amax, log, buf0, buf1, 64, 147456, stream=stream0)
            del amax
            del buf0
            del convert_element_type_2
            del log
            del primals_3
            del tangents_1
            del unsqueeze_8
        return (None, None, buf1, None, None, None, None, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_3 = rand_strided((1, 64, 384, 384), (64, 1, 24576, 64), device='cuda:0', dtype=torch.float32)
    amax = rand_strided((1, 1, 384, 384), (147456, 147456, 384, 1), device='cuda:0', dtype=torch.float32)
    log = rand_strided((1, 1, 384, 384), (147456, 147456, 384, 1), device='cuda:0', dtype=torch.float32)
    convert_element_type_2 = rand_strided((), (), device='cuda:0', dtype=torch.float32)
    unsqueeze_8 = rand_strided((1, 1, 384, 384), (147456, 147456, 384, 1), device='cuda:0', dtype=torch.int64)
    tangents_1 = rand_strided((), (), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_3, amax, log, convert_element_type_2, unsqueeze_8, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
