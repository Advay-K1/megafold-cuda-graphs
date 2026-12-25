# AOT ID: ['9_forward']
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


# kernel path: /tmp/mf_real_inductor_3855572/x3/cx3fnfta5pvrlhovxnahye4yrrx32v4fmnswubwnctj4qgasci6p.py
# Topologically Sorted Source Nodes: [mask, mask_1, mask_2, mask_3, getitem_4, getitem_5, mask_4], Original ATen: [aten.ones, aten.constant_pad_nd, aten.view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   getitem_4 => slice_5
#   getitem_5 => slice_6
#   mask => full_default
#   mask_1 => constant_pad_nd_3
#   mask_2 => view_3
#   mask_3 => constant_pad_nd_6
#   mask_4 => cat_2
# Graph fragment:
#   %full_default : Tensor "b8[1, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 3136], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %constant_pad_nd_3 : Tensor "b8[1, 3159][3159, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%full_default, [0, 23], 0.0), kwargs = {})
#   %view_3 : Tensor "b8[1, 117, 27][3159, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd_3, [1, 117, 27]), kwargs = {})
#   %constant_pad_nd_6 : Tensor "b8[1, 118, 27][3186, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_3, [0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_5 : Tensor "b8[1, 117, 27][3186, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_6, 1, 0, -1), kwargs = {})
#   %slice_6 : Tensor "b8[1, 117, 27][3186, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_6, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_2 : Tensor "b8[1, 117, 54][6318, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_5, %slice_6], -1), kwargs = {})
#   return %cat_2
triton_poi_fused_cat_constant_pad_nd_ones_slice_view_0 = async_compile.triton('triton_poi_fused_cat_constant_pad_nd_ones_slice_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_constant_pad_nd_ones_slice_view_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 12636}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_constant_pad_nd_ones_slice_view_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6318
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 54)
    x1 = xindex // 54
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 27, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = (-1) + x1
    tmp6 = tl.full([1], 0, tl.int64)
    tmp7 = tmp5 >= tmp6
    tmp8 = tmp7 & tmp4
    tmp9 = (-27) + 27*x1 + (x0)
    tmp10 = tl.full([1], 3136, tl.int64)
    tmp11 = tmp9 < tmp10
    tmp12 = tmp11 & tmp8
    tmp13 = tl.full([1], True, tl.int1)
    tmp14 = tl.full(tmp13.shape, False, tmp13.dtype)
    tmp15 = tl.where(tmp12, tmp13, tmp14)
    tmp16 = tl.full(tmp15.shape, False, tmp15.dtype)
    tmp17 = tl.where(tmp8, tmp15, tmp16)
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp4, tmp17, tmp18)
    tmp20 = tmp0 >= tmp3
    tmp21 = tl.full([1], 54, tl.int64)
    tmp22 = tmp0 < tmp21
    tmp23 = x1
    tmp24 = tl.full([1], 0, tl.int64)
    tmp25 = tmp23 >= tmp24
    tmp26 = tmp25 & tmp20
    tmp27 = 27*x1 + ((-27) + x0)
    tmp28 = tl.full([1], 3136, tl.int64)
    tmp29 = tmp27 < tmp28
    tmp30 = tmp29 & tmp26
    tmp31 = tl.full([1], True, tl.int1)
    tmp32 = tl.full(tmp31.shape, False, tmp31.dtype)
    tmp33 = tl.where(tmp30, tmp31, tmp32)
    tmp34 = tl.full(tmp33.shape, False, tmp33.dtype)
    tmp35 = tl.where(tmp26, tmp33, tmp34)
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp20, tmp35, tmp36)
    tmp38 = tl.where(tmp4, tmp19, tmp37)
    tl.store(out_ptr0 + (x2), tmp38, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/b6/cb662wuod6uugio5j527pnptgdgg2paq6cik4fm26tue6upctafw.py
# Topologically Sorted Source Nodes: [k, k_1, k_2, getitem, getitem_1, k_3], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   getitem => slice_1
#   getitem_1 => slice_2
#   k => constant_pad_nd_1
#   k_1 => view_1
#   k_2 => constant_pad_nd_4
#   k_3 => cat
# Graph fragment:
#   %primals_3 : Tensor "bf16[1, 4, 3136, 64][256, 64, 512, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %constant_pad_nd_1 : Tensor "bf16[1, 4, 3159, 64][808704, 202176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_3, [0, 0, 0, 23], 0.0), kwargs = {})
#   %view_1 : Tensor "bf16[1, 4, 117, 27, 64][808704, 202176, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd_1, [1, 4, 117, 27, 64]), kwargs = {})
#   %constant_pad_nd_4 : Tensor "bf16[1, 4, 118, 27, 64][815616, 203904, 1728, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_1, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "bf16[1, 4, 117, 27, 64][815616, 203904, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_4, 2, 0, -1), kwargs = {})
#   %slice_2 : Tensor "bf16[1, 4, 117, 27, 64][815616, 203904, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_4, 2, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "bf16[1, 4, 117, 54, 64][1617408, 404352, 3456, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], -2), kwargs = {})
#   return %cat
triton_poi_fused_cat_constant_pad_nd_slice_view_1 = async_compile.triton('triton_poi_fused_cat_constant_pad_nd_slice_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_constant_pad_nd_slice_view_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 8075264}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_constant_pad_nd_slice_view_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1617408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 64) % 54)
    x3 = xindex // 13824
    x0 = (xindex % 64)
    x2 = ((xindex // 3456) % 4)
    x5 = (xindex % 3456)
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 27, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = (-1) + x3
    tmp6 = tl.full([1], 0, tl.int64)
    tmp7 = tmp5 >= tmp6
    tmp8 = tmp7 & tmp4
    tmp9 = (-27) + 27*x3 + (x1)
    tmp10 = tl.full([1], 3136, tl.int64)
    tmp11 = tmp9 < tmp10
    tmp12 = tmp11 & tmp8
    tmp13 = tl.load(in_ptr0 + ((-13824) + x0 + 64*x2 + 512*(x1) + 13824*x3), tmp12 & xmask, other=0.0).to(tl.float32)
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp8, tmp13, tmp14)
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp4, tmp15, tmp16)
    tmp18 = tmp0 >= tmp3
    tmp19 = tl.full([1], 54, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = x3
    tmp22 = tl.full([1], 0, tl.int64)
    tmp23 = tmp21 >= tmp22
    tmp24 = tmp23 & tmp18
    tmp25 = 27*x3 + ((-27) + x1)
    tmp26 = tl.full([1], 3136, tl.int64)
    tmp27 = tmp25 < tmp26
    tmp28 = tmp27 & tmp24
    tmp29 = tl.load(in_ptr0 + (x0 + 64*x2 + 512*((-27) + x1) + 13824*x3), tmp28 & xmask, other=0.0).to(tl.float32)
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp24, tmp29, tmp30)
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp18, tmp31, tmp32)
    tmp34 = tl.where(tmp4, tmp17, tmp33)
    tl.store(out_ptr0 + (x5 + 3456*x3 + 404352*x2), tmp34, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/aq/caqmvpufxbqhda4rz5qa7oi3fi3ihhocf6blsfdstu66li77iiz7.py
# Topologically Sorted Source Nodes: [q, q_1, q_2], Original ATen: [aten.constant_pad_nd, aten.view, aten.mul]
# Source node to ATen node mapping:
#   q => constant_pad_nd
#   q_1 => view
#   q_2 => mul
# Graph fragment:
#   %primals_1 : Tensor "bf16[1, 4, 3136, 64][256, 64, 256, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %constant_pad_nd : Tensor "bf16[1, 4, 3159, 64][808704, 202176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_1, [0, 0, 0, 23], 0.0), kwargs = {})
#   %view : Tensor "bf16[1, 4, 117, 27, 64][808704, 202176, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd, [1, 4, 117, 27, 64]), kwargs = {})
#   %mul : Tensor "bf16[1, 4, 117, 27, 64][808704, 202176, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view, 0.125), kwargs = {})
#   return %mul
triton_poi_fused_constant_pad_nd_mul_view_2 = async_compile.triton('triton_poi_fused_constant_pad_nd_mul_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_mul_view_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4840448}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_mul_view_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 808704
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 64) % 3159)
    x0 = (xindex % 64)
    x2 = xindex // 202176
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 3136, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x0 + 64*x2 + 256*x1), tmp2 & xmask, other=0.0).to(tl.float32)
    tmp4 = 0.125
    tmp5 = tmp3 * tmp4
    tl.store(out_ptr0 + (x3), tmp5, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/5d/c5dopmqfsntm4hxwvb7eb3fhy4thrbu6mzckuk7xgghm7a7fhozq.py
# Topologically Sorted Source Nodes: [sim, sim_1, getitem_6, invert, sim_2], Original ATen: [aten.view, aten.permute, aten.add, aten.unsqueeze, aten.bitwise_not, aten.masked_fill]
# Source node to ATen node mapping:
#   getitem_6 => unsqueeze_2, unsqueeze_3
#   invert => bitwise_not
#   sim => permute_4, view_6, view_7
#   sim_1 => add
#   sim_2 => full_default_1, where
# Graph fragment:
#   %cat_2 : Tensor "b8[1, 117, 54][6400, 54, 1]cuda:0" = PlaceHolder[target=cat_2]
#   %bmm : Tensor "bf16[468, 27, 54][1458, 54, 1]cuda:0" = PlaceHolder[target=bmm]
#   %primals_2 : Tensor "bf16[1, 4, 117, 27, 54][682344, 1, 5832, 216, 4]cuda:0" = PlaceHolder[target=primals_2]
#   %view_6 : Tensor "bf16[4, 117, 27, 1, 1, 54][170586, 1458, 54, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [4, 117, 27, 1, 1, 54]), kwargs = {})
#   %permute_4 : Tensor "bf16[1, 4, 117, 27, 54, 1][54, 170586, 1458, 54, 1, 54]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_6, [4, 0, 1, 2, 5, 3]), kwargs = {})
#   %view_7 : Tensor "bf16[1, 4, 117, 27, 54][54, 170586, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_4, [1, 4, 117, 27, 54]), kwargs = {})
#   %add : Tensor "bf16[1, 4, 117, 27, 54][54, 170586, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_7, %primals_2), kwargs = {})
#   %unsqueeze_2 : Tensor "b8[1, 1, 117, 54][6318, 6318, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_2, 1), kwargs = {})
#   %unsqueeze_3 : Tensor "b8[1, 1, 117, 1, 54][6318, 6318, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 3), kwargs = {})
#   %bitwise_not : Tensor "b8[1, 1, 117, 1, 54][6318, 6318, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_3,), kwargs = {})
#   %full_default_1 : Tensor "bf16[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.3895313892515355e+38), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "bf16[1, 4, 117, 27, 54][170586, 170586, 1458, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default_1, %add), kwargs = {})
#   return %where
triton_poi_fused_add_bitwise_not_masked_fill_permute_unsqueeze_view_3 = async_compile.triton('triton_poi_fused_add_bitwise_not_masked_fill_permute_unsqueeze_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4, 'x': 262144}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr0': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_bitwise_not_masked_fill_permute_unsqueeze_view_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 682344, 'x': 4100382}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_bitwise_not_masked_fill_permute_unsqueeze_view_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4
    xnumel = 170586
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = (xindex % 54)
    x3 = xindex // 1458
    x4 = xindex
    y0 = yindex
    x5 = (xindex % 1458)
    tmp0 = tl.load(in_ptr0 + (x1 + 54*x3), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tl.load(in_ptr1 + (x4 + 170586*y0), xmask & ymask, eviction_policy='evict_last').to(tl.float32)
    tmp3 = tl.load(in_ptr2 + (y0 + 4*x4), xmask & ymask, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0 == 0
    tmp4 = tmp2 + tmp3
    tmp5 = -3.3895313892515355e+38
    tmp6 = tl.where(tmp1, tmp5, tmp4)
    tl.store(out_ptr0 + (x5 + 1472*x3 + 172224*y0), tmp6, xmask & ymask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/nr/cnr4zdpzyzspcjnwgajcsaanb5wk2bdma3nce5lysvkezo3gkhec.py
# Topologically Sorted Source Nodes: [attn, , out], Original ATen: [aten._to_copy, prims.prepare_softmax_online, aten.sub, aten.exp, aten._softmax]
# Source node to ATen node mapping:
#    => exp_default, prepare_softmax_online_default, sub_tensor
#   attn => convert_element_type_2, div
#   out => convert_element_type_3
# Graph fragment:
#   %where : Tensor "bf16[1, 4, 117, 27, 54][688896, 172224, 1472, 54, 1]cuda:0" = PlaceHolder[target=where]
#   %getitem : Tensor "f32[1, 4, 117, 27, 1][12672, 3168, 27, 1, 1]cuda:0" = PlaceHolder[target=getitem]
#   %getitem_1 : Tensor "f32[1, 4, 117, 27, 1][12672, 3168, 27, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %convert_element_type_2 : Tensor "f32[1, 4, 117, 27, 54][170586, 170586, 1458, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%where, torch.float32), kwargs = {})
#   %prepare_softmax_online_default : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%convert_element_type_2, -1), kwargs = {})
#   %sub_tensor : Tensor "f32[1, 4, 117, 27, 54][170586, 170586, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_2, %getitem), kwargs = {})
#   %exp_default : Tensor "f32[1, 4, 117, 27, 54][682344, 170586, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor,), kwargs = {})
#   %div : Tensor "f32[1, 4, 117, 27, 54][682344, 170586, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default, %getitem_1), kwargs = {})
#   %convert_element_type_3 : Tensor "bf16[1, 4, 117, 27, 54][682344, 170586, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%div, torch.bfloat16), kwargs = {})
#   return %getitem,%getitem_1,%convert_element_type_3
triton_per_fused__softmax__to_copy_exp_prepare_softmax_online_sub_4 = async_compile.triton('triton_per_fused__softmax__to_copy_exp_prepare_softmax_online_sub_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16384, 'r0_': 64},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__softmax__to_copy_exp_prepare_softmax_online_sub_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 202176, 'r0_': 4094064}}
)
@triton.jit
def triton_per_fused__softmax__to_copy_exp_prepare_softmax_online_sub_4(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 12636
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
    r0_3 = r0_index
    x0 = (xindex % 27)
    x4 = xindex // 27
    x2 = xindex // 3159
    x5 = (xindex % 3159)
    tmp0 = tl.load(in_ptr0 + (r0_3 + 54*x0 + 1472*x4), r0_mask & xmask, other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, float("-inf"))
    tmp7 = triton_helpers.max2(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = tmp2 - tmp7
    tmp9 = libdevice.exp(tmp8)
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = tmp1 - tmp7
    tmp15 = libdevice.exp(tmp14)
    tmp16 = (tmp15 / tmp13)
    tmp17 = tmp16.to(tl.float32)
    tl.store(out_ptr2 + (r0_3 + 54*x0 + 1472*x4), tmp17, r0_mask & xmask)
    tl.store(out_ptr0 + (x5 + 3168*x2), tmp7, xmask)
    tl.store(out_ptr1 + (x5 + 3168*x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/2z/c2z4cjhsenhcvwksqlksi2pgjijyrlbgsfn4kicogqteqy7wwpbt.py
# Topologically Sorted Source Nodes: [gates], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   gates => convert_element_type_6
# Graph fragment:
#   %primals_7 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %convert_element_type_6 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_7, torch.bfloat16), kwargs = {})
#   return %convert_element_type_6
triton_poi_fused__to_copy_5 = async_compile.triton('triton_poi_fused__to_copy_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_5', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3211264}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/nt/cntxpppiipx32wqfmudkltfitcypkm34avipunoolzh44vj47kqj.py
# Topologically Sorted Source Nodes: [gates], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   gates => convert_element_type_7
# Graph fragment:
#   %primals_5 : Tensor "f32[256, 128][128, 1]cuda:0" = PlaceHolder[target=primals_5]
#   %convert_element_type_7 : Tensor "bf16[256, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_5, torch.bfloat16), kwargs = {})
#   return %convert_element_type_7
triton_poi_fused__to_copy_6 = async_compile.triton('triton_poi_fused__to_copy_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 262144}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/2f/c2fotrpgip6m7isxjagd5vhec52pmw6fg3o2zrxovhcrvaq2txzm.py
# Topologically Sorted Source Nodes: [gates], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   gates => convert_element_type_8
# Graph fragment:
#   %primals_6 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=primals_6]
#   %convert_element_type_8 : Tensor "bf16[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_6, torch.bfloat16), kwargs = {})
#   return %convert_element_type_8
triton_poi_fused__to_copy_7 = async_compile.triton('triton_poi_fused__to_copy_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_7', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2048}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_7(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 256
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/be/cbewckp5gy7awm2hd5wxwdrpl7uctcpimtfk7npctxm54coyd5ax.py
# Topologically Sorted Source Nodes: [out, out_1, out_2, tensor, tensor_1, gates, sigmoid, out_3], Original ATen: [aten.view, aten.permute, aten.slice, aten.clone, aten._unsafe_view, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   gates => view_15
#   out => permute_9, view_10, view_11
#   out_1 => view_12
#   out_2 => slice_7
#   out_3 => mul_1
#   sigmoid => sigmoid
#   tensor => permute_10
#   tensor_1 => clone, view_13
# Graph fragment:
#   %bmm_1 : Tensor "bf16[468, 27, 64][1728, 64, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %clone : Tensor "bf16[1, 3136, 4, 64][802816, 256, 64, 1]cuda:0" = PlaceHolder[target=clone]
#   %addmm : Tensor "bf16[3136, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_10 : Tensor "bf16[4, 117, 27, 1, 1, 64][202176, 1728, 64, 64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [4, 117, 27, 1, 1, 64]), kwargs = {})
#   %permute_9 : Tensor "bf16[1, 4, 117, 27, 64, 1][64, 202176, 1728, 64, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [4, 0, 1, 2, 5, 3]), kwargs = {})
#   %view_11 : Tensor "bf16[1, 4, 117, 27, 64][64, 202176, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_9, [1, 4, 117, 27, 64]), kwargs = {})
#   %view_12 : Tensor "bf16[1, 4, 3159, 64][64, 202176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [1, 4, 3159, 64]), kwargs = {})
#   %slice_7 : Tensor "bf16[1, 4, 3136, 64][64, 202176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_12, 2, 0, 3136), kwargs = {})
#   %permute_10 : Tensor "bf16[1, 3136, 4, 64][64, 64, 202176, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%slice_7, [0, 2, 1, 3]), kwargs = {})
#   %clone : Tensor "bf16[1, 3136, 4, 64][802816, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_10,), kwargs = {memory_format: torch.contiguous_format})
#   %view_13 : Tensor "bf16[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 3136, 256]), kwargs = {})
#   %view_15 : Tensor "bf16[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3136, 256]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_15,), kwargs = {})
#   %mul_1 : Tensor "bf16[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_13, %sigmoid), kwargs = {})
#   return %clone,%mul_1
triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_slice_view_8 = async_compile.triton('triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_slice_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr0': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_slice_view_8', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 11239424}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_slice_view_8(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 802816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 4)
    x2 = xindex // 256
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*x2 + 202176*x1), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x3), None).to(tl.float32)
    tmp2 = tl.sigmoid(tmp1)
    tmp3 = tmp0 * tmp2
    tl.store(out_ptr0 + (x3), tmp0, None)
    tl.store(out_ptr1 + (x3), tmp3, None)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8 = args
        args.clear()
        assert_size_stride(primals_1, (1, 4, 3136, 64), (256, 64, 256, 1))
        assert_size_stride(primals_2, (1, 4, 117, 27, 54), (682344, 1, 5832, 216, 4))
        assert_size_stride(primals_3, (1, 4, 3136, 64), (256, 64, 512, 1))
        assert_size_stride(primals_4, (1, 4, 3136, 64), (256, 64, 512, 1))
        assert_size_stride(primals_5, (256, 128), (128, 1))
        assert_size_stride(primals_6, (256, ), (1, ))
        assert_size_stride(primals_7, (1, 3136, 128), (401408, 128, 1))
        assert_size_stride(primals_8, (128, 256), (256, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 117, 54), (6400, 54, 1), torch.bool)
            # Topologically Sorted Source Nodes: [mask, mask_1, mask_2, mask_3, getitem_4, getitem_5, mask_4], Original ATen: [aten.ones, aten.constant_pad_nd, aten.view, aten.slice, aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_constant_pad_nd_ones_slice_view_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_constant_pad_nd_ones_slice_view_0.run(buf0, 6318, stream=stream0)
            buf1 = empty_strided_cuda((1, 4, 117, 54, 64), (1617408, 404352, 3456, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [k, k_1, k_2, getitem, getitem_1, k_3], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_constant_pad_nd_slice_view_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_constant_pad_nd_slice_view_1.run(primals_3, buf1, 1617408, stream=stream0)
            del primals_3
            buf2 = empty_strided_cuda((1, 4, 117, 27, 64), (808704, 202176, 1728, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [q, q_1, q_2], Original ATen: [aten.constant_pad_nd, aten.view, aten.mul]
            # [Provenance debug handles] triton_poi_fused_constant_pad_nd_mul_view_2:3
            stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_mul_view_2.run(primals_1, buf2, 808704, stream=stream0)
            del primals_1
            buf3 = empty_strided_cuda((468, 27, 54), (1458, 54, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [q, k, q_1, k_1, k_2, getitem, getitem_1, k_3, q_2, sim], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat, aten.mul, aten.unsqueeze, aten.permute, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:4
            extern_kernels.bmm(reinterpret_tensor(buf2, (468, 27, 64), (1728, 64, 1), 0), reinterpret_tensor(buf1, (468, 64, 54), (3456, 1, 64), 0), out=buf3)
            buf4 = empty_strided_cuda((1, 4, 117, 27, 54), (688896, 172224, 1472, 54, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [sim, sim_1, getitem_6, invert, sim_2], Original ATen: [aten.view, aten.permute, aten.add, aten.unsqueeze, aten.bitwise_not, aten.masked_fill]
            # [Provenance debug handles] triton_poi_fused_add_bitwise_not_masked_fill_permute_unsqueeze_view_3:5
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_bitwise_not_masked_fill_permute_unsqueeze_view_3.run(buf0, buf3, primals_2, buf4, 4, 170586, stream=stream0)
            del buf3
            del primals_2
            buf5 = empty_strided_cuda((1, 4, 117, 27, 1), (12672, 3168, 27, 1, 1), torch.float32)
            buf6 = empty_strided_cuda((1, 4, 117, 27, 1), (12672, 3168, 27, 1, 1), torch.float32)
            buf7 = empty_strided_cuda((1, 4, 117, 27, 54), (688896, 172224, 1472, 54, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [attn, , out], Original ATen: [aten._to_copy, prims.prepare_softmax_online, aten.sub, aten.exp, aten._softmax]
            # [Provenance debug handles] triton_per_fused__softmax__to_copy_exp_prepare_softmax_online_sub_4:6
            stream0 = get_raw_stream(0)
            triton_per_fused__softmax__to_copy_exp_prepare_softmax_online_sub_4.run(buf4, buf5, buf6, buf7, 12636, 54, stream=stream0)
            buf8 = empty_strided_cuda((1, 4, 117, 54, 64), (1617408, 404352, 3456, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [v, v_1, v_2, getitem_2, getitem_3, v_3], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_constant_pad_nd_slice_view_1:7
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_constant_pad_nd_slice_view_1.run(primals_4, buf8, 1617408, stream=stream0)
            del primals_4
            buf9 = empty_strided_cuda((468, 27, 64), (1728, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [v, v_1, v_2, getitem_2, getitem_3, v_3, attn, , out], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat, aten._to_copy, aten.sub, aten.exp, aten._softmax, aten.unsqueeze, aten.permute, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:8
            extern_kernels.bmm(reinterpret_tensor(buf7, (468, 27, 54), (1472, 54, 1), 0), reinterpret_tensor(buf8, (468, 54, 64), (3456, 64, 1), 0), out=buf9)
            buf11 = empty_strided_cuda((1, 3136, 128), (401408, 128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [gates], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_5:9
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_5.run(primals_7, buf11, 401408, stream=stream0)
            del primals_7
            buf12 = empty_strided_cuda((256, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [gates], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_6:10
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_6.run(primals_5, buf12, 32768, stream=stream0)
            del primals_5
            buf13 = empty_strided_cuda((256, ), (1, ), torch.bfloat16)
            # Topologically Sorted Source Nodes: [gates], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_7:11
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_7.run(primals_6, buf13, 256, stream=stream0)
            del primals_6
            buf14 = empty_strided_cuda((3136, 256), (256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [gates], Original ATen: [aten._to_copy, aten.view, aten.t, aten.addmm]
            # [Provenance debug handles] extern_kernels.addmm:12
            extern_kernels.addmm(buf13, reinterpret_tensor(buf11, (3136, 128), (128, 1), 0), reinterpret_tensor(buf12, (128, 256), (1, 128), 0), alpha=1, beta=1, out=buf14)
            del buf13
            buf10 = empty_strided_cuda((1, 3136, 4, 64), (802816, 256, 64, 1), torch.bfloat16)
            buf16 = empty_strided_cuda((1, 3136, 256), (802816, 256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [out, out_1, out_2, tensor, tensor_1, gates, sigmoid, out_3], Original ATen: [aten.view, aten.permute, aten.slice, aten.clone, aten._unsafe_view, aten.sigmoid, aten.mul]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_slice_view_8:13
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_slice_view_8.run(buf9, buf14, buf10, buf16, 802816, stream=stream0)
            del buf9
            buf15 = empty_strided_cuda((256, 128), (1, 256), torch.bfloat16)
            # Topologically Sorted Source Nodes: [linear_1], Original ATen: [aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_6:14
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_6.run(primals_8, buf15, 32768, stream=stream0)
            del primals_8
            buf17 = empty_strided_cuda((3136, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [out, out_1, out_2, tensor, tensor_1, gates, sigmoid, out_3, linear_1], Original ATen: [aten.view, aten.permute, aten.slice, aten.clone, aten._unsafe_view, aten.sigmoid, aten.mul, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:15
            extern_kernels.mm(reinterpret_tensor(buf16, (3136, 256), (256, 1), 0), buf15, out=buf17)
        return (reinterpret_tensor(buf17, (1, 3136, 128), (401408, 128, 1), 0), buf0, buf4, buf5, buf6, reinterpret_tensor(buf10, (1, 3136, 256), (802816, 256, 1), 0), reinterpret_tensor(buf11, (3136, 128), (128, 1), 0), buf14, reinterpret_tensor(buf16, (3136, 256), (256, 1), 0), reinterpret_tensor(buf15, (128, 256), (256, 1), 0), buf12, reinterpret_tensor(buf7, (468, 54, 27), (1472, 1, 54), 0), reinterpret_tensor(buf8, (468, 64, 54), (3456, 1, 64), 0), reinterpret_tensor(buf2, (468, 64, 27), (1728, 1, 64), 0), reinterpret_tensor(buf1, (468, 54, 64), (3456, 64, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 4, 3136, 64), (256, 64, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_2 = rand_strided((1, 4, 117, 27, 54), (682344, 1, 5832, 216, 4), device='cuda:0', dtype=torch.bfloat16)
    primals_3 = rand_strided((1, 4, 3136, 64), (256, 64, 512, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_4 = rand_strided((1, 4, 3136, 64), (256, 64, 512, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_5 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((1, 3136, 128), (401408, 128, 1), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((128, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
