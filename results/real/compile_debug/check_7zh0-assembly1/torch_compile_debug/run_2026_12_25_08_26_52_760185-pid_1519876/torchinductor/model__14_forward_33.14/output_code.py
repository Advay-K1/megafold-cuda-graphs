# AOT ID: ['14_forward']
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


# kernel path: /tmp/mf_real_inductor_3855572/3u/c3ufdv2ptljh4jt5ff26qqzozlgp46gvw6db35z4d7r3nhgts22d.py
# Topologically Sorted Source Nodes: [atom_embeds, atom_feats], Original ATen: [aten.embedding, aten.add]
# Source node to ATen node mapping:
#   atom_embeds => embedding
#   atom_feats => add
# Graph fragment:
#   %primals_4 : Tensor "bf16[1, 3024, 128][387072, 128, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_1 : Tensor "i64[1, 3024][3024, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_3 : Tensor "f32[47, 128][128, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %embedding : Tensor "f32[1, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_3, %primals_1), kwargs = {})
#   %add : Tensor "f32[1, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_4, %embedding), kwargs = {})
#   return %add
triton_poi_fused_add_embedding_0 = async_compile.triton('triton_poi_fused_add_embedding_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_embedding_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_embedding_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 387072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 128
    x0 = (xindex % 128)
    tmp0 = tl.load(in_ptr0 + (x2), xmask).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tl.full([XBLOCK], 47, tl.int32)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp2 < 0
    tmp6 = tl.where(tmp5, tmp4, tmp2)
    tl.device_assert(((0 <= tmp6) & (tmp6 < 47)) | ~(xmask), "index out of bounds: 0 <= tmp6 < 47")
    tmp8 = tl.load(in_ptr2 + (x0 + 128*tmp6), xmask)
    tmp9 = tmp1 + tmp8
    tl.store(out_ptr0 + (x2), tmp9, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/hr/chr3tos43vwv7jck52n2x4p7codwvhevwbeooldmtsdrs6x7ct4t.py
# Topologically Sorted Source Nodes: [bond_mask], Original ATen: [aten.eq]
# Source node to ATen node mapping:
#   bond_mask => eq
# Graph fragment:
#   %primals_2 : Tensor "i64[1, 3024, 3024][9144576, 3024, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %eq : Tensor "b8[1, 3024, 3024][9144576, 3024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%primals_2, 1), kwargs = {})
#   return %eq
triton_poi_fused_eq_1 = async_compile.triton('triton_poi_fused_eq_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_eq_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 91445760}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_eq_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9144576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 == tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/aw/caw3rd6e34hoikqahjgolfbjotusr7gsfkc7m7srvqqnsn34g6r5.py
# Topologically Sorted Source Nodes: [n], Original ATen: [aten.arange]
# Source node to ATen node mapping:
#   n => iota
# Graph fragment:
#   %iota : Tensor "i64[112][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (112,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   return %iota
triton_poi_fused_arange_2 = async_compile.triton('triton_poi_fused_arange_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_arange_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1792}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_arange_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 112
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = x0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/dx/cdxfw3kqxmxmsq7riqxj6le544cgwfyao4qzagawfllq7g7vzcka.py
# Topologically Sorted Source Nodes: [atompair_embeds, pairwise_repr_1, t, getitem, getitem_1, t_1, pairwise_repr_2, atompair_feats], Original ATen: [aten.embedding, aten.view, aten.permute, aten.constant_pad_nd, aten.slice, aten.cat, aten.index, aten.add]
# Source node to ATen node mapping:
#   atompair_embeds => embedding_1
#   atompair_feats => add_1
#   getitem => slice_1
#   getitem_1 => slice_2
#   pairwise_repr_1 => permute, view
#   pairwise_repr_2 => index
#   t => constant_pad_nd_1
#   t_1 => cat
# Graph fragment:
#   %primals_6 : Tensor "bf16[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=primals_6]
#   %primals_2 : Tensor "i64[1, 3024, 3024][9144576, 3024, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_5 : Tensor "f32[11, 16][16, 1]cuda:0" = PlaceHolder[target=primals_5]
#   %embedding_1 : Tensor "f32[1, 3024, 3024, 16][146313216, 48384, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_5, %primals_2), kwargs = {})
#   %view : Tensor "f32[1, 112, 27, 112, 27, 16][146313216, 1306368, 48384, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%embedding_1, [1, 112, 27, 112, 27, 16]), kwargs = {})
#   %permute : Tensor "f32[1, 112, 112, 27, 27, 16][146313216, 1306368, 432, 48384, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %constant_pad_nd_1 : Tensor "f32[1, 112, 113, 27, 27, 16][147619584, 1318032, 11664, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute, [0, 0, 0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "f32[1, 112, 112, 27, 27, 16][147619584, 1318032, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 2, 0, -1), kwargs = {})
#   %slice_2 : Tensor "f32[1, 112, 112, 27, 27, 16][147619584, 1318032, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 2, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f32[1, 112, 112, 27, 54, 16][292626432, 2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], -2), kwargs = {})
#   %index : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat, [None, %iota, %iota]), kwargs = {})
#   %add_1 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_6, %index), kwargs = {})
#   return %add_1
triton_poi_fused_add_cat_constant_pad_nd_embedding_index_permute_slice_view_3 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_embedding_index_permute_slice_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_embedding_index_permute_slice_view_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_embedding_index_permute_slice_view_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2612736
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x4 = xindex
    x1 = ((xindex // 16) % 54)
    x3 = xindex // 23328
    x2 = ((xindex // 864) % 27)
    x0 = (xindex % 16)
    tmp0 = tl.load(in_ptr0 + (x4), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = x1
    tmp3 = tl.full([1], 0, tl.int64)
    tmp4 = tmp2 >= tmp3
    tmp5 = tl.full([1], 27, tl.int64)
    tmp6 = tmp2 < tmp5
    tmp7 = (-1) + x3
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp9 & tmp6
    tmp11 = tl.load(in_ptr1 + ((-27) + 3024*x2 + 81675*x3 + (x1)), tmp10 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.full([XBLOCK], 11, tl.int32)
    tmp13 = tmp11 + tmp12
    tmp14 = tmp11 < 0
    tmp15 = tl.where(tmp14, tmp13, tmp11)
    tl.device_assert(((0 <= tl.broadcast_to(tmp15, [XBLOCK])) & (tl.broadcast_to(tmp15, [XBLOCK]) < 11)) | ~(tmp10 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp15, [XBLOCK]) < 11")
    tmp17 = tl.load(in_ptr2 + (x0 + 16*tmp15), tmp10 & xmask, other=0.0)
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp6, tmp17, tmp18)
    tmp20 = tmp2 >= tmp5
    tmp21 = tl.full([1], 54, tl.int64)
    tmp22 = tmp2 < tmp21
    tmp23 = x3
    tmp24 = tl.full([1], 0, tl.int64)
    tmp25 = tmp23 >= tmp24
    tmp26 = tmp25 & tmp20
    tmp27 = tl.load(in_ptr1 + (3024*x2 + 81675*x3 + ((-27) + x1)), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.full([XBLOCK], 11, tl.int32)
    tmp29 = tmp27 + tmp28
    tmp30 = tmp27 < 0
    tmp31 = tl.where(tmp30, tmp29, tmp27)
    tl.device_assert(((0 <= tl.broadcast_to(tmp31, [XBLOCK])) & (tl.broadcast_to(tmp31, [XBLOCK]) < 11)) | ~(tmp26 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp31, [XBLOCK]) < 11")
    tmp33 = tl.load(in_ptr2 + (x0 + 16*tmp31), tmp26 & xmask, other=0.0)
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp20, tmp33, tmp34)
    tmp36 = tl.where(tmp6, tmp19, tmp35)
    tmp37 = tmp1 + tmp36
    tl.store(out_ptr0 + (x4), tmp37, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/66/c66bqcc6pbug2d6e4ir77bmqx6lt7u32lbeovik5dfqcgelblfua.py
# Topologically Sorted Source Nodes: [pack], Original ATen: [aten.view, aten.cat]
# Source node to ATen node mapping:
#   pack => clone, view_1
# Graph fragment:
#   %primals_8 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=primals_8]
#   %view_1 : Tensor "f32[384, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_8, [-1, 384]), kwargs = {})
#   %clone : Tensor "f32[384, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%view_1,), kwargs = {})
#   return %clone
triton_poi_fused_cat_view_4 = async_compile.triton('triton_poi_fused_cat_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_view_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1769472}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 147456
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tl.store(out_ptr0 + (x0), tmp0, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/rt/crtv6vhbp5m4l4q4tsjfqd5nis47gxhfpi4d545gsbeh6k3ne5ni.py
# Topologically Sorted Source Nodes: [pack_1], Original ATen: [aten.view, aten.cat]
# Source node to ATen node mapping:
#   pack_1 => clone_1, view_2
# Graph fragment:
#   %primals_7 : Tensor "b8[1, 384, 4][1536, 4, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %view_2 : Tensor "b8[384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_7, [-1, 4]), kwargs = {})
#   %clone_1 : Tensor "b8[384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%view_2,), kwargs = {})
#   return %clone_1
triton_poi_fused_cat_view_5 = async_compile.triton('triton_poi_fused_cat_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_view_5', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4608}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_view_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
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
        assert_size_stride(primals_1, (1, 3024), (3024, 1))
        assert_size_stride(primals_2, (1, 3024, 3024), (9144576, 3024, 1))
        assert_size_stride(primals_3, (47, 128), (128, 1))
        assert_size_stride(primals_4, (1, 3024, 128), (387072, 128, 1))
        assert_size_stride(primals_5, (11, 16), (16, 1))
        assert_size_stride(primals_6, (1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1))
        assert_size_stride(primals_7, (1, 384, 4), (1536, 4, 1))
        assert_size_stride(primals_8, (1, 384, 384), (147456, 384, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 3024, 128), (387072, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [atom_embeds, atom_feats], Original ATen: [aten.embedding, aten.add]
            # [Provenance debug handles] triton_poi_fused_add_embedding_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_embedding_0.run(primals_4, primals_1, primals_3, buf0, 387072, stream=stream0)
            del primals_3
            del primals_4
            buf1 = empty_strided_cuda((1, 3024, 3024), (9144576, 3024, 1), torch.bool)
            # Topologically Sorted Source Nodes: [bond_mask], Original ATen: [aten.eq]
            # [Provenance debug handles] triton_poi_fused_eq_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_eq_1.run(primals_2, buf1, 9144576, stream=stream0)
            buf2 = empty_strided_cuda((112, ), (1, ), torch.int64)
            # Topologically Sorted Source Nodes: [n], Original ATen: [aten.arange]
            # [Provenance debug handles] triton_poi_fused_arange_2:3
            stream0 = get_raw_stream(0)
            triton_poi_fused_arange_2.run(buf2, 112, stream=stream0)
            buf3 = empty_strided_cuda((1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [atompair_embeds, pairwise_repr_1, t, getitem, getitem_1, t_1, pairwise_repr_2, atompair_feats], Original ATen: [aten.embedding, aten.view, aten.permute, aten.constant_pad_nd, aten.slice, aten.cat, aten.index, aten.add]
            # [Provenance debug handles] triton_poi_fused_add_cat_constant_pad_nd_embedding_index_permute_slice_view_3:4
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_embedding_index_permute_slice_view_3.run(primals_6, primals_2, primals_5, buf3, 2612736, stream=stream0)
            del primals_5
            del primals_6
            buf4 = empty_strided_cuda((384, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [pack], Original ATen: [aten.view, aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_view_4:5
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_view_4.run(primals_8, buf4, 147456, stream=stream0)
            del primals_8
            buf5 = empty_strided_cuda((384, 4), (4, 1), torch.bool)
            # Topologically Sorted Source Nodes: [pack_1], Original ATen: [aten.view, aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_view_5:6
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_view_5.run(primals_7, buf5, 1536, stream=stream0)
            del primals_7
        return (buf5, buf4, buf0, buf3, buf1, primals_1, primals_2, buf2, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 3024), (3024, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((1, 3024, 3024), (9144576, 3024, 1), device='cuda:0', dtype=torch.int64)
    primals_3 = rand_strided((47, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((1, 3024, 128), (387072, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_5 = rand_strided((11, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_7 = rand_strided((1, 384, 4), (1536, 4, 1), device='cuda:0', dtype=torch.bool)
    primals_8 = rand_strided((1, 384, 384), (147456, 384, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
