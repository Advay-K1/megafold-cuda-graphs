# AOT ID: ['15_forward']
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


# kernel path: /tmp/mf_real_inductor_3857048/yc/cycd3xgxqxrsmg7d3eni3xa7jzhie6hvfwyty6tk2b2rfeab26tv.py
# Topologically Sorted Source Nodes: [bond_mask], Original ATen: [aten.eq]
# Source node to ATen node mapping:
#   bond_mask => eq
# Graph fragment:
#   %primals_1 : Tensor "i64[1, 3024, 3024][9144576, 3024, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %eq : Tensor "b8[1, 3024, 3024][9144576, 3024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%primals_1, 1), kwargs = {})
#   return %eq
triton_poi_fused_eq_0 = async_compile.triton('triton_poi_fused_eq_0', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_eq_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 91445760}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_eq_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /tmp/mf_real_inductor_3857048/k7/ck7bm7w32telu4kpljx5emybxts6twodyemrizukfwesjv46juwn.py
# Topologically Sorted Source Nodes: [n], Original ATen: [aten.arange]
# Source node to ATen node mapping:
#   n => iota
# Graph fragment:
#   %iota : Tensor "i64[112][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (112,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   return %iota
triton_poi_fused_arange_1 = async_compile.triton('triton_poi_fused_arange_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_arange_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1792}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_arange_1(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 112
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = x0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/gn/cgn4o4xbb3hdg4qsccju3gixhsnc5lfy7vcuvl3bis7kyyad2fde.py
# Topologically Sorted Source Nodes: [pairwise_repr_1, t, getitem, getitem_1, t_1, pairwise_repr_2, atompair_feats], Original ATen: [aten.view, aten.permute, aten.constant_pad_nd, aten.slice, aten.cat, aten.index, aten.add]
# Source node to ATen node mapping:
#   atompair_feats => add
#   getitem => slice_1
#   getitem_1 => slice_2
#   pairwise_repr_1 => permute, view
#   pairwise_repr_2 => index
#   t => constant_pad_nd_1
#   t_1 => cat
# Graph fragment:
#   %primals_3 : Tensor "bf16[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_2 : Tensor "f32[1, 3024, 3024, 16][146313216, 48384, 16, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %view : Tensor "f32[1, 112, 27, 112, 27, 16][146313216, 1306368, 48384, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_2, [1, 112, 27, 112, 27, 16]), kwargs = {})
#   %permute : Tensor "f32[1, 112, 112, 27, 27, 16][146313216, 1306368, 432, 48384, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %constant_pad_nd_1 : Tensor "f32[1, 112, 113, 27, 27, 16][147619584, 1318032, 11664, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute, [0, 0, 0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "f32[1, 112, 112, 27, 27, 16][147619584, 1318032, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 2, 0, -1), kwargs = {})
#   %slice_2 : Tensor "f32[1, 112, 112, 27, 27, 16][147619584, 1318032, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 2, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f32[1, 112, 112, 27, 54, 16][292626432, 2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], -2), kwargs = {})
#   %index : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat, [None, %iota, %iota]), kwargs = {})
#   %add : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_3, %index), kwargs = {})
#   return %add
triton_poi_fused_add_cat_constant_pad_nd_index_permute_slice_view_2 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_index_permute_slice_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_index_permute_slice_view_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 36578304}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_index_permute_slice_view_2(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2612736
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x4 = xindex
    x1 = ((xindex // 16) % 54)
    x3 = xindex // 23328
    x0 = (xindex % 16)
    x2 = ((xindex // 864) % 27)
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
    tmp11 = tl.load(in_ptr1 + ((-432) + x0 + 16*(x1) + 48384*x2 + 1306800*x3), tmp10 & xmask, other=0.0)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp6, tmp11, tmp12)
    tmp14 = tmp2 >= tmp5
    tmp15 = tl.full([1], 54, tl.int64)
    tmp16 = tmp2 < tmp15
    tmp17 = x3
    tmp18 = tl.full([1], 0, tl.int64)
    tmp19 = tmp17 >= tmp18
    tmp20 = tmp19 & tmp14
    tmp21 = tl.load(in_ptr1 + (x0 + 16*((-27) + x1) + 48384*x2 + 1306800*x3), tmp20 & xmask, other=0.0)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp14, tmp21, tmp22)
    tmp24 = tl.where(tmp6, tmp13, tmp23)
    tmp25 = tmp1 + tmp24
    tl.store(out_ptr0 + (x4), tmp25, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/65/c652pq2hcyi2ddokclf5f4eok7k3qdo2aa756uhb3janv6jdp76s.py
# Topologically Sorted Source Nodes: [pack], Original ATen: [aten.view, aten.cat]
# Source node to ATen node mapping:
#   pack => clone, view_1
# Graph fragment:
#   %primals_5 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=primals_5]
#   %view_1 : Tensor "f32[384, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_5, [-1, 384]), kwargs = {})
#   %clone : Tensor "f32[384, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%view_1,), kwargs = {})
#   return %clone
triton_poi_fused_cat_view_3 = async_compile.triton('triton_poi_fused_cat_view_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_view_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1769472}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_view_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 147456
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tl.store(out_ptr0 + (x0), tmp0, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/lu/cluv4i3hcwgayozq7vvnfpwzegjdcnk6ccvnlkfxp43u6t32tgep.py
# Topologically Sorted Source Nodes: [pack_1], Original ATen: [aten.view, aten.cat]
# Source node to ATen node mapping:
#   pack_1 => clone_1, view_2
# Graph fragment:
#   %primals_4 : Tensor "b8[1, 384, 4][1536, 4, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %view_2 : Tensor "b8[384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_4, [-1, 4]), kwargs = {})
#   %clone_1 : Tensor "b8[384, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%view_2,), kwargs = {})
#   return %clone_1
triton_poi_fused_cat_view_4 = async_compile.triton('triton_poi_fused_cat_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_view_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4608}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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
        primals_1, primals_2, primals_3, primals_4, primals_5 = args
        args.clear()
        assert_size_stride(primals_1, (1, 3024, 3024), (9144576, 3024, 1))
        assert_size_stride(primals_2, (1, 3024, 3024, 16), (146313216, 48384, 16, 1))
        assert_size_stride(primals_3, (1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1))
        assert_size_stride(primals_4, (1, 384, 4), (1536, 4, 1))
        assert_size_stride(primals_5, (1, 384, 384), (147456, 384, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 3024, 3024), (9144576, 3024, 1), torch.bool)
            # Topologically Sorted Source Nodes: [bond_mask], Original ATen: [aten.eq]
            # [Provenance debug handles] triton_poi_fused_eq_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_eq_0.run(primals_1, buf0, 9144576, stream=stream0)
            del primals_1
            buf1 = empty_strided_cuda((112, ), (1, ), torch.int64)
            # Topologically Sorted Source Nodes: [n], Original ATen: [aten.arange]
            # [Provenance debug handles] triton_poi_fused_arange_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_arange_1.run(buf1, 112, stream=stream0)
            buf2 = empty_strided_cuda((1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [pairwise_repr_1, t, getitem, getitem_1, t_1, pairwise_repr_2, atompair_feats], Original ATen: [aten.view, aten.permute, aten.constant_pad_nd, aten.slice, aten.cat, aten.index, aten.add]
            # [Provenance debug handles] triton_poi_fused_add_cat_constant_pad_nd_index_permute_slice_view_2:3
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_index_permute_slice_view_2.run(primals_3, primals_2, buf2, 2612736, stream=stream0)
            del primals_2
            del primals_3
            buf3 = empty_strided_cuda((384, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [pack], Original ATen: [aten.view, aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_view_3:4
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_view_3.run(primals_5, buf3, 147456, stream=stream0)
            del primals_5
            buf4 = empty_strided_cuda((384, 4), (4, 1), torch.bool)
            # Topologically Sorted Source Nodes: [pack_1], Original ATen: [aten.view, aten.cat]
            # [Provenance debug handles] triton_poi_fused_cat_view_4:5
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_view_4.run(primals_4, buf4, 1536, stream=stream0)
            del primals_4
        return (buf4, buf3, buf2, buf0, buf1, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 3024, 3024), (9144576, 3024, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((1, 3024, 3024, 16), (146313216, 48384, 16, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_4 = rand_strided((1, 384, 4), (1536, 4, 1), device='cuda:0', dtype=torch.bool)
    primals_5 = rand_strided((1, 384, 384), (147456, 384, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
