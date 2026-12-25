# AOT ID: ['101_inference']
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


# kernel path: /tmp/mf_real_inductor_3857048/je/cjeoishewltwn3fqprmfgrsub3i2umjw2mkztwfj2sx7s5wpgr4u.py
# Topologically Sorted Source Nodes: [invert, indices, indices_1, seq_arange, seq_arange_1, output_indices], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.view, aten.arange, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.scatter]
# Source node to ATen node mapping:
#   indices => where
#   indices_1 => view
#   invert => bitwise_not
#   output_indices => scatter
#   seq_arange => iota
#   seq_arange_1 => clone, expand, unsqueeze, unsqueeze_1, view_1
# Graph fragment:
#   %arg3_1 : Tensor "i64[1, 3137][3137, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %bitwise_not : Tensor "b8[1, 384, 14][5376, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg1_1,), kwargs = {})
#   %where : Tensor "i64[1, 384, 14][5376, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %arg2_1, %arg0_1), kwargs = {})
#   %view : Tensor "i64[1, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%where, [1, 5376]), kwargs = {})
#   %iota : Tensor "i64[384][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (384,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %expand : Tensor "i64[1, 384, 14][384, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_1, [1, -1, 14]), kwargs = {})
#   %clone : Tensor "i64[1, 384, 14][5376, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "i64[1, 5376][5376, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 5376]), kwargs = {})
#   %scatter : Tensor "i64[1, 3137][3137, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter.src](args = (%arg3_1, 1, %view, %view_1), kwargs = {})
#   return %scatter
triton_poi_fused__unsafe_view_arange_bitwise_not_clone_expand_masked_fill_scatter_unsqueeze_view_0 = async_compile.triton('triton_poi_fused__unsafe_view_arange_bitwise_not_clone_expand_masked_fill_scatter_unsqueeze_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_arange_bitwise_not_clone_expand_masked_fill_scatter_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 75288}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_arange_bitwise_not_clone_expand_masked_fill_scatter_unsqueeze_view_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3137
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/es/cesr6vaaswdnglxidxstmjt2ptakwr4lnrqy6au63w35j6coohgy.py
# Topologically Sorted Source Nodes: [invert, indices], Original ATen: [aten.bitwise_not, aten.masked_fill]
# Source node to ATen node mapping:
#   indices => where
#   invert => bitwise_not
# Graph fragment:
#   %arg1_1 : Tensor "b8[1, 384, 14][5376, 14, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg2_1 : Tensor "i64[][]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg0_1 : Tensor "i64[1, 384, 14][5376, 14, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %bitwise_not : Tensor "b8[1, 384, 14][5376, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg1_1,), kwargs = {})
#   %where : Tensor "i64[1, 384, 14][5376, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %arg2_1, %arg0_1), kwargs = {})
#   return %where
triton_poi_fused_bitwise_not_masked_fill_1 = async_compile.triton('triton_poi_fused_bitwise_not_masked_fill_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_bitwise_not_masked_fill_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 134400}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_not_masked_fill_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 5376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp2 = tl.load(in_ptr1 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (x0), xmask)
    tmp1 = tmp0 == 0
    tmp5 = tl.where(tmp1, tmp3, tmp4)
    tl.store(out_ptr0 + (x0), tmp5, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/cu/ccuth3fihho4urvllioy7zy4qpdkyum3lqczhu7yvnvsg6fvp52w.py
# Topologically Sorted Source Nodes: [seq_arange, seq_arange_1], Original ATen: [aten.arange, aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   seq_arange => iota
#   seq_arange_1 => clone, expand, unsqueeze, unsqueeze_1
# Graph fragment:
#   %iota : Tensor "i64[384][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (384,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %expand : Tensor "i64[1, 384, 14][384, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_1, [1, -1, 14]), kwargs = {})
#   %clone : Tensor "i64[1, 384, 14][5376, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone
triton_poi_fused_arange_clone_expand_unsqueeze_2 = async_compile.triton('triton_poi_fused_arange_clone_expand_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_arange_clone_expand_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 86016}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_arange_clone_expand_unsqueeze_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 5376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 14
    x2 = xindex
    tmp0 = x1
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/k3/ck3opl67rg2l3226kqzuste2xtw5o5kjsw3cazlvwbqt4wc4l7lm.py
# Topologically Sorted Source Nodes: [invert_1, output_1, pack, output_indices_1, output_indices_2, output, unpack], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.view, aten.cat, aten.slice, aten.unsqueeze, aten.expand, aten.gather]
# Source node to ATen node mapping:
#   invert_1 => bitwise_not_1
#   output => gather
#   output_1 => full_default, where_1
#   output_indices_1 => slice_1
#   output_indices_2 => expand_1, unsqueeze_2
#   pack => clone_1, view_2
#   unpack => view_3
# Graph fragment:
#   %arg5_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %buf3 : Tensor  = PlaceHolder[target=buf3]
#   %arg4_1 : Tensor "b8[1, 384][1920, 5]cuda:0" = PlaceHolder[target=arg4_1]
#   %bitwise_not_1 : Tensor "b8[1, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%arg5_1,), kwargs = {})
#   %full_default : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], False), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %view_2 : Tensor "b8[1, 384, 1][1920, 5, 5]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg4_1, [1, 384, 1]), kwargs = {})
#   %clone_1 : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%view_2,), kwargs = {})
#   %slice_1 : Tensor "i64[1, 3136][3137, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%scatter, 1, 0, -1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[1, 3136, 1][3137, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%slice_1, 2), kwargs = {})
#   %expand_1 : Tensor "i64[1, 3136, 1][3137, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_2, [-1, -1, 1]), kwargs = {})
#   %gather : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%clone_1, 1, %expand_1), kwargs = {})
#   %view_3 : Tensor "b8[1, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%gather, [1, 3136]), kwargs = {})
#   %where_1 : Tensor "b8[1, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not_1, %full_default, %view_3), kwargs = {})
#   return %where_1
triton_poi_fused_bitwise_not_cat_expand_gather_masked_fill_slice_unsqueeze_view_3 = async_compile.triton('triton_poi_fused_bitwise_not_cat_expand_gather_masked_fill_slice_unsqueeze_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i64', 'in_ptr2': '*i1', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_bitwise_not_cat_expand_gather_masked_fill_slice_unsqueeze_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_not_cat_expand_gather_masked_fill_slice_unsqueeze_view_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3136
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp2 = tl.load(in_ptr1 + (x0), xmask)
    tmp1 = tmp0 == 0
    tmp3 = tl.full([XBLOCK], 384, tl.int32)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp2 < 0
    tmp6 = tl.where(tmp5, tmp4, tmp2)
    tl.device_assert(((0 <= tmp6) & (tmp6 < 384)) | ~(xmask), "index out of bounds: 0 <= tmp6 < 384")
    tmp8 = tl.load(in_ptr2 + (5*tmp6), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp9 = tl.full([1], False, tl.int1)
    tmp10 = tl.where(tmp1, tmp9, tmp8)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1 = args
        args.clear()
        assert_size_stride(arg0_1, (1, 384, 14), (5376, 14, 1))
        assert_size_stride(arg1_1, (1, 384, 14), (5376, 14, 1))
        assert_size_stride(arg2_1, (), ())
        assert_size_stride(arg3_1, (1, 3137), (3137, 1))
        assert_size_stride(arg4_1, (1, 384), (1920, 5))
        assert_size_stride(arg5_1, (1, 3136), (3136, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 3137), (3152, 1), torch.int64)
            # Topologically Sorted Source Nodes: [invert, indices, indices_1, seq_arange, seq_arange_1, output_indices], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.view, aten.arange, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.scatter]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_arange_bitwise_not_clone_expand_masked_fill_scatter_unsqueeze_view_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_arange_bitwise_not_clone_expand_masked_fill_scatter_unsqueeze_view_0.run(arg3_1, buf0, 3137, stream=stream0)
            del arg3_1
            buf1 = empty_strided_cuda((1, 384, 14), (5376, 14, 1), torch.int64)
            # Topologically Sorted Source Nodes: [invert, indices], Original ATen: [aten.bitwise_not, aten.masked_fill]
            # [Provenance debug handles] triton_poi_fused_bitwise_not_masked_fill_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_not_masked_fill_1.run(arg1_1, arg2_1, arg0_1, buf1, 5376, stream=stream0)
            del arg0_1
            del arg1_1
            del arg2_1
            buf2 = empty_strided_cuda((1, 384, 14), (5376, 14, 1), torch.int64)
            # Topologically Sorted Source Nodes: [seq_arange, seq_arange_1], Original ATen: [aten.arange, aten.unsqueeze, aten.expand, aten.clone]
            # [Provenance debug handles] triton_poi_fused_arange_clone_expand_unsqueeze_2:3
            stream0 = get_raw_stream(0)
            triton_poi_fused_arange_clone_expand_unsqueeze_2.run(buf2, 5376, stream=stream0)
            aten.scatter_.src(buf0,1,reinterpret_tensor(buf1, (1, 5376), (0, 1), 0),reinterpret_tensor(buf2, (1, 5376), (0, 1), 0))
            del buf1
            del buf2
            buf4 = empty_strided_cuda((1, 3136), (3136, 1), torch.bool)
            # Topologically Sorted Source Nodes: [invert_1, output_1, pack, output_indices_1, output_indices_2, output, unpack], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.view, aten.cat, aten.slice, aten.unsqueeze, aten.expand, aten.gather]
            # [Provenance debug handles] triton_poi_fused_bitwise_not_cat_expand_gather_masked_fill_slice_unsqueeze_view_3:4
            stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_not_cat_expand_gather_masked_fill_slice_unsqueeze_view_3.run(arg5_1, buf0, arg4_1, buf4, 3136, stream=stream0)
            del arg4_1
            del arg5_1
            del buf0
        return (buf4, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((1, 384, 14), (5376, 14, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((1, 384, 14), (5376, 14, 1), device='cuda:0', dtype=torch.bool)
    arg2_1 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((1, 3137), (3137, 1), device='cuda:0', dtype=torch.int64)
    arg4_1 = rand_strided((1, 384), (1920, 5), device='cuda:0', dtype=torch.bool)
    arg5_1 = rand_strided((1, 3136), (3136, 1), device='cuda:0', dtype=torch.bool)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
