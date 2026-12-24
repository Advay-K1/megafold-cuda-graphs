# AOT ID: ['14_backward']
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


# kernel path: /tmp/mf_prof_inductor_3844005/7s/c7s2ozkitpgoekojsoz3r7d7pvwea2nhlvd3zdykdj4zmkw2eidh.py
# Topologically Sorted Source Nodes: [full], Original ATen: [aten.new_zeros]
# Source node to ATen node mapping:
#   full => full_default
# Graph fragment:
#   %full_default : Tensor "f32[1, 129, 129, 27, 54, 16][388201248, 3009312, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 129, 129, 27, 54, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %index_put
triton_poi_fused_new_zeros_0 = async_compile.triton('triton_poi_fused_new_zeros_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 536870912}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_new_zeros_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3105609984}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_new_zeros_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 388201248
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/3t/c3ti6yqgipacfrcozgra2wvypb65fbfuo6u7mmw2oproczeigsku.py
# Topologically Sorted Source Nodes: [convert_element_type, full, index_put], Original ATen: [aten._to_copy, aten.new_zeros, aten.index_put]
# Source node to ATen node mapping:
#   convert_element_type => convert_element_type
#   full => full_default
#   index_put => index_put
# Graph fragment:
#   %tangents_3 : Tensor "f32[1, 129, 27, 54, 16][3009312, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_3]
#   %iota : Tensor "i64[129][1]cuda:0" = PlaceHolder[target=iota]
#   %index_put : Tensor "f32[1, 129, 129, 27, 54, 16][388201248, 3009312, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=index_put]
#   %convert_element_type : Tensor "bf16[1, 129, 27, 54, 16][3009312, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%tangents_3, torch.bfloat16), kwargs = {})
#   %full_default : Tensor "f32[1, 129, 129, 27, 54, 16][388201248, 3009312, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 129, 129, 27, 54, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %index_put : Tensor "f32[1, 129, 129, 27, 54, 16][388201248, 3009312, 23328, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index_put_.default](args = (%full_default, [None, %iota, %iota], %tangents_3, True), kwargs = {})
#   return %convert_element_type,%buf2
triton_poi_fused__to_copy_index_put_new_zeros_1 = async_compile.triton('triton_poi_fused__to_copy_index_put_new_zeros_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'out_ptr0': '*bf16', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_index_put_new_zeros_1', 'mutated_arg_names': ['out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 2, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_index_put_new_zeros_1(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3009312
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    x2 = xindex // 23328
    x1 = (xindex % 23328)
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tl.load(in_ptr1 + (x2), xmask, eviction_policy='evict_last')
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tl.full([XBLOCK], 129, tl.int32)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp2 < 0
    tmp6 = tl.where(tmp5, tmp4, tmp2)
    tl.device_assert(((0 <= tmp6) & (tmp6 < 129)) | ~(xmask), "index out of bounds: 0 <= tmp6 < 129")
    tl.store(out_ptr0 + (x0), tmp1, xmask)
    tl.atomic_add(out_ptr1 + (x1 + 3032640*tmp6), tmp0, xmask, sem='relaxed')
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/ai/cai7jfxddp7fo5p7k2w6ol4bskrn4v4dxe4r6mkwrj6inmmaz5lp.py
# Topologically Sorted Source Nodes: [full_3], Original ATen: [aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   full_3 => full_default_4
# Graph fragment:
#   %full_default_4 : Tensor "f32[11, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([11, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %index_put_1
triton_poi_fused_embedding_dense_backward_2 = async_compile.triton('triton_poi_fused_embedding_dense_backward_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_embedding_dense_backward_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1408}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/a5/ca5ycdbdavews4ozchrjrsxjglchhqtlyvlj2yg5cbhypueeaalx.py
# Topologically Sorted Source Nodes: [slice_4, slice_5, full_1, _generalized_scatter, _generalized_scatter_1, add_2, constant_pad_nd_2, permute_1, clone_2, view_4, constant_pad_nd_3, eq_1, unsqueeze, scalar_tensor, where, full_3, index_put_1], Original ATen: [aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.permute, aten.clone, aten._unsafe_view, aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_2 => add_2
#   clone_2 => clone_2
#   constant_pad_nd_2 => constant_pad_nd_2
#   constant_pad_nd_3 => constant_pad_nd_3
#   eq_1 => eq_1
#   full_1 => full_default_1
#   full_3 => full_default_4
#   index_put_1 => index_put_1
#   permute_1 => permute_1
#   scalar_tensor => full_default_3
#   slice_4 => slice_4
#   slice_5 => slice_5
#   unsqueeze => unsqueeze
#   view_4 => view_4
#   where => where
# Graph fragment:
#   %primals_2 : Tensor "i64[1, 3481, 3481][12117361, 3481, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %buf2 : Tensor "f32[1, 129, 129, 27, 54, 16][388201248, 3009312, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=buf2]
#   %index_put_1 : Tensor "f32[11, 16][16, 1]cuda:0" = PlaceHolder[target=index_put_1]
#   %slice_4 : Tensor "f32[1, 129, 129, 27, 27, 16][388201248, 3009312, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%index_put, 4, 0, 27), kwargs = {})
#   %slice_5 : Tensor "f32[1, 129, 129, 27, 27, 16][388201248, 3009312, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%index_put, 4, 27, 54), kwargs = {})
#   %full_default_1 : Tensor "f32[1, 129, 130, 27, 27, 16][195605280, 1516320, 11664, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 129, 130, 27, 27, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[1, 129, 130, 27, 27, 16][195605280, 1516320, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_1, %slice_5, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[1, 129, 130, 27, 27, 16][195605280, 1516320, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_1, %slice_4, 2, 0, -1), kwargs = {})
#   %add_2 : Tensor "f32[1, 129, 130, 27, 27, 16][195605280, 1516320, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %constant_pad_nd_2 : Tensor "f32[1, 129, 129, 27, 27, 16][194100624, 1504656, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_2, [0, 0, 0, 0, 0, 0, -1, 0]), kwargs = {})
#   %permute_1 : Tensor "f32[1, 129, 27, 129, 27, 16][194100624, 1504656, 432, 11664, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%constant_pad_nd_2, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 129, 27, 129, 27, 16][194100624, 1504656, 55728, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_1,), kwargs = {memory_format: torch.contiguous_format})
#   %view_4 : Tensor "f32[1, 3483, 3483, 16][194100624, 55728, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 3483, 3483, 16]), kwargs = {})
#   %constant_pad_nd_3 : Tensor "f32[1, 3481, 3481, 16][193877776, 55696, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_4, [0, 0, 0, -2, 0, -2]), kwargs = {})
#   %eq_1 : Tensor "b8[1, 3481, 3481][12117361, 3481, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%primals_2, -1), kwargs = {})
#   %unsqueeze : Tensor "b8[1, 3481, 3481, 1][12117361, 3481, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%eq_1, -1), kwargs = {})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 3481, 3481, 16][193877776, 55696, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze, %full_default_3, %constant_pad_nd_3), kwargs = {})
#   %full_default_4 : Tensor "f32[11, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([11, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %index_put_1 : Tensor "f32[11, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index_put_.default](args = (%full_default_4, [%primals_2], %where, True), kwargs = {})
#   return %buf4
triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_embedding_dense_backward_permute_slice_slice_backward_3 = async_compile.triton('triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_embedding_dense_backward_permute_slice_slice_backward_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 268435456}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_embedding_dense_backward_permute_slice_slice_backward_3', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_embedding_dense_backward_permute_slice_slice_backward_3(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 193877776
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex // 16
    x2 = xindex // 55696
    x1 = ((xindex // 16) % 3481)
    x0 = (xindex % 16)
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([XBLOCK], 11, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 11)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 11")
    tmp6 = tl.full([1], -1, tl.int64)
    tmp7 = tmp0 == tmp6
    tmp8 = x2
    tmp9 = tl.full([1], 3483, tl.int64)
    tmp10 = tmp8 < tmp9
    tmp11 = x1
    tmp12 = tmp11 < tmp9
    tmp13 = tmp10 & tmp12
    tmp14 = 1 + (x1 // 27)
    tmp15 = tl.full([1], 0, tl.int64)
    tmp16 = tmp14 >= tmp15
    tmp17 = tmp16 & tmp13
    tmp18 = 1 + (x1 // 27)
    tmp19 = tl.full([1], 1, tl.int64)
    tmp20 = tmp18 >= tmp19
    tmp21 = tmp20 & tmp17
    tmp22 = tl.load(in_ptr1 + (432 + x0 + 16*((x1 % 27)) + 864*((x2 % 27)) + 23328*(x1 // 27) + 3009312*(x2 // 27)), tmp21 & xmask, other=0.0)
    tmp23 = 0.0
    tmp24 = tl.where(tmp20, tmp22, tmp23)
    tmp25 = tl.full([1], 129, tl.int64)
    tmp26 = tmp18 < tmp25
    tmp27 = tmp26 & tmp17
    tmp28 = tl.load(in_ptr1 + (23328 + x0 + 16*((x1 % 27)) + 864*((x2 % 27)) + 23328*(x1 // 27) + 3009312*(x2 // 27)), tmp27 & xmask, other=0.0)
    tmp29 = tl.where(tmp26, tmp28, tmp23)
    tmp30 = tmp24 + tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp17, tmp30, tmp31)
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp13, tmp32, tmp33)
    tmp35 = 0.0
    tmp36 = tl.where(tmp7, tmp35, tmp34)
    tl.atomic_add(out_ptr0 + (x0 + 16*tmp4), tmp36, xmask, sem='relaxed')
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/5x/c5xd7x625u25m4sh4oed5w3idotfaqh6qthsxd4jdsgcs76vwnk2.py
# Topologically Sorted Source Nodes: [full_4], Original ATen: [aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   full_4 => full_default_6
# Graph fragment:
#   %full_default_6 : Tensor "f32[47, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([47, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %index_put_2
triton_poi_fused_embedding_dense_backward_4 = async_compile.triton('triton_poi_fused_embedding_dense_backward_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_embedding_dense_backward_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 48128}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_4(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6016
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3844005/kr/ckruzn6zk4mvjs6gin62mahyl7md6mqgmmiasfuhps5zjn6l6wd6.py
# Topologically Sorted Source Nodes: [scalar_tensor, convert_element_type_1, eq_2, unsqueeze_1, where_1, full_4, index_put_2], Original ATen: [aten.embedding_dense_backward, aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_1 => convert_element_type_1
#   eq_2 => eq_2
#   full_4 => full_default_6
#   index_put_2 => index_put_2
#   scalar_tensor => full_default_3
#   unsqueeze_1 => unsqueeze_1
#   where_1 => where_1
# Graph fragment:
#   %tangents_2 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0" = PlaceHolder[target=tangents_2]
#   %primals_1 : Tensor "i64[1, 3481][3481, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %index_put_2 : Tensor "f32[47, 128][128, 1]cuda:0" = PlaceHolder[target=index_put_2]
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %convert_element_type_1 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%tangents_2, torch.bfloat16), kwargs = {})
#   %eq_2 : Tensor "b8[1, 3481][3481, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%primals_1, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[1, 3481, 1][3481, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%eq_2, -1), kwargs = {})
#   %where_1 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_1, %full_default_3, %tangents_2), kwargs = {})
#   %full_default_6 : Tensor "f32[47, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([47, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %index_put_2 : Tensor "f32[47, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index_put_.default](args = (%full_default_6, [%primals_1], %where_1, True), kwargs = {})
#   return %convert_element_type_1,%buf7
triton_poi_fused__to_copy_embedding_dense_backward_5 = async_compile.triton('triton_poi_fused__to_copy_embedding_dense_backward_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'out_ptr0': '*bf16', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_embedding_dense_backward_5', 'mutated_arg_names': ['out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 2, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_embedding_dense_backward_5(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 445568
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    x2 = xindex // 128
    x1 = (xindex % 128)
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tl.load(in_ptr1 + (x2), xmask, eviction_policy='evict_last')
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tl.full([XBLOCK], 47, tl.int32)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp2 < 0
    tmp6 = tl.where(tmp5, tmp4, tmp2)
    tl.device_assert(((0 <= tmp6) & (tmp6 < 47)) | ~(xmask), "index out of bounds: 0 <= tmp6 < 47")
    tmp8 = tl.full([1], -1, tl.int64)
    tmp9 = tmp2 == tmp8
    tmp10 = 0.0
    tmp11 = tl.where(tmp9, tmp10, tmp0)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
    tl.atomic_add(out_ptr1 + (x1 + 128*tmp6), tmp11, xmask, sem='relaxed')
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
        primals_1, primals_2, iota, tangents_1, tangents_2, tangents_3 = args
        args.clear()
        assert_size_stride(primals_1, (1, 3481), (3481, 1))
        assert_size_stride(primals_2, (1, 3481, 3481), (12117361, 3481, 1))
        assert_size_stride(iota, (129, ), (1, ))
        assert_size_stride(tangents_1, (384, 384), (384, 1))
        assert_size_stride(tangents_2, (1, 3481, 128), (445568, 128, 1))
        assert_size_stride(tangents_3, (1, 129, 27, 54, 16), (3009312, 23328, 864, 16, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf1 = empty_strided_cuda((1, 129, 129, 27, 54, 16), (388201248, 3009312, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [full], Original ATen: [aten.new_zeros]
            # [Provenance debug handles] triton_poi_fused_new_zeros_0:251
            stream0 = get_raw_stream(0)
            triton_poi_fused_new_zeros_0.run(buf1, 388201248, stream=stream0)
            buf0 = empty_strided_cuda((1, 129, 27, 54, 16), (3009312, 23328, 864, 16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [convert_element_type, full, index_put], Original ATen: [aten._to_copy, aten.new_zeros, aten.index_put]
            # [Provenance debug handles] triton_poi_fused__to_copy_index_put_new_zeros_1:252
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_index_put_new_zeros_1.run(tangents_3, iota, buf0, buf1, 3009312, stream=stream0)
            del iota
            del tangents_3
            buf3 = empty_strided_cuda((11, 16), (16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [full_3], Original ATen: [aten.embedding_dense_backward]
            # [Provenance debug handles] triton_poi_fused_embedding_dense_backward_2:253
            stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_2.run(buf3, 176, stream=stream0)
            # Topologically Sorted Source Nodes: [slice_4, slice_5, full_1, _generalized_scatter, _generalized_scatter_1, add_2, constant_pad_nd_2, permute_1, clone_2, view_4, constant_pad_nd_3, eq_1, unsqueeze, scalar_tensor, where, full_3, index_put_1], Original ATen: [aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.permute, aten.clone, aten._unsafe_view, aten.embedding_dense_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_embedding_dense_backward_permute_slice_slice_backward_3:254
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_embedding_dense_backward_permute_slice_slice_backward_3.run(primals_2, buf1, buf3, 193877776, stream=stream0)
            del buf1
            del primals_2
            buf6 = empty_strided_cuda((47, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [full_4], Original ATen: [aten.embedding_dense_backward]
            # [Provenance debug handles] triton_poi_fused_embedding_dense_backward_4:255
            stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_4.run(buf6, 6016, stream=stream0)
            buf5 = empty_strided_cuda((1, 3481, 128), (445568, 128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [scalar_tensor, convert_element_type_1, eq_2, unsqueeze_1, where_1, full_4, index_put_2], Original ATen: [aten.embedding_dense_backward, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_embedding_dense_backward_5:256
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_embedding_dense_backward_5.run(tangents_2, primals_1, buf5, buf6, 445568, stream=stream0)
            del primals_1
            del tangents_2
        return (None, None, buf6, buf5, buf3, buf0, None, reinterpret_tensor(tangents_1, (1, 384, 384), (147456, 384, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 3481), (3481, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((1, 3481, 3481), (12117361, 3481, 1), device='cuda:0', dtype=torch.int64)
    iota = rand_strided((129, ), (1, ), device='cuda:0', dtype=torch.int64)
    tangents_1 = rand_strided((384, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    tangents_2 = rand_strided((1, 3481, 128), (445568, 128, 1), device='cuda:0', dtype=torch.float32)
    tangents_3 = rand_strided((1, 129, 27, 54, 16), (3009312, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, iota, tangents_1, tangents_2, tangents_3])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
