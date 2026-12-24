# AOT ID: ['8_backward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/m7/cm7bp4wijrsnxjrua7x2jomgquhaix7lxsuledww6v3xl74oxtiw.py
# Topologically Sorted Source Nodes: [permute_5, clone, view_7, permute_6, clone_1, view_8, cat], Original ATen: [aten.permute, aten.clone, aten._unsafe_view, aten.cat]
# Source node to ATen node mapping:
#   cat => cat
#   clone => clone
#   clone_1 => clone_1
#   permute_5 => permute_5
#   permute_6 => permute_6
#   view_7 => view_7
#   view_8 => view_8
# Graph fragment:
#   %tangents_2 : Tensor "bf16[1, 4, 3481, 64][891136, 222784, 64, 1]cuda:0" = PlaceHolder[target=tangents_2]
#   %tangents_3 : Tensor "bf16[1, 4, 3481, 64][891136, 222784, 64, 1]cuda:0" = PlaceHolder[target=tangents_3]
#   %permute_5 : Tensor "bf16[1, 3481, 4, 64][891136, 64, 222784, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%tangents_3, [0, 2, 1, 3]), kwargs = {})
#   %clone : Tensor "bf16[1, 3481, 4, 64][891136, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_5,), kwargs = {memory_format: torch.contiguous_format})
#   %view_7 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 3481, 256]), kwargs = {})
#   %permute_6 : Tensor "bf16[1, 3481, 4, 64][891136, 64, 222784, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%tangents_2, [0, 2, 1, 3]), kwargs = {})
#   %clone_1 : Tensor "bf16[1, 3481, 4, 64][891136, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_6,), kwargs = {memory_format: torch.contiguous_format})
#   %view_8 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_1, [1, 3481, 256]), kwargs = {})
#   %cat : Tensor "bf16[1, 3481, 512][1782272, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_8, %view_7], 2), kwargs = {})
#   return %cat
triton_poi_fused__unsafe_view_cat_clone_permute_0 = async_compile.triton('triton_poi_fused__unsafe_view_cat_clone_permute_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_cat_clone_permute_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 8911360}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_clone_permute_0(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1782272
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 512)
    x1 = xindex // 512
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 256, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (64*x1 + 222784*((((x0) // 64) % 4)) + (((x0) % 64))), tmp4 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 512, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (64*x1 + 222784*(((((-256) + x0) // 64) % 4)) + ((((-256) + x0) % 64))), tmp6 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tl.store(out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/vw/cvwrqnhzpva5aqrgdr7ruoxi4wiakilqhfrggs5ydinapzrmqy7n.py
# Topologically Sorted Source Nodes: [permute_5, clone, view_7, permute_6, clone_1, view_8, cat, view_10, permute_8, ], Original ATen: [aten.permute, aten.clone, aten._unsafe_view, aten.cat, aten.view, aten.t, aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default
#   cat => cat
#   clone => clone
#   clone_1 => clone_1
#   permute_5 => permute_5
#   permute_6 => permute_6
#   permute_8 => permute_8
#   view_10 => view_10
#   view_7 => view_7
#   view_8 => view_8
# Graph fragment:
#   %cat : Tensor "bf16[1, 3481, 512][1782272, 512, 1]cuda:0" = PlaceHolder[target=cat]
#   %permute_5 : Tensor "bf16[1, 3481, 4, 64][891136, 64, 222784, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%tangents_3, [0, 2, 1, 3]), kwargs = {})
#   %clone : Tensor "bf16[1, 3481, 4, 64][891136, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_5,), kwargs = {memory_format: torch.contiguous_format})
#   %view_7 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 3481, 256]), kwargs = {})
#   %permute_6 : Tensor "bf16[1, 3481, 4, 64][891136, 64, 222784, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%tangents_2, [0, 2, 1, 3]), kwargs = {})
#   %clone_1 : Tensor "bf16[1, 3481, 4, 64][891136, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_6,), kwargs = {memory_format: torch.contiguous_format})
#   %view_8 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_1, [1, 3481, 256]), kwargs = {})
#   %cat : Tensor "bf16[1, 3481, 512][1782272, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_8, %view_7], 2), kwargs = {})
#   %view_10 : Tensor "bf16[3481, 512][512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [3481, 512]), kwargs = {})
#   %permute_8 : Tensor "bf16[512, 3481][1, 512]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [1, 0]), kwargs = {})
#   %constant_pad_nd_default : Tensor "bf16[512, 3488][3488, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_8, [0, 7, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default
triton_poi_fused__unsafe_view_cat_clone_mm_permute_t_view_1 = async_compile.triton('triton_poi_fused__unsafe_view_cat_clone_mm_permute_t_view_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_cat_clone_mm_permute_t_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 10707968}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_clone_mm_permute_t_view_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1785856
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 512
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 3481, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2, other=0.0).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp3, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/wd/cwd35u3nzahz52cv4t477znqiudakxzj74i7yvbuqqr3txmavwxh.py
# Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_1
# Graph fragment:
#   %view : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=view]
#   %constant_pad_nd_default_1 : Tensor "bf16[3488, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view, [0, 0, 0, 7]), kwargs = {})
#   return %constant_pad_nd_default_1
triton_poi_fused_mm_2 = async_compile.triton('triton_poi_fused_mm_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2676992}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 446464
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 128
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 3481, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2, other=0.0).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp3, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/54/c54x5lx2rpz6oy7cbu7yk6ry4b6oygu34z5zd2wl7thlriukrtu3.py
# Topologically Sorted Source Nodes: [convert_element_type_14], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_14 => convert_element_type_14
# Graph fragment:
#   %mm_default : Tensor "bf16[512, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %convert_element_type_14 : Tensor "f32[512, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_default, torch.float32), kwargs = {})
#   return %convert_element_type_14
triton_poi_fused__to_copy_3 = async_compile.triton('triton_poi_fused__to_copy_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 655360}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/zw/czw62v34zjunsoc3laljuapx3e7aop6g53ripslaezetvh6w54ea.py
# Topologically Sorted Source Nodes: [permute_7, clone_2, view_9, view_12], Original ATen: [aten.permute, aten.clone, aten._unsafe_view, aten.view]
# Source node to ATen node mapping:
#   clone_2 => clone_2
#   permute_7 => permute_7
#   view_12 => view_12
#   view_9 => view_9
# Graph fragment:
#   %tangents_1 : Tensor "bf16[1, 4, 3481, 64][891136, 222784, 64, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %permute_7 : Tensor "bf16[1, 3481, 4, 64][891136, 64, 222784, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%tangents_1, [0, 2, 1, 3]), kwargs = {})
#   %clone_2 : Tensor "bf16[1, 3481, 4, 64][891136, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_7,), kwargs = {memory_format: torch.contiguous_format})
#   %view_9 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 3481, 256]), kwargs = {})
#   %view_12 : Tensor "bf16[3481, 256][256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%view_9, [3481, 256]), kwargs = {})
#   return %view_12
triton_poi_fused__unsafe_view_clone_permute_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_clone_permute_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_permute_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5346816}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_permute_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 891136
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 256)
    x1 = xindex // 256
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (64*x1 + 222784*(x0 // 64) + ((x0 % 64))), xmask).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/b4/cb4guthspcixl6btxmfwrp2omr2z6py73ncnae3srnwhuxt3eq3e.py
# Topologically Sorted Source Nodes: [sum_1], Original ATen: [aten.sum]
# Source node to ATen node mapping:
#   sum_1 => sum_1
# Graph fragment:
#   %view_12 : Tensor "bf16[3481, 256][256, 1]cuda:0" = PlaceHolder[target=view_12]
#   %sum_1 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_12, [0], True), kwargs = {dtype: torch.float32})
#   return %buf9
triton_red_fused_sum_5 = async_compile.triton('triton_red_fused_sum_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 8192, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_sum_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1839616, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_sum_5(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 7168
    r0_numel = 125
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 256
    x0 = (xindex % 256)
    _tmp8 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = r0_2 + 125*x1
        tmp1 = tl.full([1, 1], 3481, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 256*r0_2 + 32000*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tl.full(tmp4.shape, 0, tmp4.dtype)
        tmp6 = tl.where(tmp2, tmp4, tmp5)
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp9 = _tmp8 + tmp7
        _tmp8 = tl.where(r0_mask & xmask, tmp9, _tmp8)
    tmp8 = tl.sum(_tmp8, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/52/c52zw6do7zk4ff3h5dckmlhopevy2e77tduxctwwh45lfublfz52.py
# Topologically Sorted Source Nodes: [sum_1], Original ATen: [aten.sum]
# Source node to ATen node mapping:
#   sum_1 => sum_1
# Graph fragment:
#   %buf9 : Tensor "f32[1, 256, 28][7168, 1, 256]cuda:0" = PlaceHolder[target=buf9]
#   %sum_1 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_12, [0], True), kwargs = {dtype: torch.float32})
#   return %sum_1
triton_per_fused_sum_6 = async_compile.triton('triton_per_fused_sum_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_sum_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 30720, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_sum_6(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 28
    R0_BLOCK: tl.constexpr = 32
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 256*r0_1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/uw/cuwpdtahf7cfy764t6ldh75l37ehnspmclzj4lejhc6ocbgzpwas.py
# Topologically Sorted Source Nodes: [convert_element_type_22], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_22 => convert_element_type_22
# Graph fragment:
#   %mm_4 : Tensor "bf16[256, 128][128, 1]cuda:0" = PlaceHolder[target=mm_4]
#   %convert_element_type_22 : Tensor "f32[256, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_4, torch.float32), kwargs = {})
#   return %convert_element_type_22
triton_poi_fused__to_copy_7 = async_compile.triton('triton_poi_fused__to_copy_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 327680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_7(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/ie/ciehwvwdcnngtaks7vjkpqmdn4ddum557achme2pwmmh2qv4touv.py
# Topologically Sorted Source Nodes: [view_11, convert_element_type_15, view_14, convert_element_type_23, add], Original ATen: [aten.view, aten._to_copy, aten.add]
# Source node to ATen node mapping:
#   add => add
#   convert_element_type_15 => convert_element_type_15
#   convert_element_type_23 => convert_element_type_23
#   view_11 => view_11
#   view_14 => view_14
# Graph fragment:
#   %mm_2 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %mm_3 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %view_11 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3481, 128]), kwargs = {})
#   %convert_element_type_15 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_11, torch.float32), kwargs = {})
#   %view_14 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1, 3481, 128]), kwargs = {})
#   %convert_element_type_23 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_14, torch.float32), kwargs = {})
#   %add : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_15, %convert_element_type_23), kwargs = {})
#   return %add
triton_poi_fused__to_copy_add_view_8 = async_compile.triton('triton_poi_fused__to_copy_add_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_add_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5346816}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_view_8(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 445568
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 + tmp3
    tl.store(out_ptr0 + (x0), tmp4, xmask)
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
        view, permute_10, permute_12, tangents_1, tangents_2, tangents_3 = args
        args.clear()
        assert_size_stride(view, (3481, 128), (128, 1))
        assert_size_stride(permute_10, (512, 128), (128, 1))
        assert_size_stride(permute_12, (256, 128), (128, 1))
        assert_size_stride(tangents_1, (1, 4, 3481, 64), (891136, 222784, 64, 1))
        assert_size_stride(tangents_2, (1, 4, 3481, 64), (891136, 222784, 64, 1))
        assert_size_stride(tangents_3, (1, 4, 3481, 64), (891136, 222784, 64, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 3481, 512), (1782272, 512, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_5, clone, view_7, permute_6, clone_1, view_8, cat], Original ATen: [aten.permute, aten.clone, aten._unsafe_view, aten.cat]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_cat_clone_permute_0:360
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_clone_permute_0.run(tangents_2, tangents_3, buf0, 1782272, stream=stream0)
            del tangents_2
            del tangents_3
            buf1 = empty_strided_cuda((512, 3488), (1, 512), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_5, clone, view_7, permute_6, clone_1, view_8, cat, view_10, permute_8, ], Original ATen: [aten.permute, aten.clone, aten._unsafe_view, aten.cat, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_cat_clone_mm_permute_t_view_1:361
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_clone_mm_permute_t_view_1.run(buf0, buf1, 1785856, stream=stream0)
            buf2 = empty_strided_cuda((3488, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_2:362
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_2.run(view, buf2, 446464, stream=stream0)
            buf3 = empty_strided_cuda((512, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_5, clone, view_7, permute_6, clone_1, view_8, cat, view_10, permute_8, ], Original ATen: [aten.permute, aten.clone, aten._unsafe_view, aten.cat, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:363
            extern_kernels.mm(buf1, buf2, out=buf3)
            del buf1
            del buf2
            buf4 = empty_strided_cuda((3481, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_5, clone, view_7, permute_6, clone_1, view_8, cat, view_10, mm_2], Original ATen: [aten.permute, aten.clone, aten._unsafe_view, aten.cat, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:364
            extern_kernels.mm(reinterpret_tensor(buf0, (3481, 512), (512, 1), 0), permute_10, out=buf4)
            del buf0
            del permute_10
            buf5 = empty_strided_cuda((512, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_14], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_3:365
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_3.run(buf3, buf5, 65536, stream=stream0)
            del buf3
            buf6 = empty_strided_cuda((3481, 256), (256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_7, clone_2, view_9, view_12], Original ATen: [aten.permute, aten.clone, aten._unsafe_view, aten.view]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_clone_permute_view_4:366
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_permute_view_4.run(tangents_1, buf6, 891136, stream=stream0)
            del tangents_1
            buf7 = empty_strided_cuda((3481, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mm_3], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:367
            extern_kernels.mm(buf6, permute_12, out=buf7)
            del permute_12
            buf8 = empty_strided_cuda((256, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_13, permute_15], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:368
            extern_kernels.mm(reinterpret_tensor(buf6, (256, 3481), (1, 256), 0), view, out=buf8)
            del view
            buf9 = empty_strided_cuda((1, 256, 28), (7168, 1, 256), torch.float32)
            # Topologically Sorted Source Nodes: [sum_1], Original ATen: [aten.sum]
            # [Provenance debug handles] triton_red_fused_sum_5:369
            stream0 = get_raw_stream(0)
            triton_red_fused_sum_5.run(buf6, buf9, 7168, 125, stream=stream0)
            del buf6
            buf10 = empty_strided_cuda((1, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [sum_1], Original ATen: [aten.sum]
            # [Provenance debug handles] triton_per_fused_sum_6:370
            stream0 = get_raw_stream(0)
            triton_per_fused_sum_6.run(buf9, buf10, 256, 28, stream=stream0)
            del buf9
            buf11 = empty_strided_cuda((256, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_22], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_7:371
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_7.run(buf8, buf11, 32768, stream=stream0)
            del buf8
            buf12 = empty_strided_cuda((1, 3481, 128), (445568, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_11, convert_element_type_15, view_14, convert_element_type_23, add], Original ATen: [aten.view, aten._to_copy, aten.add]
            # [Provenance debug handles] triton_poi_fused__to_copy_add_view_8:372
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_view_8.run(buf4, buf7, buf12, 445568, stream=stream0)
            del buf4
            del buf7
        return (buf11, reinterpret_tensor(buf10, (256, ), (1, ), 0), buf12, buf5, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    view = rand_strided((3481, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_10 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_12 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 4, 3481, 64), (891136, 222784, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_2 = rand_strided((1, 4, 3481, 64), (891136, 222784, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_3 = rand_strided((1, 4, 3481, 64), (891136, 222784, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([view, permute_10, permute_12, tangents_1, tangents_2, tangents_3])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
