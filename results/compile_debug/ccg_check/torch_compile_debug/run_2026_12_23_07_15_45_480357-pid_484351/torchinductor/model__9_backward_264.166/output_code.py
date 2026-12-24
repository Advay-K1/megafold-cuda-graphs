# AOT ID: ['9_backward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/a6/ca6qxvpvelqni3xo67etferrhp7azx3cmpspuycxwv7vzwidbzsg.py
# Topologically Sorted Source Nodes: [convert_element_type_19], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_19 => convert_element_type_19
# Graph fragment:
#   %mm_1 : Tensor "bf16[128, 256][256, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %convert_element_type_19 : Tensor "f32[128, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_1, torch.float32), kwargs = {})
#   return %convert_element_type_19
triton_poi_fused__to_copy_0 = async_compile.triton('triton_poi_fused__to_copy_0', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 327680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/s7/cs7cxl7xly7adprglux2rj2jehy5ltvu3z7mshyc4nmmozmvgyrm.py
# Topologically Sorted Source Nodes: [view_19, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22], Original ATen: [aten.view, aten.mul, aten.sigmoid, aten.sigmoid_backward]
# Source node to ATen node mapping:
#   convert_element_type_20 => convert_element_type_20
#   convert_element_type_21 => convert_element_type_21
#   convert_element_type_22 => convert_element_type_22
#   gates => view_15
#   mul_2 => mul_2
#   mul_4 => mul_4
#   mul_5 => mul_5
#   sigmoid => sigmoid
#   sub_1 => sub_1
#   view_19 => view_19
# Graph fragment:
#   %mm_2 : Tensor "bf16[3481, 256][256, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %view_13 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0" = PlaceHolder[target=view_13]
#   %addmm : Tensor "bf16[3481, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_19 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3481, 256]), kwargs = {})
#   %mul_2 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %view_13), kwargs = {})
#   %view_15 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3481, 256]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_15,), kwargs = {})
#   %convert_element_type_20 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_2, torch.float32), kwargs = {})
#   %convert_element_type_21 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_21), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_21, %sub_1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_20, %mul_4), kwargs = {})
#   %convert_element_type_22 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_5, torch.bfloat16), kwargs = {})
#   return %convert_element_type_22
triton_poi_fused_mul_sigmoid_sigmoid_backward_view_1 = async_compile.triton('triton_poi_fused_mul_sigmoid_sigmoid_backward_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*bf16', 'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_sigmoid_sigmoid_backward_view_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 8911360}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_sigmoid_sigmoid_backward_view_1(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 891136
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.float32)
    tmp4 = tl.load(in_ptr1 + (x0), xmask).to(tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp5 = tl.sigmoid(tmp4)
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1.0
    tmp8 = tmp7 - tmp6
    tmp9 = tmp6 * tmp8
    tmp10 = tmp3 * tmp9
    tmp11 = tmp10.to(tl.float32)
    tl.store(in_out_ptr0 + (x0), tmp11, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/5i/c5ifzld4m2s6rgu45e523c6qpuamedfao63tlerh42rds4sreps5.py
# Topologically Sorted Source Nodes: [view_19, gates, sigmoid, mul_3, view_23, permute_21, full_1, _generalized_scatter], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.permute, aten.slice_backward]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   full_1 => full_default_2
#   gates => view_15
#   mul_3 => mul_3
#   permute_21 => permute_21
#   sigmoid => sigmoid
#   view_19 => view_19
#   view_23 => view_23
# Graph fragment:
#   %mm_2 : Tensor "bf16[3481, 256][256, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %addmm : Tensor "bf16[3481, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_19 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3481, 256]), kwargs = {})
#   %view_15 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3481, 256]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_15,), kwargs = {})
#   %mul_3 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %sigmoid), kwargs = {})
#   %view_23 : Tensor "bf16[1, 3481, 4, 64][891136, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_3, [1, 3481, 4, 64]), kwargs = {})
#   %permute_21 : Tensor "bf16[1, 4, 3481, 64][891136, 64, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 2, 1, 3]), kwargs = {})
#   %full_default_2 : Tensor "bf16[1, 4, 3483, 64][891648, 222912, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 4, 3483, 64], 0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "bf16[1, 4, 3483, 64][891648, 222912, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %permute_21, 2, 0, 3481), kwargs = {})
#   return %slice_scatter_default
triton_poi_fused_mul_permute_sigmoid_slice_backward_view_2 = async_compile.triton('triton_poi_fused_mul_permute_sigmoid_slice_backward_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_permute_sigmoid_slice_backward_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 7131136}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_permute_sigmoid_slice_backward_view_2(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 891648
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 256
    x3 = xindex
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 4)
    tmp0 = x2
    tmp1 = tl.full([1], 3481, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x3), tmp2 & xmask, other=0.0).to(tl.float32)
    tmp4 = tl.load(in_ptr1 + (x3), tmp2 & xmask, other=0.0).to(tl.float32)
    tmp5 = tl.sigmoid(tmp4)
    tmp6 = tmp3 * tmp5
    tmp7 = tl.full(tmp6.shape, 0.0, tmp6.dtype)
    tmp8 = tl.where(tmp2, tmp6, tmp7)
    tmp9 = 0.0
    tmp10 = tl.where(tmp2, tmp8, tmp9)
    tl.store(out_ptr0 + (x0 + 64*x2 + 222912*x1), tmp10, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/qr/cqrab6mep2u3wn6jjebu25cdmvhewhf7cryprlxbe32bcboz36zn.py
# Topologically Sorted Source Nodes: [], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_1
# Graph fragment:
#   %permute_24 : Tensor "bf16[516, 64, 54][3456, 1, 64]cuda:0" = PlaceHolder[target=permute_24]
#   %constant_pad_nd_default_1 : Tensor "bf16[516, 64, 56][3584, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_24, [0, 2, 0, 0, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default_1
triton_poi_fused_bmm_3 = async_compile.triton('triton_poi_fused_bmm_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_bmm_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 10963968}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bmm_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1849344
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 64) % 56)
    x2 = xindex // 3584
    x3 = (xindex % 3584)
    x4 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 54, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x3 + 3456*x2), tmp2 & xmask, other=0.0).to(tl.float32)
    tl.store(out_ptr0 + (x4), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/rr/crrny4zduomlpgs2moubt6azt5hrr6n2wntacffbmkucfu3ph3td.py
# Topologically Sorted Source Nodes: [view_19, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, sum_2], Original ATen: [aten.view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_20 => convert_element_type_20
#   convert_element_type_21 => convert_element_type_21
#   convert_element_type_22 => convert_element_type_22
#   gates => view_15
#   mul_2 => mul_2
#   mul_4 => mul_4
#   mul_5 => mul_5
#   sigmoid => sigmoid
#   sub_1 => sub_1
#   sum_2 => sum_2
#   view_19 => view_19
#   view_20 => view_20
# Graph fragment:
#   %convert_element_type_22 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0" = PlaceHolder[target=convert_element_type_22]
#   %view_19 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3481, 256]), kwargs = {})
#   %mul_2 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %view_13), kwargs = {})
#   %view_15 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3481, 256]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_15,), kwargs = {})
#   %convert_element_type_20 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_2, torch.float32), kwargs = {})
#   %convert_element_type_21 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_21), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_21, %sub_1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_20, %mul_4), kwargs = {})
#   %convert_element_type_22 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_5, torch.bfloat16), kwargs = {})
#   %view_20 : Tensor "bf16[3481, 256][256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_22, [3481, 256]), kwargs = {})
#   %sum_2 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_20, [0], True), kwargs = {dtype: torch.float32})
#   return %buf6
triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_4 = async_compile.triton('triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1839616, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_4(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /tmp/mf_prof_inductor_3841183/4a/c4ahkyaqcaf234cywg26hntlthpjv7qggficay3mt5jtdwf65imw.py
# Topologically Sorted Source Nodes: [view_19, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, sum_2], Original ATen: [aten.view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_20 => convert_element_type_20
#   convert_element_type_21 => convert_element_type_21
#   convert_element_type_22 => convert_element_type_22
#   gates => view_15
#   mul_2 => mul_2
#   mul_4 => mul_4
#   mul_5 => mul_5
#   sigmoid => sigmoid
#   sub_1 => sub_1
#   sum_2 => sum_2
#   view_19 => view_19
#   view_20 => view_20
# Graph fragment:
#   %buf6 : Tensor "f32[1, 256, 28][7168, 1, 256]cuda:0" = PlaceHolder[target=buf6]
#   %view_19 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3481, 256]), kwargs = {})
#   %mul_2 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %view_13), kwargs = {})
#   %view_15 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3481, 256]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_15,), kwargs = {})
#   %convert_element_type_20 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_2, torch.float32), kwargs = {})
#   %convert_element_type_21 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_21), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_21, %sub_1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_20, %mul_4), kwargs = {})
#   %convert_element_type_22 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_5, torch.bfloat16), kwargs = {})
#   %view_20 : Tensor "bf16[3481, 256][256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_22, [3481, 256]), kwargs = {})
#   %sum_2 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_20, [0], True), kwargs = {dtype: torch.float32})
#   return %sum_2
triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_5 = async_compile.triton('triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 30720, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_5(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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


# kernel path: /tmp/mf_prof_inductor_3841183/cx/ccx4b2wd6rfmfv22ugas4cofm2x4yeg7642qxol6i245wds3tu4b.py
# Topologically Sorted Source Nodes: [view_22, convert_element_type_30], Original ATen: [aten.view, aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_30 => convert_element_type_30
#   view_22 => view_22
# Graph fragment:
#   %mm_3 : Tensor "bf16[3481, 128][128, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %view_22 : Tensor "bf16[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1, 3481, 128]), kwargs = {})
#   %convert_element_type_30 : Tensor "f32[1, 3481, 128][445568, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_22, torch.float32), kwargs = {})
#   return %convert_element_type_30
triton_poi_fused__to_copy_view_6 = async_compile.triton('triton_poi_fused__to_copy_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4455680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_view_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 445568
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/uy/cuyti762c6h7zauuwghkoa2f44q7fw7x5pk5wkjvonqpl3rvyjlu.py
# Topologically Sorted Source Nodes: [view_27, permute_25, permute_27, squeeze, slice_8, slice_9, full_2, _generalized_scatter_1, _generalized_scatter_2, add_1, constant_pad_nd_7, view_33, constant_pad_nd_9], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   _generalized_scatter_1 => slice_scatter_default_1
#   _generalized_scatter_2 => slice_scatter_default_2
#   add_1 => add_1
#   constant_pad_nd_7 => constant_pad_nd_7
#   constant_pad_nd_9 => constant_pad_nd_9
#   full_2 => full_default_4
#   permute_25 => permute_25
#   permute_27 => permute_27
#   slice_8 => slice_8
#   slice_9 => slice_9
#   squeeze => squeeze
#   view_27 => view_27
#   view_33 => view_33
# Graph fragment:
#   %bmm_2 : Tensor "bf16[516, 54, 64][3456, 64, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %view_27 : Tensor "bf16[4, 129, 54, 1, 64, 1][445824, 3456, 64, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [4, 129, 54, 1, 64, 1]), kwargs = {})
#   %permute_25 : Tensor "bf16[1, 4, 129, 1, 64, 54][64, 445824, 3456, 1, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_27, [3, 0, 1, 5, 4, 2]), kwargs = {})
#   %permute_27 : Tensor "bf16[1, 4, 129, 54, 64, 1][64, 445824, 3456, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_25, [0, 1, 2, 5, 4, 3]), kwargs = {})
#   %squeeze : Tensor "bf16[1, 4, 129, 54, 64][64, 445824, 3456, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%permute_27, 5), kwargs = {})
#   %slice_8 : Tensor "bf16[1, 4, 129, 27, 64][64, 445824, 3456, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 3, 0, 27), kwargs = {})
#   %slice_9 : Tensor "bf16[1, 4, 129, 27, 64][64, 445824, 3456, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 3, 27, 54), kwargs = {})
#   %full_default_4 : Tensor "bf16[1, 4, 130, 27, 64][898560, 224640, 1728, 64, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([1, 4, 130, 27, 64], 0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default_1 : Tensor "bf16[1, 4, 130, 27, 64][898560, 224640, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_4, %slice_9, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_2 : Tensor "bf16[1, 4, 130, 27, 64][898560, 224640, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_4, %slice_8, 2, 0, -1), kwargs = {})
#   %add_1 : Tensor "bf16[1, 4, 130, 27, 64][898560, 224640, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_1, %slice_scatter_default_2), kwargs = {})
#   %constant_pad_nd_7 : Tensor "bf16[1, 4, 129, 27, 64][891648, 222912, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_1, [0, 0, 0, 0, -1, 0]), kwargs = {})
#   %view_33 : Tensor "bf16[1, 4, 3483, 64][891648, 222912, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd_7, [1, 4, 3483, 64]), kwargs = {})
#   %constant_pad_nd_9 : Tensor "bf16[1, 4, 3481, 64][891136, 222784, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_33, [0, 0, 0, -2]), kwargs = {})
#   return %constant_pad_nd_9
triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 7129088}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 891136
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 64) % 3481)
    x0 = (xindex % 64)
    x2 = xindex // 222784
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 3483, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = 1 + (x1 // 27)
    tmp4 = tl.full([1], 0, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = 1 + (x1 // 27)
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp9 & tmp6
    tmp11 = tl.load(in_ptr0 + (1728 + x0 + 64*((x1 % 27)) + 3456*(x1 // 27) + 445824*x2), tmp10 & xmask, other=0.0).to(tl.float32)
    tmp12 = 0.0
    tmp13 = tl.where(tmp9, tmp11, tmp12)
    tmp14 = tl.full([1], 129, tl.int64)
    tmp15 = tmp7 < tmp14
    tmp16 = tmp15 & tmp6
    tmp17 = tl.load(in_ptr0 + (3456 + x0 + 64*((x1 % 27)) + 3456*(x1 // 27) + 445824*x2), tmp16 & xmask, other=0.0).to(tl.float32)
    tmp18 = tl.where(tmp15, tmp17, tmp12)
    tmp19 = tmp13 + tmp18
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp6, tmp19, tmp20)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp2, tmp21, tmp22)
    tl.store(out_ptr0 + (x3), tmp23, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/a2/ca2m46bzxsr5ocsbp7rmzgkqqgif6pnwrcphr3iwcoe3vjzx3faq.py
# Topologically Sorted Source Nodes: [view_19, gates, sigmoid, mul_3, view_23, permute_21, full_1, _generalized_scatter, view_24, view_25, permute_22, view_26, ], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.permute, aten.slice_backward, aten.bmm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default
#   _generalized_scatter => slice_scatter_default
#   full_1 => full_default_2
#   gates => view_15
#   mul_3 => mul_3
#   permute_21 => permute_21
#   permute_22 => permute_22
#   sigmoid => sigmoid
#   view_19 => view_19
#   view_23 => view_23
#   view_24 => view_24
#   view_25 => view_25
#   view_26 => view_26
# Graph fragment:
#   %slice_scatter_default : Tensor "bf16[1, 4, 3483, 64][891648, 222912, 64, 1]cuda:0" = PlaceHolder[target=slice_scatter_default]
#   %view_19 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3481, 256]), kwargs = {})
#   %view_15 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3481, 256]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_15,), kwargs = {})
#   %mul_3 : Tensor "bf16[1, 3481, 256][891136, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %sigmoid), kwargs = {})
#   %view_23 : Tensor "bf16[1, 3481, 4, 64][891136, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_3, [1, 3481, 4, 64]), kwargs = {})
#   %permute_21 : Tensor "bf16[1, 4, 3481, 64][891136, 64, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 2, 1, 3]), kwargs = {})
#   %full_default_2 : Tensor "bf16[1, 4, 3483, 64][891648, 222912, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 4, 3483, 64], 0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "bf16[1, 4, 3483, 64][891648, 222912, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %permute_21, 2, 0, 3481), kwargs = {})
#   %view_24 : Tensor "bf16[1, 4, 129, 27, 64][891648, 222912, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_scatter_default, [1, 4, 129, 27, 64]), kwargs = {})
#   %view_25 : Tensor "bf16[1, 4, 129, 27, 64, 1][891648, 222912, 1728, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_24, [1, 4, 129, 27, 64, 1]), kwargs = {})
#   %permute_22 : Tensor "bf16[4, 129, 27, 1, 1, 64][222912, 1728, 64, 1, 891648, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_25, [1, 2, 3, 5, 0, 4]), kwargs = {})
#   %view_26 : Tensor "bf16[516, 27, 64][1728, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_22, [516, 27, 64]), kwargs = {})
#   %constant_pad_nd_default : Tensor "bf16[516, 32, 64][2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_26, [0, 0, 0, 5, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default
triton_poi_fused_bmm_mul_permute_sigmoid_slice_backward_view_8 = async_compile.triton('triton_poi_fused_bmm_mul_permute_sigmoid_slice_backward_view_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_bmm_mul_permute_sigmoid_slice_backward_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6010368}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bmm_mul_permute_sigmoid_slice_backward_view_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1056768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 64) % 32)
    x2 = xindex // 2048
    x3 = (xindex % 2048)
    x4 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 27, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x3 + 1728*x2), tmp2, other=0.0).to(tl.float32)
    tl.store(out_ptr0 + (x4), tmp3, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/fc/cfc532gxzf6sxpmpapk7g7cflyvay4nr7yqlrssk35o3mu3ya5tl.py
# Topologically Sorted Source Nodes: [, view_28, permute_26, permute_28, squeeze_1, convert_element_type_35, attn, mul_6, sum_3, neg, fma, convert_element_type_36, scalar_tensor_1, getitem_6, invert, where_1], Original ATen: [aten.bmm, aten.view, aten.permute, aten.squeeze, aten._to_copy, aten._softmax, aten._softmax_backward_data, aten.masked_fill, aten.unsqueeze, aten.bitwise_not]
# Source node to ATen node mapping:
#    => slice_tensor, slice_tensor_1
#   attn => convert_element_type_2, div, exp, sub
#   convert_element_type_35 => convert_element_type_35
#   convert_element_type_36 => convert_element_type_36
#   fma => fma
#   getitem_6 => unsqueeze_2, unsqueeze_3
#   invert => bitwise_not
#   mul_6 => mul_6
#   neg => neg
#   permute_26 => permute_26
#   permute_28 => permute_28
#   scalar_tensor_1 => full_default_3
#   squeeze_1 => squeeze_1
#   sum_3 => sum_3
#   view_28 => view_28
#   where_1 => where_1
# Graph fragment:
#   %bmm_default : Tensor "bf16[516, 32, 56][1792, 56, 1]cuda:0" = PlaceHolder[target=bmm_default]
#   %where : Tensor "bf16[1, 4, 129, 27, 54][759552, 189888, 1472, 54, 1]cuda:0" = PlaceHolder[target=where]
#   %amax : Tensor "f32[1, 4, 129, 27, 1][13952, 3488, 27, 1, 1]cuda:0" = PlaceHolder[target=amax]
#   %sum_1 : Tensor "f32[1, 4, 129, 27, 1][13952, 3488, 27, 1, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %cat_2 : Tensor "b8[1, 129, 54][7040, 54, 1]cuda:0" = PlaceHolder[target=cat_2]
#   %sum_3 : Tensor "f32[1, 4, 129, 27, 1][13952, 3488, 27, 1, 13952]cuda:0" = PlaceHolder[target=sum_3]
#   %slice_tensor : Tensor "bf16[516, 27, 56][1792, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%bmm_default, 1, 0, -5), kwargs = {})
#   %slice_tensor_1 : Tensor "bf16[516, 27, 54][1792, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_tensor, 2, 0, -2), kwargs = {})
#   %view_28 : Tensor "bf16[4, 129, 27, 54, 1, 1][231168, 1792, 56, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor_1, [4, 129, 27, 54, 1, 1]), kwargs = {})
#   %permute_26 : Tensor "bf16[1, 4, 129, 27, 1, 54][1, 231168, 1792, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_28, [4, 0, 1, 2, 5, 3]), kwargs = {})
#   %permute_28 : Tensor "bf16[1, 4, 129, 27, 54, 1][1, 231168, 1792, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_26, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %squeeze_1 : Tensor "bf16[1, 4, 129, 27, 54][1, 231168, 1792, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%permute_28, 5), kwargs = {})
#   %convert_element_type_35 : Tensor "f32[1, 4, 129, 27, 54][1, 188082, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%squeeze_1, torch.float32), kwargs = {})
#   %convert_element_type_2 : Tensor "f32[1, 4, 129, 27, 54][752328, 188082, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%where, torch.float32), kwargs = {})
#   %sub : Tensor "f32[1, 4, 129, 27, 54][752328, 188082, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_2, %amax), kwargs = {})
#   %exp : Tensor "f32[1, 4, 129, 27, 54][752328, 188082, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub,), kwargs = {})
#   %div : Tensor "f32[1, 4, 129, 27, 54][752328, 188082, 1458, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp, %sum_1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 4, 129, 27, 54][752328, 188082, 1458, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_35, %div), kwargs = {})
#   %sum_3 : Tensor "f32[1, 4, 129, 27, 1][13932, 3483, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_6, [-1], True), kwargs = {})
#   %neg : Tensor "f32[1, 4, 129, 27, 54][752328, 188082, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div,), kwargs = {})
#   %fma : Tensor "f32[1, 4, 129, 27, 54][752328, 188082, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.fma.default](args = (%neg, %sum_3, %mul_6), kwargs = {})
#   %convert_element_type_36 : Tensor "bf16[1, 4, 129, 27, 54][752328, 188082, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%fma, torch.bfloat16), kwargs = {})
#   %full_default_3 : Tensor "bf16[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "b8[1, 1, 129, 54][7040, 6966, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_2, 1), kwargs = {})
#   %unsqueeze_3 : Tensor "b8[1, 1, 129, 1, 54][7040, 6966, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 3), kwargs = {})
#   %bitwise_not : Tensor "b8[1, 1, 129, 1, 54][6966, 6966, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_3,), kwargs = {})
#   %where_1 : Tensor "bf16[1, 4, 129, 27, 54][752328, 188082, 1458, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default_3, %convert_element_type_36), kwargs = {})
#   return %sum_3,%where_1
triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_bmm_masked_fill_permute_squeeze_unsqueeze_view_9 = async_compile.triton('triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_bmm_masked_fill_permute_squeeze_unsqueeze_view_9', '''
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
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*i1', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_bmm_masked_fill_permute_squeeze_unsqueeze_view_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 111456, 'r0_': 6025590}}
)
@triton.jit
def triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_bmm_masked_fill_permute_squeeze_unsqueeze_view_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 13932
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
    x2 = xindex // 3483
    x5 = (xindex % 3483)
    x1 = ((xindex // 27) % 129)
    x6 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_3 + 56*x0 + 1792*x4), r0_mask & xmask, other=0.0).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (r0_3 + 54*x0 + 1472*x4), r0_mask & xmask, other=0.0).to(tl.float32)
    tmp4 = tl.load(in_ptr2 + (x5 + 3488*x2), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x5 + 3488*x2), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (r0_3 + 54*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp5 = tmp3 - tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp8 = (tmp6 / tmp7)
    tmp9 = tmp1 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp15 = tmp14 == 0
    tmp16 = -tmp8
    tmp17 = libdevice.fma(tmp16, tmp13, tmp9)
    tmp18 = tmp17.to(tl.float32)
    tmp19 = 0.0
    tmp20 = tl.where(tmp15, tmp19, tmp18)
    tl.store(out_ptr1 + (r0_3 + 54*x6), tmp20, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/ei/ceiubwu6msjssaqk47vigldb5c3l5dewd52szlsunw5dw2cyjr65.py
# Topologically Sorted Source Nodes: [view_32, permute_33, permute_35, squeeze_3, mul_7, view_35, constant_pad_nd_11], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.mul, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   constant_pad_nd_11 => constant_pad_nd_11
#   mul_7 => mul_7
#   permute_33 => permute_33
#   permute_35 => permute_35
#   squeeze_3 => squeeze_3
#   view_32 => view_32
#   view_35 => view_35
# Graph fragment:
#   %bmm_5 : Tensor "bf16[516, 27, 64][1728, 64, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %view_32 : Tensor "bf16[4, 129, 27, 64, 1, 1][222912, 1728, 64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [4, 129, 27, 64, 1, 1]), kwargs = {})
#   %permute_33 : Tensor "bf16[1, 4, 129, 27, 1, 64][1, 222912, 1728, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_32, [4, 0, 1, 2, 5, 3]), kwargs = {})
#   %permute_35 : Tensor "bf16[1, 4, 129, 27, 64, 1][1, 222912, 1728, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_33, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %squeeze_3 : Tensor "bf16[1, 4, 129, 27, 64][1, 222912, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%permute_35, 5), kwargs = {})
#   %mul_7 : Tensor "bf16[1, 4, 129, 27, 64][891648, 222912, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_3, 0.125), kwargs = {})
#   %view_35 : Tensor "bf16[1, 4, 3483, 64][891648, 222912, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_7, [1, 4, 3483, 64]), kwargs = {})
#   %constant_pad_nd_11 : Tensor "bf16[1, 4, 3481, 64][891136, 222784, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_35, [0, 0, 0, -2]), kwargs = {})
#   return %constant_pad_nd_11
triton_poi_fused_constant_pad_nd_mul_permute_squeeze_view_10 = async_compile.triton('triton_poi_fused_constant_pad_nd_mul_permute_squeeze_view_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_mul_permute_squeeze_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5346816}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_mul_permute_squeeze_view_10(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 891136
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 64) % 3481)
    x2 = xindex // 222784
    x3 = (xindex % 222784)
    x4 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 3483, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x3 + 222912*x2), tmp2 & xmask, other=0.0).to(tl.float32)
    tmp4 = 0.125
    tmp5 = tmp3 * tmp4
    tmp6 = tl.full(tmp5.shape, 0.0, tmp5.dtype)
    tmp7 = tl.where(tmp2, tmp5, tmp6)
    tl.store(out_ptr0 + (x4), tmp7, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/3k/c3knam3oteyprklokxhkqe3unnloyzsj6zslfbsvgwkukafd7whq.py
# Topologically Sorted Source Nodes: [view_31, permute_32, permute_34, squeeze_2, full_2, slice_10, slice_11, _generalized_scatter_3, _generalized_scatter_4, add_2, constant_pad_nd_8, view_34, constant_pad_nd_10], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.slice_backward, aten.slice, aten.add, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   _generalized_scatter_3 => slice_scatter_default_3
#   _generalized_scatter_4 => slice_scatter_default_4
#   add_2 => add_2
#   constant_pad_nd_10 => constant_pad_nd_10
#   constant_pad_nd_8 => constant_pad_nd_8
#   full_2 => full_default_4
#   permute_32 => permute_32
#   permute_34 => permute_34
#   slice_10 => slice_10
#   slice_11 => slice_11
#   squeeze_2 => squeeze_2
#   view_31 => view_31
#   view_34 => view_34
# Graph fragment:
#   %bmm_4 : Tensor "bf16[516, 64, 54][3456, 54, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %view_31 : Tensor "bf16[4, 129, 64, 1, 54, 1][445824, 3456, 54, 54, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [4, 129, 64, 1, 54, 1]), kwargs = {})
#   %permute_32 : Tensor "bf16[1, 4, 129, 1, 54, 64][54, 445824, 3456, 1, 1, 54]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_31, [3, 0, 1, 5, 4, 2]), kwargs = {})
#   %permute_34 : Tensor "bf16[1, 4, 129, 54, 64, 1][54, 445824, 3456, 1, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_32, [0, 1, 2, 4, 5, 3]), kwargs = {})
#   %squeeze_2 : Tensor "bf16[1, 4, 129, 54, 64][54, 445824, 3456, 1, 54]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%permute_34, 5), kwargs = {})
#   %full_default_4 : Tensor "bf16[1, 4, 130, 27, 64][898560, 224640, 1728, 64, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([1, 4, 130, 27, 64], 0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_10 : Tensor "bf16[1, 4, 129, 27, 64][54, 445824, 3456, 1, 54]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze_2, 3, 0, 27), kwargs = {})
#   %slice_11 : Tensor "bf16[1, 4, 129, 27, 64][54, 445824, 3456, 1, 54]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze_2, 3, 27, 54), kwargs = {})
#   %slice_scatter_default_3 : Tensor "bf16[1, 4, 130, 27, 64][898560, 224640, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_4, %slice_11, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_4 : Tensor "bf16[1, 4, 130, 27, 64][898560, 224640, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_4, %slice_10, 2, 0, -1), kwargs = {})
#   %add_2 : Tensor "bf16[1, 4, 130, 27, 64][898560, 224640, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_3, %slice_scatter_default_4), kwargs = {})
#   %constant_pad_nd_8 : Tensor "bf16[1, 4, 129, 27, 64][891648, 222912, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_2, [0, 0, 0, 0, -1, 0]), kwargs = {})
#   %view_34 : Tensor "bf16[1, 4, 3483, 64][891648, 222912, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd_8, [1, 4, 3483, 64]), kwargs = {})
#   %constant_pad_nd_10 : Tensor "bf16[1, 4, 3481, 64][891136, 222784, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_34, [0, 0, 0, -2]), kwargs = {})
#   return %constant_pad_nd_10
triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_11 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 4096}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 3564544, 'x': 3564544}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_11(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 256
    xnumel = 3481
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y0 = (yindex % 64)
    y1 = yindex // 64
    tmp0 = x2
    tmp1 = tl.full([1, 1], 3483, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.broadcast_to(1 + (x2 // 27), [YBLOCK, XBLOCK])
    tmp4 = tl.full([1, 1], 0, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.broadcast_to(1 + (x2 // 27), [YBLOCK, XBLOCK])
    tmp8 = tl.full([1, 1], 1, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp9 & tmp6
    tmp11 = tl.load(in_ptr0 + (27 + 54*y0 + 3456*(x2 // 27) + 445824*y1 + ((x2 % 27))), tmp10 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp12 = 0.0
    tmp13 = tl.where(tmp9, tmp11, tmp12)
    tmp14 = tl.full([1, 1], 129, tl.int64)
    tmp15 = tmp7 < tmp14
    tmp16 = tmp15 & tmp6
    tmp17 = tl.load(in_ptr0 + (3456 + 54*y0 + 3456*(x2 // 27) + 445824*y1 + ((x2 % 27))), tmp16 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp18 = tl.where(tmp15, tmp17, tmp12)
    tmp19 = tmp13 + tmp18
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp6, tmp19, tmp20)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp2, tmp21, tmp22)
    tl.store(out_ptr0 + (y0 + 64*x2 + 222784*y1), tmp23, xmask & ymask)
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
        cat_2, where, amax, sum_1, view_13, view_14, addmm, view_16, permute_15, permute_17, permute_23, permute_24, permute_30, permute_31, tangents_1 = args
        args.clear()
        assert_size_stride(cat_2, (1, 129, 54), (7040, 54, 1))
        assert_size_stride(where, (1, 4, 129, 27, 54), (759552, 189888, 1472, 54, 1))
        assert_size_stride(amax, (1, 4, 129, 27, 1), (13952, 3488, 27, 1, 1))
        assert_size_stride(sum_1, (1, 4, 129, 27, 1), (13952, 3488, 27, 1, 1))
        assert_size_stride(view_13, (1, 3481, 256), (891136, 256, 1))
        assert_size_stride(view_14, (3481, 128), (128, 1))
        assert_size_stride(addmm, (3481, 256), (256, 1))
        assert_size_stride(view_16, (3481, 256), (256, 1))
        assert_size_stride(permute_15, (128, 256), (256, 1))
        assert_size_stride(permute_17, (256, 128), (128, 1))
        assert_size_stride(permute_23, (516, 54, 27), (1472, 1, 54))
        assert_size_stride(permute_24, (516, 64, 54), (3456, 1, 64))
        assert_size_stride(permute_30, (516, 64, 27), (1728, 1, 64))
        assert_size_stride(permute_31, (516, 54, 64), (3456, 64, 1))
        assert_size_stride(tangents_1, (1, 3481, 128), (445568, 128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((128, 256), (256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_18, permute_13, permute_16], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:339
            extern_kernels.mm(reinterpret_tensor(tangents_1, (128, 3481), (1, 128), 0), view_16, out=buf0)
            del view_16
            buf2 = empty_strided_cuda((128, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_19], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_0:340
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(buf0, buf2, 32768, stream=stream0)
            del buf0
            buf1 = empty_strided_cuda((3481, 256), (256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_18, mm_2], Original ATen: [aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:341
            extern_kernels.mm(reinterpret_tensor(tangents_1, (3481, 128), (128, 1), 0), permute_15, out=buf1)
            del permute_15
            del tangents_1
            buf3 = view_13; del view_13  # reuse
            # Topologically Sorted Source Nodes: [view_19, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22], Original ATen: [aten.view, aten.mul, aten.sigmoid, aten.sigmoid_backward]
            # [Provenance debug handles] triton_poi_fused_mul_sigmoid_sigmoid_backward_view_1:342
            stream0 = get_raw_stream(0)
            triton_poi_fused_mul_sigmoid_sigmoid_backward_view_1.run(buf3, buf1, addmm, 891136, stream=stream0)
            buf5 = empty_strided_cuda((256, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, permute_18, permute_20], Original ATen: [aten.view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:343
            extern_kernels.mm(reinterpret_tensor(buf3, (256, 3481), (1, 256), 0), view_14, out=buf5)
            del view_14
            buf10 = empty_strided_cuda((1, 4, 3483, 64), (891648, 222912, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, gates, sigmoid, mul_3, view_23, permute_21, full_1, _generalized_scatter], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.permute, aten.slice_backward]
            # [Provenance debug handles] triton_poi_fused_mul_permute_sigmoid_slice_backward_view_2:344
            stream0 = get_raw_stream(0)
            triton_poi_fused_mul_permute_sigmoid_slice_backward_view_2.run(buf1, addmm, buf10, 891648, stream=stream0)
            del addmm
            del buf1
            buf13 = empty_strided_cuda((516, 64, 56), (3584, 1, 64), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.bmm]
            # [Provenance debug handles] triton_poi_fused_bmm_3:345
            stream0 = get_raw_stream(0)
            triton_poi_fused_bmm_3.run(permute_24, buf13, 1849344, stream=stream0)
            del permute_24
            buf6 = empty_strided_cuda((1, 256, 28), (7168, 1, 256), torch.float32)
            # Topologically Sorted Source Nodes: [view_19, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, sum_2], Original ATen: [aten.view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_4:346
            stream0 = get_raw_stream(0)
            triton_red_fused_mul_sigmoid_sigmoid_backward_sum_view_4.run(buf3, buf6, 7168, 125, stream=stream0)
            buf4 = empty_strided_cuda((3481, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, mm_3], Original ATen: [aten.view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:347
            extern_kernels.mm(reinterpret_tensor(buf3, (3481, 256), (256, 1), 0), permute_17, out=buf4)
            del buf3
            del permute_17
            buf7 = empty_strided_cuda((1, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_19, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, sum_2], Original ATen: [aten.view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_5:348
            stream0 = get_raw_stream(0)
            triton_per_fused_mul_sigmoid_sigmoid_backward_sum_view_5.run(buf6, buf7, 256, 28, stream=stream0)
            del buf6
            buf8 = empty_strided_cuda((256, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_29], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_0:349
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(buf5, buf8, 32768, stream=stream0)
            del buf5
            buf9 = empty_strided_cuda((1, 3481, 128), (445568, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_22, convert_element_type_30], Original ATen: [aten.view, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_view_6:350
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_view_6.run(buf4, buf9, 445568, stream=stream0)
            del buf4
            buf11 = empty_strided_cuda((516, 54, 64), (3456, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, gates, sigmoid, mul_3, view_23, permute_21, full_1, _generalized_scatter, view_24, view_25, permute_22, view_26, bmm_2], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.permute, aten.slice_backward, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:351
            extern_kernels.bmm(permute_23, reinterpret_tensor(buf10, (516, 27, 64), (1728, 64, 1), 0), out=buf11)
            del permute_23
            buf19 = empty_strided_cuda((1, 4, 3481, 64), (891136, 222784, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_27, permute_25, permute_27, squeeze, slice_8, slice_9, full_2, _generalized_scatter_1, _generalized_scatter_2, add_1, constant_pad_nd_7, view_33, constant_pad_nd_9], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7:352
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7.run(buf11, buf19, 891136, stream=stream0)
            del buf11
            buf12 = empty_strided_cuda((516, 32, 64), (2048, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, gates, sigmoid, mul_3, view_23, permute_21, full_1, _generalized_scatter, view_24, view_25, permute_22, view_26, ], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.permute, aten.slice_backward, aten.bmm]
            # [Provenance debug handles] triton_poi_fused_bmm_mul_permute_sigmoid_slice_backward_view_8:353
            stream0 = get_raw_stream(0)
            triton_poi_fused_bmm_mul_permute_sigmoid_slice_backward_view_8.run(buf10, buf12, 1056768, stream=stream0)
            buf14 = empty_strided_cuda((516, 32, 56), (1792, 56, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, gates, sigmoid, mul_3, view_23, permute_21, full_1, _generalized_scatter, view_24, view_25, permute_22, view_26, ], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.permute, aten.slice_backward, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:354
            extern_kernels.bmm(buf12, buf13, out=buf14)
            del buf12
            del buf13
            buf16 = empty_strided_cuda((1, 4, 129, 27, 54), (752328, 188082, 1458, 54, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [, view_28, permute_26, permute_28, squeeze_1, convert_element_type_35, attn, mul_6, sum_3, neg, fma, convert_element_type_36, scalar_tensor_1, getitem_6, invert, where_1], Original ATen: [aten.bmm, aten.view, aten.permute, aten.squeeze, aten._to_copy, aten._softmax, aten._softmax_backward_data, aten.masked_fill, aten.unsqueeze, aten.bitwise_not]
            # [Provenance debug handles] triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_bmm_masked_fill_permute_squeeze_unsqueeze_view_9:355
            stream0 = get_raw_stream(0)
            triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_bmm_masked_fill_permute_squeeze_unsqueeze_view_9.run(buf14, where, amax, sum_1, cat_2, buf16, 13932, 54, stream=stream0)
            del amax
            del buf14
            del cat_2
            del sum_1
            del where
            buf18 = reinterpret_tensor(buf10, (516, 27, 64), (1728, 64, 1), 0); del buf10  # reuse
            # Topologically Sorted Source Nodes: [view_29, permute_29, view_30, bmm_5], Original ATen: [aten.view, aten.permute, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:356
            extern_kernels.bmm(reinterpret_tensor(buf16, (516, 27, 54), (1458, 54, 1), 0), permute_31, out=buf18)
            del permute_31
            buf21 = empty_strided_cuda((1, 4, 3481, 64), (891136, 222784, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_32, permute_33, permute_35, squeeze_3, mul_7, view_35, constant_pad_nd_11], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.mul, aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_constant_pad_nd_mul_permute_squeeze_view_10:357
            stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_mul_permute_squeeze_view_10.run(buf18, buf21, 891136, stream=stream0)
            del buf18
            buf17 = empty_strided_cuda((516, 64, 54), (3456, 54, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_29, permute_29, view_30, bmm_4], Original ATen: [aten.view, aten.permute, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:358
            extern_kernels.bmm(permute_30, reinterpret_tensor(buf16, (516, 27, 54), (1458, 54, 1), 0), out=buf17)
            del permute_30
            buf20 = empty_strided_cuda((1, 4, 3481, 64), (891136, 222784, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_31, permute_32, permute_34, squeeze_2, full_2, slice_10, slice_11, _generalized_scatter_3, _generalized_scatter_4, add_2, constant_pad_nd_8, view_34, constant_pad_nd_10], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.slice_backward, aten.slice, aten.add, aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_11:359
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_11.run(buf17, buf20, 256, 3481, stream=stream0)
            del buf17
        return (buf21, buf16, buf20, buf19, buf8, reinterpret_tensor(buf7, (256, ), (1, ), 0), buf9, buf2, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    cat_2 = rand_strided((1, 129, 54), (7040, 54, 1), device='cuda:0', dtype=torch.bool)
    where = rand_strided((1, 4, 129, 27, 54), (759552, 189888, 1472, 54, 1), device='cuda:0', dtype=torch.bfloat16)
    amax = rand_strided((1, 4, 129, 27, 1), (13952, 3488, 27, 1, 1), device='cuda:0', dtype=torch.float32)
    sum_1 = rand_strided((1, 4, 129, 27, 1), (13952, 3488, 27, 1, 1), device='cuda:0', dtype=torch.float32)
    view_13 = rand_strided((1, 3481, 256), (891136, 256, 1), device='cuda:0', dtype=torch.bfloat16)
    view_14 = rand_strided((3481, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    addmm = rand_strided((3481, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    view_16 = rand_strided((3481, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_15 = rand_strided((128, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_17 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_23 = rand_strided((516, 54, 27), (1472, 1, 54), device='cuda:0', dtype=torch.bfloat16)
    permute_24 = rand_strided((516, 64, 54), (3456, 1, 64), device='cuda:0', dtype=torch.bfloat16)
    permute_30 = rand_strided((516, 64, 27), (1728, 1, 64), device='cuda:0', dtype=torch.bfloat16)
    permute_31 = rand_strided((516, 54, 64), (3456, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 3481, 128), (445568, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([cat_2, where, amax, sum_1, view_13, view_14, addmm, view_16, permute_15, permute_17, permute_23, permute_24, permute_30, permute_31, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
