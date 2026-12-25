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


# kernel path: /tmp/mf_real_inductor_3857048/a6/ca6qxvpvelqni3xo67etferrhp7azx3cmpspuycxwv7vzwidbzsg.py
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


# kernel path: /tmp/mf_real_inductor_3857048/yq/cyqr4qpyx3v7vlfkycsbv2ikewmi2dhkw2t4mln6qhture2di5z7.py
# Topologically Sorted Source Nodes: [view_19, out, out_1, tensor, tensor_1, mul_2, gates, sigmoid, mul_3, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_23, permute_21, view_24, view_25, permute_22, clone_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.mul, aten.sigmoid, aten.sigmoid_backward]
# Source node to ATen node mapping:
#   clone_2 => clone_2
#   convert_element_type_20 => convert_element_type_20
#   convert_element_type_21 => convert_element_type_21
#   convert_element_type_22 => convert_element_type_22
#   gates => view_15
#   mul_2 => mul_2
#   mul_3 => mul_3
#   mul_4 => mul_4
#   mul_5 => mul_5
#   out => permute_9, view_10, view_11
#   out_1 => view_12
#   permute_21 => permute_21
#   permute_22 => permute_22
#   sigmoid => sigmoid
#   sub_1 => sub_1
#   tensor => permute_10
#   tensor_1 => clone_1, view_13
#   view_19 => view_19
#   view_23 => view_23
#   view_24 => view_24
#   view_25 => view_25
# Graph fragment:
#   %mm_2 : Tensor "bf16[3024, 256][256, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %bmm_1 : Tensor "bf16[448, 27, 64][1728, 64, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %addmm : Tensor "bf16[3024, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_19 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3024, 256]), kwargs = {})
#   %view_10 : Tensor "bf16[4, 112, 27, 1, 1, 64][193536, 1728, 64, 64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [4, 112, 27, 1, 1, 64]), kwargs = {})
#   %permute_9 : Tensor "bf16[1, 4, 112, 27, 64, 1][64, 193536, 1728, 64, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [4, 0, 1, 2, 5, 3]), kwargs = {})
#   %view_11 : Tensor "bf16[1, 4, 112, 27, 64][64, 193536, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_9, [1, 4, 112, 27, 64]), kwargs = {})
#   %view_12 : Tensor "bf16[1, 4, 3024, 64][64, 193536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [1, 4, 3024, 64]), kwargs = {})
#   %permute_10 : Tensor "bf16[1, 3024, 4, 64][64, 64, 193536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_12, [0, 2, 1, 3]), kwargs = {})
#   %clone_1 : Tensor "bf16[1, 3024, 4, 64][774144, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_10,), kwargs = {memory_format: torch.contiguous_format})
#   %view_13 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_1, [1, 3024, 256]), kwargs = {})
#   %mul_2 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %view_13), kwargs = {})
#   %view_15 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3024, 256]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_15,), kwargs = {})
#   %mul_3 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %sigmoid), kwargs = {})
#   %convert_element_type_20 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_2, torch.float32), kwargs = {})
#   %convert_element_type_21 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_21), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_21, %sub_1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_20, %mul_4), kwargs = {})
#   %convert_element_type_22 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_5, torch.bfloat16), kwargs = {})
#   %view_23 : Tensor "bf16[1, 3024, 4, 64][774144, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_3, [1, 3024, 4, 64]), kwargs = {})
#   %permute_21 : Tensor "bf16[1, 4, 3024, 64][774144, 64, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 2, 1, 3]), kwargs = {})
#   %view_24 : Tensor "bf16[1, 4, 112, 27, 64][774144, 64, 6912, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_21, [1, 4, 112, 27, 64]), kwargs = {})
#   %view_25 : Tensor "bf16[1, 4, 112, 27, 64, 1][774144, 64, 6912, 256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_24, [1, 4, 112, 27, 64, 1]), kwargs = {})
#   %permute_22 : Tensor "bf16[4, 112, 27, 1, 1, 64][64, 6912, 256, 1, 774144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_25, [1, 2, 3, 5, 0, 4]), kwargs = {})
#   %clone_2 : Tensor "bf16[4, 112, 27, 1, 1, 64][193536, 1728, 64, 64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_22,), kwargs = {memory_format: torch.contiguous_format})
#   return %convert_element_type_22,%clone_2
triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_view_1 = async_compile.triton('triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr0': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 10838016}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_view_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 774144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x4 = xindex
    x0 = (xindex % 256)
    x1 = xindex // 256
    x2 = (xindex % 64)
    x3 = ((xindex // 64) % 4)
    tmp0 = tl.load(in_ptr0 + (x4), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (64*x1 + 193536*(x0 // 64) + ((x0 % 64))), None).to(tl.float32)
    tmp4 = tl.load(in_ptr2 + (x4), None).to(tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp5 = tl.sigmoid(tmp4)
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1.0
    tmp8 = tmp7 - tmp6
    tmp9 = tmp6 * tmp8
    tmp10 = tmp3 * tmp9
    tmp11 = tmp10.to(tl.float32)
    tmp12 = tmp0 * tmp5
    tl.store(out_ptr0 + (x4), tmp11, None)
    tl.store(out_ptr1 + (x2 + 64*x1 + 193536*x3), tmp12, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/x6/cx6cf2v257ul4hdhjrigcw7yhrdhmt5k3wftz6ookz4xwk4pkao5.py
# Topologically Sorted Source Nodes: [view_19, out, out_1, tensor, tensor_1, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, sum_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_20 => convert_element_type_20
#   convert_element_type_21 => convert_element_type_21
#   convert_element_type_22 => convert_element_type_22
#   gates => view_15
#   mul_2 => mul_2
#   mul_4 => mul_4
#   mul_5 => mul_5
#   out => permute_9, view_10, view_11
#   out_1 => view_12
#   sigmoid => sigmoid
#   sub_1 => sub_1
#   sum_2 => sum_2
#   tensor => permute_10
#   tensor_1 => clone_1, view_13
#   view_19 => view_19
#   view_20 => view_20
# Graph fragment:
#   %convert_element_type_22 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0" = PlaceHolder[target=convert_element_type_22]
#   %view_19 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3024, 256]), kwargs = {})
#   %view_10 : Tensor "bf16[4, 112, 27, 1, 1, 64][193536, 1728, 64, 64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [4, 112, 27, 1, 1, 64]), kwargs = {})
#   %permute_9 : Tensor "bf16[1, 4, 112, 27, 64, 1][64, 193536, 1728, 64, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [4, 0, 1, 2, 5, 3]), kwargs = {})
#   %view_11 : Tensor "bf16[1, 4, 112, 27, 64][64, 193536, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_9, [1, 4, 112, 27, 64]), kwargs = {})
#   %view_12 : Tensor "bf16[1, 4, 3024, 64][64, 193536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [1, 4, 3024, 64]), kwargs = {})
#   %permute_10 : Tensor "bf16[1, 3024, 4, 64][64, 64, 193536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_12, [0, 2, 1, 3]), kwargs = {})
#   %clone_1 : Tensor "bf16[1, 3024, 4, 64][774144, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_10,), kwargs = {memory_format: torch.contiguous_format})
#   %view_13 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_1, [1, 3024, 256]), kwargs = {})
#   %mul_2 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %view_13), kwargs = {})
#   %view_15 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3024, 256]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_15,), kwargs = {})
#   %convert_element_type_20 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_2, torch.float32), kwargs = {})
#   %convert_element_type_21 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_21), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_21, %sub_1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_20, %mul_4), kwargs = {})
#   %convert_element_type_22 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_5, torch.bfloat16), kwargs = {})
#   %view_20 : Tensor "bf16[3024, 256][256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_22, [3024, 256]), kwargs = {})
#   %sum_2 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_20, [0], True), kwargs = {dtype: torch.float32})
#   return %buf6
triton_red_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_2 = async_compile.triton('triton_red_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1597440, 'r0_': 0}}
)
@triton.jit
def triton_red_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 6144
    r0_numel = 126
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 256)
    x1 = xindex // 256
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 256*r0_2 + 32256*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask & xmask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/6s/c6s67sdhmnlskhqtd7i554ylser3mkemyd7xv6kyn6crv2fhthta.py
# Topologically Sorted Source Nodes: [view_19, out, out_1, tensor, tensor_1, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, sum_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_20 => convert_element_type_20
#   convert_element_type_21 => convert_element_type_21
#   convert_element_type_22 => convert_element_type_22
#   gates => view_15
#   mul_2 => mul_2
#   mul_4 => mul_4
#   mul_5 => mul_5
#   out => permute_9, view_10, view_11
#   out_1 => view_12
#   sigmoid => sigmoid
#   sub_1 => sub_1
#   sum_2 => sum_2
#   tensor => permute_10
#   tensor_1 => clone_1, view_13
#   view_19 => view_19
#   view_20 => view_20
# Graph fragment:
#   %buf6 : Tensor "f32[1, 256, 24][6144, 1, 256]cuda:0" = PlaceHolder[target=buf6]
#   %view_19 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3024, 256]), kwargs = {})
#   %view_10 : Tensor "bf16[4, 112, 27, 1, 1, 64][193536, 1728, 64, 64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [4, 112, 27, 1, 1, 64]), kwargs = {})
#   %permute_9 : Tensor "bf16[1, 4, 112, 27, 64, 1][64, 193536, 1728, 64, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [4, 0, 1, 2, 5, 3]), kwargs = {})
#   %view_11 : Tensor "bf16[1, 4, 112, 27, 64][64, 193536, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_9, [1, 4, 112, 27, 64]), kwargs = {})
#   %view_12 : Tensor "bf16[1, 4, 3024, 64][64, 193536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [1, 4, 3024, 64]), kwargs = {})
#   %permute_10 : Tensor "bf16[1, 3024, 4, 64][64, 64, 193536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_12, [0, 2, 1, 3]), kwargs = {})
#   %clone_1 : Tensor "bf16[1, 3024, 4, 64][774144, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_10,), kwargs = {memory_format: torch.contiguous_format})
#   %view_13 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_1, [1, 3024, 256]), kwargs = {})
#   %mul_2 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %view_13), kwargs = {})
#   %view_15 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3024, 256]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_15,), kwargs = {})
#   %convert_element_type_20 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_2, torch.float32), kwargs = {})
#   %convert_element_type_21 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_21), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_21, %sub_1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_20, %mul_4), kwargs = {})
#   %convert_element_type_22 : Tensor "bf16[1, 3024, 256][774144, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_5, torch.bfloat16), kwargs = {})
#   %view_20 : Tensor "bf16[3024, 256][256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_22, [3024, 256]), kwargs = {})
#   %sum_2 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_20, [0], True), kwargs = {dtype: torch.float32})
#   return %sum_2
triton_per_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_3 = async_compile.triton('triton_per_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 26624, 'r0_': 0}}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_3(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 24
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


# kernel path: /tmp/mf_real_inductor_3857048/d7/cd7aadesxavjhndf2w55dspuk5pqixkncoed2ayf3ht2yxtxivq3.py
# Topologically Sorted Source Nodes: [view_22, convert_element_type_30], Original ATen: [aten.view, aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_30 => convert_element_type_30
#   view_22 => view_22
# Graph fragment:
#   %mm_3 : Tensor "bf16[3024, 128][128, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %view_22 : Tensor "bf16[1, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1, 3024, 128]), kwargs = {})
#   %convert_element_type_30 : Tensor "f32[1, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_22, torch.float32), kwargs = {})
#   return %convert_element_type_30
triton_poi_fused__to_copy_view_4 = async_compile.triton('triton_poi_fused__to_copy_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3870720}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 387072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/u4/cu4bngedkqqg5yzkzihjzedp3fpvwczc4qpk7lloj4rou4wyonm6.py
# Topologically Sorted Source Nodes: [view_28, permute_26, permute_28, squeeze_1, convert_element_type_35, attn, mul_6, sum_3, neg, fma, convert_element_type_36, scalar_tensor_1, getitem_6, invert, where_1], Original ATen: [aten.view, aten.permute, aten.squeeze, aten._to_copy, aten._softmax, aten._softmax_backward_data, aten.masked_fill, aten.unsqueeze, aten.bitwise_not]
# Source node to ATen node mapping:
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
#   scalar_tensor_1 => full_default_2
#   squeeze_1 => squeeze_1
#   sum_3 => sum_3
#   view_28 => view_28
#   where_1 => where_1
# Graph fragment:
#   %bmm_3 : Tensor "bf16[448, 27, 54][1458, 54, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %where : Tensor "bf16[1, 4, 112, 27, 54][659456, 164864, 1472, 54, 1]cuda:0" = PlaceHolder[target=where]
#   %amax : Tensor "f32[1, 4, 112, 27, 1][12160, 3040, 27, 1, 1]cuda:0" = PlaceHolder[target=amax]
#   %sum_1 : Tensor "f32[1, 4, 112, 27, 1][12160, 3040, 27, 1, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %cat_2 : Tensor "b8[1, 112, 54][6144, 54, 1]cuda:0" = PlaceHolder[target=cat_2]
#   %sum_3 : Tensor "f32[1, 4, 112, 27, 1][12160, 3040, 27, 1, 12160]cuda:0" = PlaceHolder[target=sum_3]
#   %view_28 : Tensor "bf16[4, 112, 27, 54, 1, 1][163296, 1458, 54, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [4, 112, 27, 54, 1, 1]), kwargs = {})
#   %permute_26 : Tensor "bf16[1, 4, 112, 27, 1, 54][1, 163296, 1458, 54, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_28, [4, 0, 1, 2, 5, 3]), kwargs = {})
#   %permute_28 : Tensor "bf16[1, 4, 112, 27, 54, 1][1, 163296, 1458, 54, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_26, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %squeeze_1 : Tensor "bf16[1, 4, 112, 27, 54][1, 163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%permute_28, 5), kwargs = {})
#   %convert_element_type_35 : Tensor "f32[1, 4, 112, 27, 54][1, 163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%squeeze_1, torch.float32), kwargs = {})
#   %convert_element_type_2 : Tensor "f32[1, 4, 112, 27, 54][653184, 163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%where, torch.float32), kwargs = {})
#   %sub : Tensor "f32[1, 4, 112, 27, 54][653184, 163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_2, %amax), kwargs = {})
#   %exp : Tensor "f32[1, 4, 112, 27, 54][653184, 163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub,), kwargs = {})
#   %div : Tensor "f32[1, 4, 112, 27, 54][653184, 163296, 1458, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp, %sum_1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 4, 112, 27, 54][653184, 163296, 1458, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_35, %div), kwargs = {})
#   %sum_3 : Tensor "f32[1, 4, 112, 27, 1][12096, 3024, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_6, [-1], True), kwargs = {})
#   %neg : Tensor "f32[1, 4, 112, 27, 54][653184, 163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div,), kwargs = {})
#   %fma : Tensor "f32[1, 4, 112, 27, 54][653184, 163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.fma.default](args = (%neg, %sum_3, %mul_6), kwargs = {})
#   %convert_element_type_36 : Tensor "bf16[1, 4, 112, 27, 54][653184, 163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%fma, torch.bfloat16), kwargs = {})
#   %full_default_2 : Tensor "bf16[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_2 : Tensor "b8[1, 1, 112, 54][6144, 6048, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_2, 1), kwargs = {})
#   %unsqueeze_3 : Tensor "b8[1, 1, 112, 1, 54][6144, 6048, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 3), kwargs = {})
#   %bitwise_not : Tensor "b8[1, 1, 112, 1, 54][6048, 6048, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_3,), kwargs = {})
#   %where_1 : Tensor "bf16[1, 4, 112, 27, 54][653184, 163296, 1458, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default_2, %convert_element_type_36), kwargs = {})
#   return %sum_3,%where_1
triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_masked_fill_permute_squeeze_unsqueeze_view_5 = async_compile.triton('triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_masked_fill_permute_squeeze_unsqueeze_view_5', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*bf16', 'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*i1', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_masked_fill_permute_squeeze_unsqueeze_view_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 96768, 'r0_': 5231520}}
)
@triton.jit
def triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_masked_fill_permute_squeeze_unsqueeze_view_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 12096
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
    x4 = xindex
    x0 = (xindex % 27)
    x5 = xindex // 27
    x2 = xindex // 3024
    x6 = (xindex % 3024)
    x1 = ((xindex // 27) % 112)
    tmp0 = tl.load(in_out_ptr0 + (r0_3 + 54*x4), r0_mask & xmask, other=0.0).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (r0_3 + 54*x0 + 1472*x5), r0_mask & xmask, other=0.0).to(tl.float32)
    tmp4 = tl.load(in_ptr1 + (x6 + 3040*x2), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x6 + 3040*x2), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr3 + (r0_3 + 54*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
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
    tl.store(in_out_ptr0 + (r0_3 + 54*x4), tmp20, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/gs/cgs7bsxai5os4sndjinb2a54gsnk3ykbkmtnlkvvkmnxaswlujvv.py
# Topologically Sorted Source Nodes: [view_27, permute_25, permute_27, squeeze, slice_7, slice_8, full_1, _generalized_scatter, _generalized_scatter_1, add_1, constant_pad_nd_3], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_1 => add_1
#   constant_pad_nd_3 => constant_pad_nd_3
#   full_1 => full_default_3
#   permute_25 => permute_25
#   permute_27 => permute_27
#   slice_7 => slice_7
#   slice_8 => slice_8
#   squeeze => squeeze
#   view_27 => view_27
# Graph fragment:
#   %bmm_2 : Tensor "bf16[448, 54, 64][3456, 64, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %view_27 : Tensor "bf16[4, 112, 54, 1, 64, 1][387072, 3456, 64, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [4, 112, 54, 1, 64, 1]), kwargs = {})
#   %permute_25 : Tensor "bf16[1, 4, 112, 1, 64, 54][64, 387072, 3456, 1, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_27, [3, 0, 1, 5, 4, 2]), kwargs = {})
#   %permute_27 : Tensor "bf16[1, 4, 112, 54, 64, 1][64, 387072, 3456, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_25, [0, 1, 2, 5, 4, 3]), kwargs = {})
#   %squeeze : Tensor "bf16[1, 4, 112, 54, 64][64, 387072, 3456, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%permute_27, 5), kwargs = {})
#   %slice_7 : Tensor "bf16[1, 4, 112, 27, 64][64, 387072, 3456, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 3, 0, 27), kwargs = {})
#   %slice_8 : Tensor "bf16[1, 4, 112, 27, 64][64, 387072, 3456, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze, 3, 27, 54), kwargs = {})
#   %full_default_3 : Tensor "bf16[1, 4, 113, 27, 64][781056, 195264, 1728, 64, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([1, 4, 113, 27, 64], 0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "bf16[1, 4, 113, 27, 64][781056, 195264, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_3, %slice_8, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_1 : Tensor "bf16[1, 4, 113, 27, 64][781056, 195264, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_3, %slice_7, 2, 0, -1), kwargs = {})
#   %add_1 : Tensor "bf16[1, 4, 113, 27, 64][781056, 195264, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %constant_pad_nd_3 : Tensor "bf16[1, 4, 112, 27, 64][774144, 193536, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_1, [0, 0, 0, 0, -1, 0]), kwargs = {})
#   return %constant_pad_nd_3
triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_6 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6193152}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 774144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 1728) % 112)
    x0 = (xindex % 1728)
    x3 = xindex // 1728
    x4 = xindex
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = 1 + x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + (1728 + x0 + 3456*x3), tmp6, other=0.0).to(tl.float32)
    tmp8 = 0.0
    tmp9 = tl.where(tmp5, tmp7, tmp8)
    tmp10 = tl.full([1], 112, tl.int64)
    tmp11 = tmp3 < tmp10
    tmp12 = tmp11 & tmp2
    tmp13 = tl.load(in_ptr0 + (3456 + x0 + 3456*x3), tmp12, other=0.0).to(tl.float32)
    tmp14 = tl.where(tmp11, tmp13, tmp8)
    tmp15 = tmp9 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp2, tmp15, tmp16)
    tl.store(out_ptr0 + (x4), tmp17, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/fc/cfcl6vuanb53stubf45spumlm2577j3pspw3dxvpeamx6s3muy2t.py
# Topologically Sorted Source Nodes: [view_31, permute_32, permute_34, squeeze_2, full_1, slice_9, slice_10, _generalized_scatter_2, _generalized_scatter_3, add_2, constant_pad_nd_4], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.slice_backward, aten.slice, aten.add, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   _generalized_scatter_2 => slice_scatter_default_2
#   _generalized_scatter_3 => slice_scatter_default_3
#   add_2 => add_2
#   constant_pad_nd_4 => constant_pad_nd_4
#   full_1 => full_default_3
#   permute_32 => permute_32
#   permute_34 => permute_34
#   slice_10 => slice_10
#   slice_9 => slice_9
#   squeeze_2 => squeeze_2
#   view_31 => view_31
# Graph fragment:
#   %bmm_4 : Tensor "bf16[448, 64, 54][3456, 54, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %view_31 : Tensor "bf16[4, 112, 64, 1, 54, 1][387072, 3456, 54, 54, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [4, 112, 64, 1, 54, 1]), kwargs = {})
#   %permute_32 : Tensor "bf16[1, 4, 112, 1, 54, 64][54, 387072, 3456, 1, 1, 54]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_31, [3, 0, 1, 5, 4, 2]), kwargs = {})
#   %permute_34 : Tensor "bf16[1, 4, 112, 54, 64, 1][54, 387072, 3456, 1, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_32, [0, 1, 2, 4, 5, 3]), kwargs = {})
#   %squeeze_2 : Tensor "bf16[1, 4, 112, 54, 64][54, 387072, 3456, 1, 54]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%permute_34, 5), kwargs = {})
#   %full_default_3 : Tensor "bf16[1, 4, 113, 27, 64][781056, 195264, 1728, 64, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([1, 4, 113, 27, 64], 0), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_9 : Tensor "bf16[1, 4, 112, 27, 64][54, 387072, 3456, 1, 54]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze_2, 3, 0, 27), kwargs = {})
#   %slice_10 : Tensor "bf16[1, 4, 112, 27, 64][54, 387072, 3456, 1, 54]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%squeeze_2, 3, 27, 54), kwargs = {})
#   %slice_scatter_default_2 : Tensor "bf16[1, 4, 113, 27, 64][781056, 195264, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_3, %slice_10, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_3 : Tensor "bf16[1, 4, 113, 27, 64][781056, 195264, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_3, %slice_9, 2, 0, -1), kwargs = {})
#   %add_2 : Tensor "bf16[1, 4, 113, 27, 64][781056, 195264, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_2, %slice_scatter_default_3), kwargs = {})
#   %constant_pad_nd_4 : Tensor "bf16[1, 4, 112, 27, 64][774144, 193536, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_2, [0, 0, 0, 0, -1, 0]), kwargs = {})
#   return %constant_pad_nd_4
triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 32768, 'x': 32}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 3096576, 'x': 3096576}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 28672
    xnumel = 27
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y1 = ((yindex // 64) % 112)
    x3 = xindex
    y4 = yindex
    y0 = (yindex % 64)
    y5 = yindex // 64
    tmp0 = 1 + y1
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.broadcast_to(1 + y1, [YBLOCK, XBLOCK])
    tmp4 = tl.full([1, 1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + (27 + x3 + 54*y4), tmp6 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp8 = 0.0
    tmp9 = tl.where(tmp5, tmp7, tmp8)
    tmp10 = tl.full([1, 1], 112, tl.int64)
    tmp11 = tmp3 < tmp10
    tmp12 = tmp11 & tmp2
    tmp13 = tl.load(in_ptr0 + (3456 + x3 + 54*y4), tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp14 = tl.where(tmp11, tmp13, tmp8)
    tmp15 = tmp9 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp2, tmp15, tmp16)
    tl.store(out_ptr0 + (y0 + 64*x3 + 1728*y5), tmp17, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/mf/cmfwmbsqyjczq4qwmqvvulv3rqmh4le5zsn3qz2xa2hlikmsnsf7.py
# Topologically Sorted Source Nodes: [view_32, permute_33, permute_35, squeeze_3, mul_7], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.mul]
# Source node to ATen node mapping:
#   mul_7 => mul_7
#   permute_33 => permute_33
#   permute_35 => permute_35
#   squeeze_3 => squeeze_3
#   view_32 => view_32
# Graph fragment:
#   %bmm_5 : Tensor "bf16[448, 27, 64][1728, 64, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %view_32 : Tensor "bf16[4, 112, 27, 64, 1, 1][193536, 1728, 64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [4, 112, 27, 64, 1, 1]), kwargs = {})
#   %permute_33 : Tensor "bf16[1, 4, 112, 27, 1, 64][1, 193536, 1728, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_32, [4, 0, 1, 2, 5, 3]), kwargs = {})
#   %permute_35 : Tensor "bf16[1, 4, 112, 27, 64, 1][1, 193536, 1728, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_33, [0, 1, 2, 3, 5, 4]), kwargs = {})
#   %squeeze_3 : Tensor "bf16[1, 4, 112, 27, 64][1, 193536, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%permute_35, 5), kwargs = {})
#   %mul_7 : Tensor "bf16[1, 4, 112, 27, 64][774144, 193536, 1728, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_3, 0.125), kwargs = {})
#   return %mul_7
triton_poi_fused_mul_permute_squeeze_view_8 = async_compile.triton('triton_poi_fused_mul_permute_squeeze_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_permute_squeeze_view_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4644864}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_permute_squeeze_view_8(in_out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 774144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), None).to(tl.float32)
    tmp1 = 0.125
    tmp2 = tmp0 * tmp1
    tl.store(in_out_ptr0 + (x0), tmp2, None)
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
        cat_2, where, amax, sum_1, bmm_1, view_14, addmm, view_16, permute_15, permute_17, permute_23, permute_24, permute_30, permute_31, tangents_1 = args
        args.clear()
        assert_size_stride(cat_2, (1, 112, 54), (6144, 54, 1))
        assert_size_stride(where, (1, 4, 112, 27, 54), (659456, 164864, 1472, 54, 1))
        assert_size_stride(amax, (1, 4, 112, 27, 1), (12160, 3040, 27, 1, 1))
        assert_size_stride(sum_1, (1, 4, 112, 27, 1), (12160, 3040, 27, 1, 1))
        assert_size_stride(bmm_1, (448, 27, 64), (1728, 64, 1))
        assert_size_stride(view_14, (3024, 128), (128, 1))
        assert_size_stride(addmm, (3024, 256), (256, 1))
        assert_size_stride(view_16, (3024, 256), (256, 1))
        assert_size_stride(permute_15, (128, 256), (256, 1))
        assert_size_stride(permute_17, (256, 128), (128, 1))
        assert_size_stride(permute_23, (448, 54, 27), (1472, 1, 54))
        assert_size_stride(permute_24, (448, 64, 54), (3456, 1, 64))
        assert_size_stride(permute_30, (448, 64, 27), (1728, 1, 64))
        assert_size_stride(permute_31, (448, 54, 64), (3456, 64, 1))
        assert_size_stride(tangents_1, (1, 3024, 128), (387072, 128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((128, 256), (256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_18, permute_13, permute_16], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:328
            extern_kernels.mm(reinterpret_tensor(tangents_1, (128, 3024), (1, 128), 0), view_16, out=buf0)
            del view_16
            buf1 = empty_strided_cuda((3024, 256), (256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_18, mm_2], Original ATen: [aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:329
            extern_kernels.mm(reinterpret_tensor(tangents_1, (3024, 128), (128, 1), 0), permute_15, out=buf1)
            del permute_15
            del tangents_1
            buf2 = empty_strided_cuda((128, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_19], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_0:330
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(buf0, buf2, 32768, stream=stream0)
            del buf0
            buf3 = empty_strided_cuda((1, 3024, 256), (774144, 256, 1), torch.bfloat16)
            buf10 = empty_strided_cuda((4, 112, 27, 1, 1, 64), (193536, 1728, 64, 64, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, out, out_1, tensor, tensor_1, mul_2, gates, sigmoid, mul_3, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_23, permute_21, view_24, view_25, permute_22, clone_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.mul, aten.sigmoid, aten.sigmoid_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_view_1:331
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_view_1.run(buf1, bmm_1, addmm, buf3, buf10, 774144, stream=stream0)
            del addmm
            del bmm_1
            del buf1
            buf4 = empty_strided_cuda((3024, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, out, out_1, tensor, tensor_1, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, mm_3], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:332
            extern_kernels.mm(reinterpret_tensor(buf3, (3024, 256), (256, 1), 0), permute_17, out=buf4)
            del permute_17
            buf5 = empty_strided_cuda((256, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, out, out_1, tensor, tensor_1, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, permute_18, permute_20], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:333
            extern_kernels.mm(reinterpret_tensor(buf3, (256, 3024), (1, 256), 0), view_14, out=buf5)
            del view_14
            buf6 = empty_strided_cuda((1, 256, 24), (6144, 1, 256), torch.float32)
            # Topologically Sorted Source Nodes: [view_19, out, out_1, tensor, tensor_1, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, sum_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_red_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_2:334
            stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_2.run(buf3, buf6, 6144, 126, stream=stream0)
            buf7 = empty_strided_cuda((1, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_19, out, out_1, tensor, tensor_1, mul_2, gates, sigmoid, convert_element_type_20, convert_element_type_21, sub_1, mul_4, mul_5, convert_element_type_22, view_20, sum_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.mul, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_per_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_3:335
            stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_mul_permute_sigmoid_sigmoid_backward_sum_view_3.run(buf6, buf7, 256, 24, stream=stream0)
            del buf6
            buf8 = empty_strided_cuda((256, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_29], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_0:336
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(buf5, buf8, 32768, stream=stream0)
            del buf5
            buf9 = empty_strided_cuda((1, 3024, 128), (387072, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_22, convert_element_type_30], Original ATen: [aten.view, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_view_4:337
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_view_4.run(buf4, buf9, 387072, stream=stream0)
            del buf4
            buf11 = empty_strided_cuda((448, 54, 64), (3456, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, gates, sigmoid, mul_3, view_23, permute_21, view_24, view_25, permute_22, clone_2, view_26, bmm_2], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.permute, aten.clone, aten._unsafe_view, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:338
            extern_kernels.bmm(permute_23, reinterpret_tensor(buf10, (448, 27, 64), (1728, 64, 1), 0), out=buf11)
            del permute_23
            buf12 = empty_strided_cuda((448, 27, 54), (1458, 54, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_19, gates, sigmoid, mul_3, view_23, permute_21, view_24, view_25, permute_22, clone_2, view_26, bmm_3], Original ATen: [aten.view, aten.sigmoid, aten.mul, aten.permute, aten.clone, aten._unsafe_view, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:339
            extern_kernels.bmm(reinterpret_tensor(buf10, (448, 27, 64), (1728, 64, 1), 0), permute_24, out=buf12)
            del permute_24
            buf14 = reinterpret_tensor(buf12, (1, 4, 112, 27, 54), (653184, 163296, 1458, 54, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [view_28, permute_26, permute_28, squeeze_1, convert_element_type_35, attn, mul_6, sum_3, neg, fma, convert_element_type_36, scalar_tensor_1, getitem_6, invert, where_1], Original ATen: [aten.view, aten.permute, aten.squeeze, aten._to_copy, aten._softmax, aten._softmax_backward_data, aten.masked_fill, aten.unsqueeze, aten.bitwise_not]
            # [Provenance debug handles] triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_masked_fill_permute_squeeze_unsqueeze_view_5:340
            stream0 = get_raw_stream(0)
            triton_per_fused__softmax__softmax_backward_data__to_copy_bitwise_not_masked_fill_permute_squeeze_unsqueeze_view_5.run(buf14, where, amax, sum_1, cat_2, 12096, 54, stream=stream0)
            del amax
            del cat_2
            del sum_1
            del where
            buf15 = empty_strided_cuda((448, 64, 54), (3456, 54, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_29, permute_29, view_30, bmm_4], Original ATen: [aten.view, aten.permute, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:341
            extern_kernels.bmm(permute_30, reinterpret_tensor(buf14, (448, 27, 54), (1458, 54, 1), 0), out=buf15)
            del permute_30
            buf16 = reinterpret_tensor(buf10, (448, 27, 64), (1728, 64, 1), 0); del buf10  # reuse
            # Topologically Sorted Source Nodes: [view_29, permute_29, view_30, bmm_5], Original ATen: [aten.view, aten.permute, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:342
            extern_kernels.bmm(reinterpret_tensor(buf14, (448, 27, 54), (1458, 54, 1), 0), permute_31, out=buf16)
            del permute_31
            buf17 = reinterpret_tensor(buf3, (1, 4, 112, 27, 64), (774144, 193536, 1728, 64, 1), 0); del buf3  # reuse
            # Topologically Sorted Source Nodes: [view_27, permute_25, permute_27, squeeze, slice_7, slice_8, full_1, _generalized_scatter, _generalized_scatter_1, add_1, constant_pad_nd_3], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_6:343
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_6.run(buf11, buf17, 774144, stream=stream0)
            del buf11
            buf18 = empty_strided_cuda((1, 4, 112, 27, 64), (774144, 193536, 1728, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [view_31, permute_32, permute_34, squeeze_2, full_1, slice_9, slice_10, _generalized_scatter_2, _generalized_scatter_3, add_2, constant_pad_nd_4], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.slice_backward, aten.slice, aten.add, aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7:344
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_permute_slice_slice_backward_squeeze_view_7.run(buf15, buf18, 28672, 27, stream=stream0)
            del buf15
            buf19 = reinterpret_tensor(buf16, (1, 4, 112, 27, 64), (774144, 193536, 1728, 64, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [view_32, permute_33, permute_35, squeeze_3, mul_7], Original ATen: [aten.view, aten.permute, aten.squeeze, aten.mul]
            # [Provenance debug handles] triton_poi_fused_mul_permute_squeeze_view_8:345
            stream0 = get_raw_stream(0)
            triton_poi_fused_mul_permute_squeeze_view_8.run(buf19, 774144, stream=stream0)
        return (reinterpret_tensor(buf19, (1, 4, 3024, 64), (774144, 193536, 64, 1), 0), buf14, reinterpret_tensor(buf18, (1, 4, 3024, 64), (774144, 193536, 64, 1), 0), reinterpret_tensor(buf17, (1, 4, 3024, 64), (774144, 193536, 64, 1), 0), buf8, reinterpret_tensor(buf7, (256, ), (1, ), 0), buf9, buf2, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    cat_2 = rand_strided((1, 112, 54), (6144, 54, 1), device='cuda:0', dtype=torch.bool)
    where = rand_strided((1, 4, 112, 27, 54), (659456, 164864, 1472, 54, 1), device='cuda:0', dtype=torch.bfloat16)
    amax = rand_strided((1, 4, 112, 27, 1), (12160, 3040, 27, 1, 1), device='cuda:0', dtype=torch.float32)
    sum_1 = rand_strided((1, 4, 112, 27, 1), (12160, 3040, 27, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_1 = rand_strided((448, 27, 64), (1728, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    view_14 = rand_strided((3024, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    addmm = rand_strided((3024, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    view_16 = rand_strided((3024, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_15 = rand_strided((128, 256), (256, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_17 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_23 = rand_strided((448, 54, 27), (1472, 1, 54), device='cuda:0', dtype=torch.bfloat16)
    permute_24 = rand_strided((448, 64, 54), (3456, 1, 64), device='cuda:0', dtype=torch.bfloat16)
    permute_30 = rand_strided((448, 64, 27), (1728, 1, 64), device='cuda:0', dtype=torch.bfloat16)
    permute_31 = rand_strided((448, 54, 64), (3456, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 3024, 128), (387072, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([cat_2, where, amax, sum_1, bmm_1, view_14, addmm, view_16, permute_15, permute_17, permute_23, permute_24, permute_30, permute_31, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
