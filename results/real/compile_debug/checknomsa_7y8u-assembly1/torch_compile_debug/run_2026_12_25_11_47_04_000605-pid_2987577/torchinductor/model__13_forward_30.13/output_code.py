# AOT ID: ['13_forward']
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


# kernel path: /tmp/mf_real_inductor_3857048/ha/chapaguql6p4wa75p5x2dyskttxejsxlkia6ut5yz27qdz7zlszc.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten._to_copy, aten.t]
# Source node to ATen node mapping:
#   input_1 => convert_element_type, permute
# Graph fragment:
#   %primals_1 : Tensor "f32[16, 16][16, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %convert_element_type : Tensor "bf16[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_1, torch.bfloat16), kwargs = {})
#   %permute : Tensor "bf16[16, 16][1, 16]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convert_element_type, [1, 0]), kwargs = {})
#   return %permute
triton_poi_fused__to_copy_t_0 = async_compile.triton('triton_poi_fused__to_copy_t_0', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_t_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2048}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_t_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 256
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/uo/cuo523uvdsvgi2agjmfwwb46rtre3bav7vkufdzjownujtkglefk.py
# Topologically Sorted Source Nodes: [input_1, input_2, le_3], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
# Source node to ATen node mapping:
#   input_1 => view_1
#   input_2 => relu
#   le_3 => le_3
# Graph fragment:
#   %mm : Tensor "bf16[170586, 16][16, 1]cuda:0" = PlaceHolder[target=mm]
#   %relu : Tensor "bf16[1, 117, 27, 54, 16][2733120, 23360, 864, 16, 1]cuda:0" = PlaceHolder[target=relu]
#   %view_1 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 117, 27, 54, 16]), kwargs = {})
#   %relu : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_1,), kwargs = {})
#   %le_3 : Tensor "b8[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
#   return %relu,%le_3
triton_poi_fused__unsafe_view_relu_threshold_backward_1 = async_compile.triton('triton_poi_fused__unsafe_view_relu_threshold_backward_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'out_ptr1': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_relu_threshold_backward_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 21835008}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_threshold_backward_1(in_ptr0, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2729376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 23328)
    x1 = xindex // 23328
    tmp0 = tl.load(in_ptr0 + (x2), xmask).to(tl.float32)
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = triton_helpers.maximum(tmp1, tmp0)
    tmp3 = 0.0
    tmp4 = tmp2 <= tmp3
    tl.store(out_ptr0 + (x0 + 23360*x1), tmp2, xmask)
    tl.store(out_ptr1 + (x0 + 23424*x1), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ng/cng3lwrmw6jwovojjranuhad6t4xnkilanyrknzncn5rostxrsow.py
# Topologically Sorted Source Nodes: [input_1, input_2, input_3], Original ATen: [aten._unsafe_view, aten.relu, aten.view]
# Source node to ATen node mapping:
#   input_1 => view_1
#   input_2 => relu
#   input_3 => view_2
# Graph fragment:
#   %relu : Tensor "bf16[1, 117, 27, 54, 16][2733120, 23360, 864, 16, 1]cuda:0" = PlaceHolder[target=relu]
#   %view_1 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 117, 27, 54, 16]), kwargs = {})
#   %relu : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_1,), kwargs = {})
#   %view_2 : Tensor "bf16[170586, 16][16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%relu, [170586, 16]), kwargs = {})
#   return %view_2
triton_poi_fused__unsafe_view_relu_view_2 = async_compile.triton('triton_poi_fused__unsafe_view_relu_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_relu_view_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 16376256}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_view_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2729376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 16)
    x1 = xindex // 16
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 16*((x1 % 1458)) + 23360*(x1 // 1458)), xmask).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/yv/cyvo4ppfszi6fxjiiukgsv7b3gp4vuzxbdf3ex7hxcyygkkg4c7j.py
# Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_1
# Graph fragment:
#   %view_2 : Tensor "bf16[170586, 16][16, 1]cuda:0" = PlaceHolder[target=view_2]
#   %constant_pad_nd_default_1 : Tensor "bf16[170592, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_2, [0, 0, 0, 6]), kwargs = {})
#   return %constant_pad_nd_default_1
triton_poi_fused_mm_3 = async_compile.triton('triton_poi_fused_mm_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 16376640}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2729472
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 16
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 170586, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/e5/ce57sdpzaopasobvl5xqk6oabycoc5iwqp2aepohnxzn5gfkvgci.py
# Topologically Sorted Source Nodes: [, input_5, atompair_feats], Original ATen: [aten.mm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#    => slice_tensor
#   atompair_feats => add
#   input_5 => view_5
# Graph fragment:
#   %mm_default : Tensor "bf16[170592, 16][16, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %primals_2 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %slice_tensor : Tensor "bf16[170586, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default, 0, 0, -6), kwargs = {})
#   %view_5 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor, [1, 117, 27, 54, 16]), kwargs = {})
#   %add : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_5, %primals_2), kwargs = {})
#   return %add
triton_poi_fused__unsafe_view_add_mm_4 = async_compile.triton('triton_poi_fused__unsafe_view_add_mm_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*bf16', 'in_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_mm_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 21835008}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_mm_4(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2729376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/75/c75b4eot7ltsvsktf3ez2bjuh6iqdxlnga2j5mn67xluyoxjlo53.py
# Topologically Sorted Source Nodes: [input_6], Original ATen: [aten._to_copy, aten.t]
# Source node to ATen node mapping:
#   input_6 => convert_element_type_9, permute_3
# Graph fragment:
#   %primals_5 : Tensor "f32[384, 128][128, 1]cuda:0" = PlaceHolder[target=primals_5]
#   %convert_element_type_9 : Tensor "bf16[384, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_5, torch.bfloat16), kwargs = {})
#   %permute_3 : Tensor "bf16[128, 384][1, 128]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convert_element_type_9, [1, 0]), kwargs = {})
#   return %permute_3
triton_poi_fused__to_copy_t_5 = async_compile.triton('triton_poi_fused__to_copy_t_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_t_5', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 393216}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_t_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/tf/ctfav2k53xvonhybotguhusyliqma6smdlg4n6vxh7fycntkseya.py
# Topologically Sorted Source Nodes: [mask, sum_1, le, all_1, _assert_async, cumsum_indices, unsqueeze_1, invert], Original ATen: [aten.gt, aten.sum, aten.le, aten.all, aten._assert_async, aten.cumsum, aten.unsqueeze, aten.bitwise_not]
# Source node to ATen node mapping:
#   _assert_async => _assert_async
#   all_1 => any_1, logical_not, logical_not_1
#   cumsum_indices => cumsum_1
#   invert => bitwise_not
#   le => le
#   mask => gt
#   sum_1 => sum_1
#   unsqueeze_1 => unsqueeze_2
# Graph fragment:
#   %primals_7 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %sum_1 : Tensor "i64[1][1]cuda:0" = PlaceHolder[target=sum_1]
#   %logical_not_1 : Tensor "b8[][]cuda:0" = PlaceHolder[target=logical_not_1]
#   %gt : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%primals_7, 0), kwargs = {})
#   %sum_1 : Tensor "i64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%primals_7, [-1]), kwargs = {})
#   %le : Tensor "b8[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%sum_1, 3136), kwargs = {})
#   %logical_not : Tensor "b8[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le,), kwargs = {})
#   %any_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%logical_not,), kwargs = {})
#   %logical_not_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %_assert_async : [num_users=0] = call_function[target=torch.ops.aten._assert_async.msg](args = (%logical_not_1, One of the lengths given exceeds the total sequence length of the features passed in.), kwargs = {})
#   %cumsum_1 : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cumsum.default](args = (%primals_7, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%gt, -1), kwargs = {})
#   %bitwise_not : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_2,), kwargs = {})
#   return %sum_1,%cumsum_1,%bitwise_not,%logical_not_1,%_assert_async
triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_6 = async_compile.triton('triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton.jit
def _triton_helper_fn_add0(arg0_0, arg1_0):
    tmp0 = arg0_0 + arg1_0
    return tmp0

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr1': '*i64', 'out_ptr2': '*i1', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 9984}}
)
@triton.jit
def triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_6(in_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 384
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.int64)
    tmp5 = tmp0.to(tl.int64)
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp7, = tl.associative_scan((tmp6,), 1, _triton_helper_fn_add0)
    tmp8 = tl.full([1, 1], 0, tl.int64)
    tmp9 = tmp0 > tmp8
    tmp10 = tmp9 == 0
    tmp11 = tl.full([1, 1], 3136, tl.int64)
    tmp12 = tmp4 <= tmp11
    tmp13 = tmp12 == 0
    tmp14 = tmp13 == 0
    tl.device_assert(tmp14, 'One of the lengths given exceeds the total sequence length of the features passed in.')
    tl.store(out_ptr1 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp7, r0_mask)
    tl.store(out_ptr2 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp10, r0_mask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/33/c33b7lkvtjfrkp2ubbqsab7nm35gq2ixm6svho5aun6lpx5t4pnt.py
# Topologically Sorted Source Nodes: [input_6, input_7, cumsum_feats, le_1], Original ATen: [aten._unsafe_view, aten.relu, aten.cumsum, aten.threshold_backward]
# Source node to ATen node mapping:
#   cumsum_feats => cumsum
#   input_6 => view_7
#   input_7 => relu_2
#   le_1 => le_1
# Graph fragment:
#   %mm_3 : Tensor "bf16[3136, 384][384, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %view_7 : Tensor "bf16[1, 3136, 384][1204224, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1, 3136, 384]), kwargs = {})
#   %relu_2 : Tensor "bf16[1, 3136, 384][1204224, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_7,), kwargs = {})
#   %cumsum : Tensor "f32[1, 3136, 384][1204224, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cumsum.default](args = (%relu_2, 1), kwargs = {dtype: torch.float32})
#   %le_1 : Tensor "b8[1, 3136, 384][1204224, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu_2, 0), kwargs = {})
#   return %cumsum,%le_1
triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_7 = async_compile.triton('triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton.jit
def _triton_helper_fn_add0(arg0_0, arg1_0):
    tmp0 = arg0_0 + arg1_0
    return tmp0

@triton_heuristics.split_scan(
    size_hints={'x': 512, 'r0_': 4096},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'out_ptr1': '*i1', 'ws_ptr': '*u8', 'xnumel': 'i32', 'r0_numel': 'i32', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'SplitScanGrid', 'autotune_hints': set(), 'kernel_name': 'triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_7', 'mutated_arg_names': ['ws_ptr'], 'optimize_mem': False, 'no_x_dim': True, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 14450688, 'r0_': 0}}
)
@triton.jit
def triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_7(in_ptr0, out_ptr0, out_ptr1, ws_ptr, xnumel, r0_numel, R0_BLOCK : tl.constexpr):
    xnumel = 384
    XBLOCK: tl.constexpr = 1
    r0_numel = 3136
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(1) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = xindex < xnumel
    r0_offset = tl.program_id(0) * R0_BLOCK
    r0_index = r0_offset + tl.arange(0, R0_BLOCK)[:]
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 384*r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp4 = tl.num_programs(0)
    tmp5 = ws_ptr.to(tl.pointer_type(tl.uint64)) + xoffset * 1 * tmp4
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = triton_helpers.maximum(tmp1, tmp0)
    tmp3 = tmp2.to(tl.float32)
    tmp6 = tmp3.to(tl.float32)
    tmp7 = tl.broadcast_to(tmp6, [R0_BLOCK])
    tmp8 = tl.reduce(tmp7, 0, _triton_helper_fn_add0)
    tmp9 = triton_helpers.exclusive_scan_decoupled_lookback(
        tmp5,
        tmp8,
        tl.program_id(0),
        _triton_helper_fn_add0,
        DTYPE_VALUE_AS_UINT=tl.uint32,
        DTYPE_PACK=tl.uint64,
    )
    tmp10 = tl.associative_scan(tmp7, 0, _triton_helper_fn_add0)
    tmp11 = _triton_helper_fn_add0(tmp9, tmp10)
    tmp12 = tl.where(roffset == 0, tmp10, tmp11)
    tmp13 = 0.0
    tmp14 = tmp2 <= tmp13
    tl.store(out_ptr0 + (x0 + 384*r0_1), tmp12, r0_mask)
    tl.store(out_ptr1 + (x0 + 384*r0_1), tmp14, r0_mask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ec/cecrzu3vdshoy4e3awum4jo4sr27wwwlzihvefhyamwspquh7mwm.py
# Topologically Sorted Source Nodes: [cumsum_indices_1], Original ATen: [aten.constant_pad_nd]
# Source node to ATen node mapping:
#   cumsum_indices_1 => constant_pad_nd_1
# Graph fragment:
#   %cumsum_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=cumsum_1]
#   %constant_pad_nd_1 : Tensor "i64[1, 385][385, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%cumsum_1, [1, 0], 0.0), kwargs = {})
#   return %constant_pad_nd_1
triton_poi_fused_constant_pad_nd_8 = async_compile.triton('triton_poi_fused_constant_pad_nd_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_8', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 9232}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 385
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = (-1) + x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + ((-1) + x0), tmp2 & xmask, other=0.0)
    tl.store(out_ptr0 + (x0), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/zk/czkqfggaewetmns2zov5b3dnixns5scr6t25lk46pmrhy6i7jz4m.py
# Topologically Sorted Source Nodes: [cumsum_feats_1, cumsum_indices_2, sel_cumsum, getitem, getitem_1, summed, clamp, unsqueeze, avg, avg_1, single_inputs, single_init], Original ATen: [aten.constant_pad_nd, aten.unsqueeze, aten.expand, aten.gather, aten.slice, aten.sub, aten.clamp, aten.div, aten.masked_fill, aten.cat, aten._to_copy]
# Source node to ATen node mapping:
#   avg => div
#   avg_1 => full_default, where
#   clamp => clamp_min
#   cumsum_feats_1 => constant_pad_nd
#   cumsum_indices_2 => expand, unsqueeze
#   getitem => slice_1
#   getitem_1 => slice_2
#   sel_cumsum => gather
#   single_init => convert_element_type_12
#   single_inputs => cat
#   summed => sub
#   unsqueeze => unsqueeze_1
# Graph fragment:
#   %bitwise_not : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=bitwise_not]
#   %constant_pad_nd_1 : Tensor "i64[1, 385][385, 1]cuda:0" = PlaceHolder[target=constant_pad_nd_1]
#   %cumsum : Tensor "f32[1, 3136, 384][1204224, 384, 1]cuda:0" = PlaceHolder[target=cumsum]
#   %primals_7 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %primals_8 : Tensor "f32[1, 384, 33][12672, 33, 1]cuda:0" = PlaceHolder[target=primals_8]
#   %cat : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0" = PlaceHolder[target=cat]
#   %constant_pad_nd : Tensor "f32[1, 3137, 384][1204608, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%cumsum, [0, 0, 1, 0], 0.0), kwargs = {})
#   %unsqueeze : Tensor "i64[1, 385, 1][385, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%constant_pad_nd_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 385, 384][385, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 384]), kwargs = {})
#   %gather : Tensor "f32[1, 385, 384][147840, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.gather.default](args = (%constant_pad_nd, -2, %expand), kwargs = {})
#   %slice_1 : Tensor "f32[1, 384, 384][147840, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%gather, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_2 : Tensor "f32[1, 384, 384][147840, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%gather, 1, 0, -1), kwargs = {})
#   %sub : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_1, %slice_2), kwargs = {})
#   %clamp_min : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%primals_7, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, -1), kwargs = {})
#   %div : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub, %unsqueeze_1), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %div), kwargs = {})
#   %cat : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%where, %primals_8], -1), kwargs = {})
#   %convert_element_type_12 : Tensor "bf16[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%cat, torch.bfloat16), kwargs = {})
#   return %cat,%convert_element_type_12
triton_poi_fused__to_copy_cat_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_9 = async_compile.triton('triton_poi_fused__to_copy_cat_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*i64', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_cat_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_9', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_cat_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 160128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 417)
    x1 = xindex // 417
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 384, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tmp6 = tl.load(in_ptr1 + (1 + x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.full([XBLOCK], 3137, tl.int32)
    tmp8 = tmp6 + tmp7
    tmp9 = tmp6 < 0
    tmp10 = tl.where(tmp9, tmp8, tmp6)
    tl.device_assert(((0 <= tl.broadcast_to(tmp10, [XBLOCK])) & (tl.broadcast_to(tmp10, [XBLOCK]) < 3137)) | ~(tmp4 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp10, [XBLOCK]) < 3137")
    tmp12 = tl.broadcast_to((-1) + tmp10, [XBLOCK])
    tmp13 = tmp12.to(tl.int32)
    tmp14 = tl.full([1], 0, tl.int64)
    tmp15 = tmp13 >= tmp14
    tmp16 = tmp15 & tmp4
    tmp17 = tl.load(in_ptr2 + ((-384) + 384*tmp10 + (x0)), tmp16 & tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr1 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tmp18 + tmp7
    tmp20 = tmp18 < 0
    tmp21 = tl.where(tmp20, tmp19, tmp18)
    tl.device_assert(((0 <= tl.broadcast_to(tmp21, [XBLOCK])) & (tl.broadcast_to(tmp21, [XBLOCK]) < 3137)) | ~(tmp4 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp21, [XBLOCK]) < 3137")
    tmp23 = tl.broadcast_to((-1) + tmp21, [XBLOCK])
    tmp24 = tmp23.to(tl.int32)
    tmp25 = tmp24 >= tmp14
    tmp26 = tmp25 & tmp4
    tmp27 = tl.load(in_ptr2 + ((-384) + 384*tmp21 + (x0)), tmp26 & tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp17 - tmp27
    tmp29 = tl.load(in_ptr3 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.full([1], 1, tl.int64)
    tmp31 = triton_helpers.maximum(tmp29, tmp30)
    tmp32 = tmp31.to(tl.float32)
    tmp33 = (tmp28 / tmp32)
    tmp34 = 0.0
    tmp35 = tl.where(tmp5, tmp34, tmp33)
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp4, tmp35, tmp36)
    tmp38 = tmp0 >= tmp3
    tmp39 = tl.full([1], 417, tl.int64)
    tmp40 = tmp0 < tmp39
    tmp41 = tl.load(in_ptr4 + (33*x1 + ((-384) + x0)), tmp38 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.where(tmp4, tmp37, tmp41)
    tmp43 = tmp42.to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp42, xmask)
    tl.store(out_ptr1 + (x2), tmp43, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/qx/cqx3ua7ckiz2mg2pe523dhuxy7vshpzgvbbnl2do4ajwcdh76hyl.py
# Topologically Sorted Source Nodes: [single_init], Original ATen: [aten._to_copy, aten.t]
# Source node to ATen node mapping:
#   single_init => convert_element_type_13, permute_4
# Graph fragment:
#   %primals_9 : Tensor "f32[384, 417][417, 1]cuda:0" = PlaceHolder[target=primals_9]
#   %convert_element_type_13 : Tensor "bf16[384, 417][417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_9, torch.bfloat16), kwargs = {})
#   %permute_4 : Tensor "bf16[417, 384][1, 417]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convert_element_type_13, [1, 0]), kwargs = {})
#   return %permute_4
triton_poi_fused__to_copy_t_10 = async_compile.triton('triton_poi_fused__to_copy_t_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_t_10', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1281024}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_t_10(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 160128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/fy/cfytzluazwn6zxz5siq46saqzvqhvqxno3cpmds763kaa4es6x2t.py
# Topologically Sorted Source Nodes: [linear_5], Original ATen: [aten._to_copy, aten.t]
# Source node to ATen node mapping:
#   linear_5 => convert_element_type_17, permute_5
# Graph fragment:
#   %primals_10 : Tensor "f32[256, 417][417, 1]cuda:0" = PlaceHolder[target=primals_10]
#   %convert_element_type_17 : Tensor "bf16[256, 417][417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_10, torch.bfloat16), kwargs = {})
#   %permute_5 : Tensor "bf16[417, 256][1, 417]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convert_element_type_17, [1, 0]), kwargs = {})
#   return %permute_5
triton_poi_fused__to_copy_t_11 = async_compile.triton('triton_poi_fused__to_copy_t_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_t_11', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 854016}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_t_11(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 106752
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/d2/cd2nia6lhsvjmejt7rwof3u65mfxwxfgcblkye3wectwx73afrvn.py
# Topologically Sorted Source Nodes: [ge, molecule_ids], Original ATen: [aten.ge, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   ge => ge
#   molecule_ids => full_default_1, where_1
# Graph fragment:
#   %primals_11 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_11]
#   %ge : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%primals_11, 0), kwargs = {})
#   %full_default_1 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 20), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%ge, %primals_11, %full_default_1), kwargs = {})
#   return %where_1
triton_poi_fused_ge_scalar_tensor_where_12 = async_compile.triton('triton_poi_fused_ge_scalar_tensor_where_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_ge_scalar_tensor_where_12', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 9216}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_ge_scalar_tensor_where_12(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 20, tl.int64)
    tmp4 = tl.where(tmp2, tmp0, tmp3)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/34/c34cddv2n7u6uyozheh7bwyjxkpb75tbefr4d7sus6h6elznvdgm.py
# Topologically Sorted Source Nodes: [single_init, single_molecule_embed, single_init_1], Original ATen: [aten._unsafe_view, aten.embedding, aten.add]
# Source node to ATen node mapping:
#   single_init => view_9
#   single_init_1 => add_3
#   single_molecule_embed => embedding
# Graph fragment:
#   %mm_4 : Tensor "bf16[384, 384][384, 1]cuda:0" = PlaceHolder[target=mm_4]
#   %where_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=where_1]
#   %primals_12 : Tensor "f32[33, 384][384, 1]cuda:0" = PlaceHolder[target=primals_12]
#   %view_9 : Tensor "bf16[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [1, 384, 384]), kwargs = {})
#   %embedding : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_12, %where_1), kwargs = {})
#   %add_3 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_9, %embedding), kwargs = {})
#   return %add_3
triton_poi_fused__unsafe_view_add_embedding_13 = async_compile.triton('triton_poi_fused__unsafe_view_add_embedding_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_embedding_13', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_embedding_13(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 147456
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x1 = xindex // 384
    x0 = (xindex % 384)
    tmp0 = tl.load(in_ptr0 + (x2), None).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last')
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tl.full([XBLOCK], 33, tl.int32)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp2 < 0
    tmp6 = tl.where(tmp5, tmp4, tmp2)
    tl.device_assert((0 <= tmp6) & (tmp6 < 33), "index out of bounds: 0 <= tmp6 < 33")
    tmp8 = tl.load(in_ptr2 + (x0 + 384*tmp6), None)
    tmp9 = tmp1 + tmp8
    tl.store(out_ptr0 + (x2), tmp9, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/do/cdoqrlto3ttioxjfr5gjckjcohpggobqdu7wavc56mst5fdvic3p.py
# Topologically Sorted Source Nodes: [linear_5, chunk, getitem_4, getitem_5, out, pairwise_molecule_embed, getitem_6, getitem_7, pairwise_molecule_embed_1, pairwise_init], Original ATen: [aten._unsafe_view, aten.split, aten.unsqueeze, aten.add, aten.embedding]
# Source node to ATen node mapping:
#   chunk => split
#   getitem_4 => unsqueeze_3
#   getitem_5 => unsqueeze_4
#   getitem_6 => unsqueeze_5
#   getitem_7 => unsqueeze_6
#   linear_5 => view_11
#   out => add_1
#   pairwise_init => add_4
#   pairwise_molecule_embed => embedding_1
#   pairwise_molecule_embed_1 => add_2
# Graph fragment:
#   %mm_5 : Tensor "bf16[384, 256][256, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %where_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=where_1]
#   %primals_13 : Tensor "f32[33, 128][128, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %view_11 : Tensor "bf16[1, 384, 256][98304, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [1, 384, 256]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_11, 128, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "bf16[1, 384, 1, 128][98304, 256, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 2), kwargs = {})
#   %unsqueeze_4 : Tensor "bf16[1, 1, 384, 128][98304, 98304, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 1), kwargs = {})
#   %add_1 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   %embedding_1 : Tensor "f32[1, 384, 128][49152, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_13, %where_1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 384, 1, 128][49152, 128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%embedding_1, 2), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[1, 1, 384, 128][49152, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%embedding_1, 1), kwargs = {})
#   %add_2 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_5, %unsqueeze_6), kwargs = {})
#   %add_4 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1, %add_2), kwargs = {})
#   return %add_4
triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_14 = async_compile.triton('triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_14', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_14(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18874368
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x2 = xindex // 49152
    x1 = ((xindex // 128) % 384)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 256*x2), None, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tl.load(in_ptr0 + (128 + x0 + 256*x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr1 + (x2), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp5 = tl.full([XBLOCK], 33, tl.int32)
    tmp6 = tmp4 + tmp5
    tmp7 = tmp4 < 0
    tmp8 = tl.where(tmp7, tmp6, tmp4)
    tl.device_assert((0 <= tmp8) & (tmp8 < 33), "index out of bounds: 0 <= tmp8 < 33")
    tmp10 = tl.load(in_ptr2 + (x0 + 128*tmp8), None)
    tmp12 = tmp11 + tmp5
    tmp13 = tmp11 < 0
    tmp14 = tl.where(tmp13, tmp12, tmp11)
    tl.device_assert((0 <= tmp14) & (tmp14 < 33), "index out of bounds: 0 <= tmp14 < 33")
    tmp16 = tl.load(in_ptr2 + (x0 + 128*tmp14), None)
    tmp17 = tmp10 + tmp16
    tmp18 = tmp3 + tmp17
    tl.store(out_ptr0 + (x4), tmp18, None)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13 = args
        args.clear()
        assert_size_stride(primals_1, (16, 16), (16, 1))
        assert_size_stride(primals_2, (1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1))
        assert_size_stride(primals_3, (16, 16), (16, 1))
        assert_size_stride(primals_4, (16, 16), (16, 1))
        assert_size_stride(primals_5, (384, 128), (128, 1))
        assert_size_stride(primals_6, (1, 3136, 128), (401408, 128, 1))
        assert_size_stride(primals_7, (1, 384), (384, 1))
        assert_size_stride(primals_8, (1, 384, 33), (12672, 33, 1))
        assert_size_stride(primals_9, (384, 417), (417, 1))
        assert_size_stride(primals_10, (256, 417), (417, 1))
        assert_size_stride(primals_11, (1, 384), (384, 1))
        assert_size_stride(primals_12, (33, 384), (384, 1))
        assert_size_stride(primals_13, (33, 128), (128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((16, 16), (1, 16), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_0.run(primals_1, buf0, 256, stream=stream0)
            del primals_1
            buf1 = empty_strided_cuda((170586, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:2
            extern_kernels.mm(reinterpret_tensor(primals_2, (170586, 16), (16, 1), 0), buf0, out=buf1)
            buf2 = empty_strided_cuda((16, 16), (1, 16), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_3], Original ATen: [aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_0:3
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_0.run(primals_3, buf2, 256, stream=stream0)
            del primals_3
            buf3 = empty_strided_cuda((1, 117, 27, 54, 16), (2733120, 23360, 864, 16, 1), torch.bfloat16)
            buf33 = empty_strided_cuda((1, 117, 27, 54, 16), (2740608, 23424, 864, 16, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_1, input_2, le_3], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_threshold_backward_1:4
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_threshold_backward_1.run(buf1, buf3, buf33, 2729376, stream=stream0)
            buf4 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [input_1, input_2, input_3], Original ATen: [aten._unsafe_view, aten.relu, aten.view]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_view_2:5
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_view_2.run(buf3, buf4, 2729376, stream=stream0)
            del buf3
            buf5 = empty_strided_cuda((170592, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_3:6
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_3.run(buf4, buf5, 2729472, stream=stream0)
            buf6 = empty_strided_cuda((170592, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:7
            extern_kernels.mm(buf5, buf2, out=buf6)
            del buf5
            buf7 = empty_strided_cuda((16, 16), (1, 16), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_0:8
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_0.run(primals_4, buf7, 256, stream=stream0)
            del primals_4
            buf8 = empty_strided_cuda((1, 117, 27, 54, 16), (2733120, 23360, 864, 16, 1), torch.bfloat16)
            buf32 = empty_strided_cuda((1, 117, 27, 54, 16), (2740608, 23424, 864, 16, 1), torch.bool)
            # Topologically Sorted Source Nodes: [, input_3, input_4, le_2], Original ATen: [aten.mm, aten._unsafe_view, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_threshold_backward_1:9
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_threshold_backward_1.run(buf6, buf8, buf32, 2729376, stream=stream0)
            del buf6
            buf9 = empty_strided_cuda((170586, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [, input_3, input_4, input_5], Original ATen: [aten.mm, aten._unsafe_view, aten.relu, aten.view]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_view_2:10
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_view_2.run(buf8, buf9, 2729376, stream=stream0)
            del buf8
            buf10 = empty_strided_cuda((170592, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_3:11
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_3.run(buf9, buf10, 2729472, stream=stream0)
            buf11 = empty_strided_cuda((170592, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:12
            extern_kernels.mm(buf10, buf7, out=buf11)
            del buf10
            buf12 = reinterpret_tensor(buf11, (1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [, input_5, atompair_feats], Original ATen: [aten.mm, aten._unsafe_view, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_mm_4:13
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_4.run(buf12, primals_2, 2729376, stream=stream0)
            buf13 = empty_strided_cuda((128, 384), (1, 128), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_6], Original ATen: [aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_5:14
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_5.run(primals_5, buf13, 49152, stream=stream0)
            del primals_5
            buf14 = empty_strided_cuda((3136, 384), (384, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_6], Original ATen: [aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:15
            extern_kernels.mm(reinterpret_tensor(primals_6, (3136, 128), (128, 1), 0), buf13, out=buf14)
            buf19 = empty_strided_cuda((1, 384), (384, 1), torch.int64)
            buf21 = empty_strided_cuda((1, 384, 1), (384, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [mask, sum_1, le, all_1, _assert_async, cumsum_indices, unsqueeze_1, invert], Original ATen: [aten.gt, aten.sum, aten.le, aten.all, aten._assert_async, aten.cumsum, aten.unsqueeze, aten.bitwise_not]
            # [Provenance debug handles] triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_6:16
            stream0 = get_raw_stream(0)
            triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_6.run(primals_7, buf19, buf21, 1, 384, stream=stream0)
            buf18 = empty_strided_cuda((1, 3136, 384), (1204224, 384, 1), torch.float32)
            buf31 = empty_strided_cuda((1, 3136, 384), (1204224, 384, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_6, input_7, cumsum_feats, le_1], Original ATen: [aten._unsafe_view, aten.relu, aten.cumsum, aten.threshold_backward]
            # [Provenance debug handles] triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_7:17
            workspace_0 = empty_strided_cuda((39936, ), (1, ), torch.uint8)
            workspace_0.zero_()
            stream0 = get_raw_stream(0)
            triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_7.run(buf14, buf18, buf31, workspace_0, 384, 3136, stream=stream0)
            del workspace_0
            del buf14
            buf20 = empty_strided_cuda((1, 385), (385, 1), torch.int64)
            # Topologically Sorted Source Nodes: [cumsum_indices_1], Original ATen: [aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_constant_pad_nd_8:18
            stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_8.run(buf19, buf20, 385, stream=stream0)
            buf22 = empty_strided_cuda((1, 384, 417), (160128, 417, 1), torch.float32)
            buf24 = empty_strided_cuda((1, 384, 417), (160128, 417, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [cumsum_feats_1, cumsum_indices_2, sel_cumsum, getitem, getitem_1, summed, clamp, unsqueeze, avg, avg_1, single_inputs, single_init], Original ATen: [aten.constant_pad_nd, aten.unsqueeze, aten.expand, aten.gather, aten.slice, aten.sub, aten.clamp, aten.div, aten.masked_fill, aten.cat, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_cat_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_9:19
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_cat_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_9.run(buf21, buf20, buf18, primals_7, primals_8, buf22, buf24, 160128, stream=stream0)
            del buf18
            del primals_8
            buf23 = empty_strided_cuda((417, 384), (1, 417), torch.bfloat16)
            # Topologically Sorted Source Nodes: [single_init], Original ATen: [aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_10:20
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_10.run(primals_9, buf23, 160128, stream=stream0)
            del primals_9
            buf25 = empty_strided_cuda((384, 384), (384, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [single_init], Original ATen: [aten._to_copy, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:21
            extern_kernels.mm(reinterpret_tensor(buf24, (384, 417), (417, 1), 0), buf23, out=buf25)
            buf26 = empty_strided_cuda((417, 256), (1, 417), torch.bfloat16)
            # Topologically Sorted Source Nodes: [linear_5], Original ATen: [aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_11:22
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_11.run(primals_10, buf26, 106752, stream=stream0)
            del primals_10
            buf27 = empty_strided_cuda((384, 256), (256, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [single_init, linear_5], Original ATen: [aten._to_copy, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:23
            extern_kernels.mm(reinterpret_tensor(buf24, (384, 417), (417, 1), 0), buf26, out=buf27)
            buf28 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [ge, molecule_ids], Original ATen: [aten.ge, aten.scalar_tensor, aten.where]
            # [Provenance debug handles] triton_poi_fused_ge_scalar_tensor_where_12:24
            stream0 = get_raw_stream(0)
            triton_poi_fused_ge_scalar_tensor_where_12.run(primals_11, buf28, 384, stream=stream0)
            del primals_11
            buf29 = empty_strided_cuda((1, 384, 384), (147456, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [single_init, single_molecule_embed, single_init_1], Original ATen: [aten._unsafe_view, aten.embedding, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_embedding_13:25
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_embedding_13.run(buf25, buf28, primals_12, buf29, 147456, stream=stream0)
            del buf25
            del primals_12
            buf30 = empty_strided_cuda((1, 384, 384, 128), (18874368, 49152, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_5, chunk, getitem_4, getitem_5, out, pairwise_molecule_embed, getitem_6, getitem_7, pairwise_molecule_embed_1, pairwise_init], Original ATen: [aten._unsafe_view, aten.split, aten.unsqueeze, aten.add, aten.embedding]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_14:26
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_embedding_split_unsqueeze_14.run(buf27, buf28, primals_13, buf30, 18874368, stream=stream0)
            del buf27
            del primals_13
        return (buf22, buf29, buf30, buf12, primals_7, reinterpret_tensor(primals_2, (170586, 16), (16, 1), 0), buf4, buf9, reinterpret_tensor(primals_6, (3136, 128), (128, 1), 0), buf20, buf21, reinterpret_tensor(buf24, (384, 417), (417, 1), 0), buf28, reinterpret_tensor(buf26, (256, 417), (417, 1), 0), reinterpret_tensor(buf23, (384, 417), (417, 1), 0), buf31, reinterpret_tensor(buf13, (384, 128), (128, 1), 0), reinterpret_tensor(buf7, (16, 16), (16, 1), 0), buf32, reinterpret_tensor(buf2, (16, 16), (16, 1), 0), buf33, reinterpret_tensor(buf0, (16, 16), (16, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_3 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((16, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((1, 3136, 128), (401408, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_7 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    primals_8 = rand_strided((1, 384, 33), (12672, 33, 1), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((384, 417), (417, 1), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((256, 417), (417, 1), device='cuda:0', dtype=torch.float32)
    primals_11 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    primals_12 = rand_strided((33, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    primals_13 = rand_strided((33, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
