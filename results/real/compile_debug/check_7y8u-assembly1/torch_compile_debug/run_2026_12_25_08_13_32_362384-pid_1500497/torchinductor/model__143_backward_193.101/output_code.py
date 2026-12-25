# AOT ID: ['143_backward']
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


# kernel path: /tmp/mf_real_inductor_3855572/xd/cxdap4v4wykhtmkoym4go6ev5oshri5z3liuwwdg53vucmxiiauf.py
# Topologically Sorted Source Nodes: [mul_8, div_2, div_3, mul_11, full_1, _generalized_scatter], Original ATen: [aten.mul, aten.div, aten.select_backward]
# Source node to ATen node mapping:
#   _generalized_scatter => select_scatter_default
#   div_2 => div_2
#   div_3 => div_3
#   full_1 => full_default
#   mul_11 => mul_11
#   mul_8 => mul_8
# Graph fragment:
#   %tangents_1 : Tensor "f32[][]cuda:0" = PlaceHolder[target=tangents_1]
#   %mul_8 : Tensor "f32[][]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, 0.0001), kwargs = {})
#   %div_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_8, 1), kwargs = {})
#   %div_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_2, 1), kwargs = {})
#   %mul_11 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_3, 0.0), kwargs = {})
#   %full_default : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_scatter_default : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default, %mul_11, 0, 0), kwargs = {})
#   return %select_scatter_default
triton_poi_fused_div_mul_select_backward_0 = async_compile.triton('triton_poi_fused_div_mul_select_backward_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_mul_select_backward_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_mul_select_backward_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp2 = tl.load(in_ptr0 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp0 = tl.full([1], 0, tl.int32)
    tmp1 = tmp0 == tmp0
    tmp4 = 0.0001
    tmp5 = tmp3 * tmp4
    tmp6 = 1.0
    tmp7 = tmp5 * tmp6
    tmp8 = tmp7 * tmp6
    tmp9 = 0.0
    tmp10 = tmp8 * tmp9
    tmp11 = tl.where(tmp1, tmp10, tmp9)
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp11, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/jx/cjx77hko33ebtooyweh3tpqw4dvivf5bebv6tl26owehszb77ozf.py
# Topologically Sorted Source Nodes: [mul_8, expand, div_4, mul_12], Original ATen: [aten.mul, aten.expand, aten.div]
# Source node to ATen node mapping:
#   div_4 => div_4
#   expand => expand
#   mul_12 => mul_12
#   mul_8 => mul_8
# Graph fragment:
#   %tangents_1 : Tensor "f32[][]cuda:0" = PlaceHolder[target=tangents_1]
#   %mul_8 : Tensor "f32[][]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, 0.0001), kwargs = {})
#   %expand : Tensor "f32[1, 2, 3136][1, 0, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%mul_8, [1, 2, 3136]), kwargs = {})
#   %div_4 : Tensor "f32[1, 2, 3136][6272, 3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Scalar](args = (%expand, 6272), kwargs = {})
#   %mul_12 : Tensor "f32[1, 2, 3136][6272, 3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_4, 0.0), kwargs = {})
#   return %mul_12
triton_poi_fused_div_expand_mul_1 = async_compile.triton('triton_poi_fused_div_expand_mul_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_expand_mul_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 50176}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_expand_mul_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6272
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = 0.0001
    tmp3 = tmp1 * tmp2
    tmp4 = 0.00015943877551020407
    tmp5 = tmp3 * tmp4
    tmp6 = 0.0
    tmp7 = tmp5 * tmp6
    tl.store(out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/a4/ca4wojwxpyxbootbtwcolckezpcbticbeqxb2ory3mduy5modgyr.py
# Topologically Sorted Source Nodes: [mul_8, expand_1, div_5, mul_13], Original ATen: [aten.mul, aten.expand, aten.div]
# Source node to ATen node mapping:
#   div_5 => div_5
#   expand_1 => expand_1
#   mul_13 => mul_13
#   mul_8 => mul_8
# Graph fragment:
#   %tangents_1 : Tensor "f32[][]cuda:0" = PlaceHolder[target=tangents_1]
#   %mul_8 : Tensor "f32[][]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, 0.0001), kwargs = {})
#   %expand_1 : Tensor "f32[1, 50, 3136][1, 0, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%mul_8, [1, 50, 3136]), kwargs = {})
#   %div_5 : Tensor "f32[1, 50, 3136][156800, 3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Scalar](args = (%expand_1, 156800), kwargs = {})
#   %mul_13 : Tensor "f32[1, 50, 3136][156800, 3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_5, 0.0), kwargs = {})
#   return %mul_13
triton_poi_fused_div_expand_mul_2 = async_compile.triton('triton_poi_fused_div_expand_mul_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_expand_mul_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1254400}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_expand_mul_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 156800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = 0.0001
    tmp3 = tmp1 * tmp2
    tmp4 = 6.3775510204081635e-06
    tmp5 = tmp3 * tmp4
    tmp6 = 0.0
    tmp7 = tmp5 * tmp6
    tl.store(out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/jf/cjfe7bu5zp3kvgtbapjhzsgwy6ngyg5ejvzibjnf25p4fkwatu3z.py
# Topologically Sorted Source Nodes: [mul_8, expand_2, div_6, mul_14], Original ATen: [aten.mul, aten.expand, aten.div]
# Source node to ATen node mapping:
#   div_6 => div_6
#   expand_2 => expand_2
#   mul_14 => mul_14
#   mul_8 => mul_8
# Graph fragment:
#   %tangents_1 : Tensor "f32[][]cuda:0" = PlaceHolder[target=tangents_1]
#   %mul_8 : Tensor "f32[][]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, 0.0001), kwargs = {})
#   %expand_2 : Tensor "f32[1, 64, 384, 384][1, 0, 0, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%mul_8, [1, 64, 384, 384]), kwargs = {})
#   %div_6 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Scalar](args = (%expand_2, 9437184), kwargs = {})
#   %mul_14 : Tensor "f32[1, 64, 384, 384][9437184, 147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_6, 0.0), kwargs = {})
#   return %mul_14
triton_poi_fused_div_expand_mul_3 = async_compile.triton('triton_poi_fused_div_expand_mul_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_expand_mul_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 75497472}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_expand_mul_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9437184
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = 0.0001
    tmp3 = tmp1 * tmp2
    tmp4 = 1.0596381293402777e-07
    tmp5 = tmp3 * tmp4
    tmp6 = 0.0
    tmp7 = tmp5 * tmp6
    tl.store(out_ptr0 + (x0), tmp7, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/xm/cxm2v3x4c6nccm7aylub3sfdv42oblx2j4zdawqgkrtitbtztlxg.py
# Topologically Sorted Source Nodes: [mul_10], Original ATen: [aten.mul]
# Source node to ATen node mapping:
#   mul_10 => mul_10
# Graph fragment:
#   %tangents_1 : Tensor "f32[][]cuda:0" = PlaceHolder[target=tangents_1]
#   %mul_10 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, 0.03), kwargs = {})
#   return %mul_10
triton_poi_fused_mul_4 = async_compile.triton('triton_poi_fused_mul_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = 0.03
    tmp3 = tmp1 * tmp2
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp3, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/tk/ctkf5lnwxyqq7qmdli4zhjfjh6lukfhhy7gq64dimhoovm64rve5.py
# Topologically Sorted Source Nodes: [mul_9], Original ATen: [aten.mul]
# Source node to ATen node mapping:
#   mul_9 => mul_9
# Graph fragment:
#   %tangents_1 : Tensor "f32[][]cuda:0" = PlaceHolder[target=tangents_1]
#   %mul_9 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, 4.0), kwargs = {})
#   return %mul_9
triton_poi_fused_mul_5 = async_compile.triton('triton_poi_fused_mul_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = 4.0
    tmp3 = tmp1 * tmp2
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp3, None)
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
        tangents_1, = args
        args.clear()
        assert_size_stride(tangents_1, (), ())
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [mul_8, div_2, div_3, mul_11, full_1, _generalized_scatter], Original ATen: [aten.mul, aten.div, aten.select_backward]
            # [Provenance debug handles] triton_poi_fused_div_mul_select_backward_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_select_backward_0.run(tangents_1, buf0, 1, stream=stream0)
            buf1 = empty_strided_cuda((1, 2, 3136), (6272, 3136, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_8, expand, div_4, mul_12], Original ATen: [aten.mul, aten.expand, aten.div]
            # [Provenance debug handles] triton_poi_fused_div_expand_mul_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_div_expand_mul_1.run(tangents_1, buf1, 6272, stream=stream0)
            buf2 = empty_strided_cuda((1, 50, 3136), (156800, 3136, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_8, expand_1, div_5, mul_13], Original ATen: [aten.mul, aten.expand, aten.div]
            # [Provenance debug handles] triton_poi_fused_div_expand_mul_2:3
            stream0 = get_raw_stream(0)
            triton_poi_fused_div_expand_mul_2.run(tangents_1, buf2, 156800, stream=stream0)
            buf3 = empty_strided_cuda((1, 64, 384, 384), (9437184, 147456, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_8, expand_2, div_6, mul_14], Original ATen: [aten.mul, aten.expand, aten.div]
            # [Provenance debug handles] triton_poi_fused_div_expand_mul_3:4
            stream0 = get_raw_stream(0)
            triton_poi_fused_div_expand_mul_3.run(tangents_1, buf3, 9437184, stream=stream0)
            buf4 = empty_strided_cuda((1, 64, 384, 384), (9437184, 147456, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_8, expand_2, div_6, mul_15], Original ATen: [aten.mul, aten.expand, aten.div]
            # [Provenance debug handles] triton_poi_fused_div_expand_mul_3:5
            stream0 = get_raw_stream(0)
            triton_poi_fused_div_expand_mul_3.run(tangents_1, buf4, 9437184, stream=stream0)
            buf5 = empty_strided_cuda((), (), torch.float32)
            # Topologically Sorted Source Nodes: [mul_10], Original ATen: [aten.mul]
            # [Provenance debug handles] triton_poi_fused_mul_4:6
            stream0 = get_raw_stream(0)
            triton_poi_fused_mul_4.run(tangents_1, buf5, 1, stream=stream0)
            buf6 = empty_strided_cuda((), (), torch.float32)
            # Topologically Sorted Source Nodes: [mul_9], Original ATen: [aten.mul]
            # [Provenance debug handles] triton_poi_fused_mul_5:7
            stream0 = get_raw_stream(0)
            triton_poi_fused_mul_5.run(tangents_1, buf6, 1, stream=stream0)
            del tangents_1
        return (buf3, None, buf4, buf2, buf1, buf0, buf5, buf6, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    tangents_1 = rand_strided((), (), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
