# AOT ID: ['1_forward']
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


# kernel path: /tmp/mf_real_inductor_3855572/6i/c6iyqs6qg5jqd4un2jrson3zjl4jmm4l2asj7bmxvlhi2rzppp6k.py
# Topologically Sorted Source Nodes: [atom_feats], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   atom_feats => convert_element_type
# Graph fragment:
#   %primals_2 : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %convert_element_type : Tensor "bf16[1, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_2, torch.bfloat16), kwargs = {})
#   return %convert_element_type
triton_poi_fused__to_copy_0 = async_compile.triton('triton_poi_fused__to_copy_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 75264}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/s5/cs5bcilgd7m4y6htxerljtep4kmpozpt35eh43n3mtq4a7ojxhxj.py
# Topologically Sorted Source Nodes: [atom_feats], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   atom_feats => convert_element_type_1
# Graph fragment:
#   %primals_1 : Tensor "f32[128, 3][3, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %convert_element_type_1 : Tensor "bf16[128, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_1, torch.bfloat16), kwargs = {})
#   return %convert_element_type_1
triton_poi_fused__to_copy_1 = async_compile.triton('triton_poi_fused__to_copy_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3072}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/vw/cvw372ls7ya7uqwpc5kgtwmbcsojphrajatuytzegtf2d4culfj6.py
# Topologically Sorted Source Nodes: [atompair_feats], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   atompair_feats => convert_element_type_4
# Graph fragment:
#   %primals_4 : Tensor "f32[1, 117, 27, 54, 5][852930, 7290, 270, 5, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %convert_element_type_4 : Tensor "bf16[1, 117, 27, 54, 5][852930, 7290, 270, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_4, torch.bfloat16), kwargs = {})
#   return %convert_element_type_4
triton_poi_fused__to_copy_2 = async_compile.triton('triton_poi_fused__to_copy_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6823440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 852930
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 7290)
    x1 = xindex // 7290
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0 + 7296*x1), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/jz/cjzs5whjmyqofnivs3eq2ycw2oobgwl3uuj4whcedajlttjecvs4.py
# Topologically Sorted Source Nodes: [atompair_feats], Original ATen: [aten._to_copy, aten.view]
# Source node to ATen node mapping:
#   atompair_feats => convert_element_type_4, view_2
# Graph fragment:
#   %convert_element_type_4 : Tensor "bf16[1, 117, 27, 54, 5][853632, 7296, 270, 5, 1]cuda:0" = PlaceHolder[target=convert_element_type_4]
#   %convert_element_type_4 : Tensor "bf16[1, 117, 27, 54, 5][852930, 7290, 270, 5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_4, torch.bfloat16), kwargs = {})
#   %view_2 : Tensor "bf16[170586, 5][5, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_4, [170586, 5]), kwargs = {})
#   return %view_2
triton_poi_fused__to_copy_view_3 = async_compile.triton('triton_poi_fused__to_copy_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_view_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5117580}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_view_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 852930
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 5)
    x1 = xindex // 5
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 5*((x1 % 1458)) + 7296*(x1 // 1458)), xmask).to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/rp/crpxilmohcdw65yytxkuoo6gphfx44jroo5z6pjykji24d57bkbz.py
# Topologically Sorted Source Nodes: [atompair_feats], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   atompair_feats => convert_element_type_5
# Graph fragment:
#   %primals_3 : Tensor "f32[16, 5][5, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %convert_element_type_5 : Tensor "bf16[16, 5][5, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_3, torch.bfloat16), kwargs = {})
#   return %convert_element_type_5
triton_poi_fused__to_copy_4 = async_compile.triton('triton_poi_fused__to_copy_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 640}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 80
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/dw/cdwttw6wq6lc5ythjcgkdk2nbknco57g2qj3a7b35jjqw7yrmcml.py
# Topologically Sorted Source Nodes: [atom_feats, layer_norm, input_1], Original ATen: [aten._unsafe_view, aten._to_copy, aten.native_layer_norm]
# Source node to ATen node mapping:
#   atom_feats => view_1
#   input_1 => convert_element_type_9
#   layer_norm => add, add_1, convert_element_type_8, mul, mul_1, rsqrt, sub, var_mean
# Graph fragment:
#   %mm : Tensor "bf16[3136, 128][128, 1]cuda:0" = PlaceHolder[target=mm]
#   %buf8 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=buf8]
#   %getitem_1 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_5 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_5]
#   %primals_6 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_6]
#   %view_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 3136, 128]), kwargs = {})
#   %convert_element_type_8 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_1, torch.float32), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convert_element_type_8, [2]), kwargs = {correction: 0, keepdim: True})
#   %add : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %sub : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_8, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_5), kwargs = {})
#   %add_1 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_6), kwargs = {})
#   %convert_element_type_9 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1, torch.bfloat16), kwargs = {})
#   return %getitem_1,%buf8,%rsqrt,%convert_element_type_9
triton_per_fused__to_copy__unsafe_view_native_layer_norm_5 = async_compile.triton('triton_per_fused__to_copy__unsafe_view_native_layer_norm_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy__unsafe_view_native_layer_norm_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 50176, 'r0_': 2409472}}
)
@triton.jit
def triton_per_fused__to_copy__unsafe_view_native_layer_norm_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp25 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(xmask, tmp2, 0)
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tmp9 = tl.full([1, 1], 128, tl.int32)
    tmp10 = tmp9.to(tl.float32)
    tmp11 = (tmp8 / tmp10)
    tmp12 = tmp2 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = 128.0
    tmp19 = (tmp17 / tmp18)
    tmp20 = 1e-05
    tmp21 = tmp19 + tmp20
    tmp22 = libdevice.rsqrt(tmp21)
    tmp23 = tmp1 - tmp11
    tmp24 = tmp23 * tmp22
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tmp29 = tmp28.to(tl.float32)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp22, xmask)
    tl.store(out_ptr1 + (r0_1 + 128*x0), tmp29, xmask)
    tl.store(out_ptr0 + (x0), tmp11, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/q4/cq4xwn4vipre5ccwi6jmvouhnia2gkghds6znvvo22g4khjuokuc.py
# Topologically Sorted Source Nodes: [getattr_1, input_1], Original ATen: [aten.permute, aten._to_copy, aten.t]
# Source node to ATen node mapping:
#   getattr_1 => permute_2
#   input_1 => convert_element_type_10, permute_3
# Graph fragment:
#   %primals_7 : Tensor "f32[128, 32][32, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %permute_2 : Tensor "f32[32, 128][1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%primals_7, [1, 0]), kwargs = {})
#   %convert_element_type_10 : Tensor "bf16[32, 128][1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%permute_2, torch.bfloat16), kwargs = {})
#   %permute_3 : Tensor "bf16[128, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convert_element_type_10, [1, 0]), kwargs = {})
#   return %permute_3
triton_poi_fused__to_copy_permute_t_6 = async_compile.triton('triton_poi_fused__to_copy_permute_t_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_permute_t_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 32768}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_permute_t_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/3p/c3p4lbntt3hqryazzncgro5pafivqykxxuskq2bbgav62ki3iua2.py
# Topologically Sorted Source Nodes: [atompair_feats, input_1, input_2, t, t_1, chunk, t_2, getitem_2, getitem_3, t_3, getitem_4, atompair_feats_1, getitem_5, atompair_feats_2], Original ATen: [aten._unsafe_view, aten.relu, aten.constant_pad_nd, aten.view, aten.split, aten.slice, aten.cat, aten.unsqueeze, aten.add]
# Source node to ATen node mapping:
#   atompair_feats => view_3
#   atompair_feats_1 => add_2
#   atompair_feats_2 => add_3
#   chunk => split
#   getitem_2 => slice_1
#   getitem_3 => slice_2
#   getitem_4 => unsqueeze
#   getitem_5 => unsqueeze_1
#   input_1 => view_5
#   input_2 => relu
#   t => constant_pad_nd
#   t_1 => view_6
#   t_2 => constant_pad_nd_1
#   t_3 => cat
# Graph fragment:
#   %mm_1 : Tensor "bf16[170586, 16][16, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %mm_2 : Tensor "bf16[3136, 32][32, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %view_3 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1, 117, 27, 54, 16]), kwargs = {})
#   %view_5 : Tensor "bf16[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3136, 32]), kwargs = {})
#   %relu : Tensor "bf16[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_5,), kwargs = {})
#   %constant_pad_nd : Tensor "bf16[1, 3159, 32][101088, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%relu, [0, 0, 0, 23], 0.0), kwargs = {})
#   %view_6 : Tensor "bf16[1, 117, 27, 32][101088, 864, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd, [1, 117, 27, 32]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_6, 16, -1), kwargs = {})
#   %constant_pad_nd_1 : Tensor "bf16[1, 118, 27, 16][50976, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%getitem_3, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "bf16[1, 117, 27, 16][50976, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "bf16[1, 117, 27, 16][50976, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "bf16[1, 117, 54, 16][101088, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], -2), kwargs = {})
#   %unsqueeze : Tensor "bf16[1, 117, 27, 1, 16][101088, 864, 32, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 3), kwargs = {})
#   %add_2 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_3, %unsqueeze), kwargs = {})
#   %unsqueeze_1 : Tensor "bf16[1, 117, 1, 54, 16][101088, 864, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat, 2), kwargs = {})
#   %add_3 : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_2, %unsqueeze_1), kwargs = {})
#   return %add_3
triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_relu_slice_split_unsqueeze_view_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_relu_slice_split_unsqueeze_view_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_relu_slice_split_unsqueeze_view_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 16678048}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_relu_slice_split_unsqueeze_view_7(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2729376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x4 = xindex
    x6 = xindex // 864
    x0 = (xindex % 16)
    x1 = ((xindex // 16) % 54)
    x3 = xindex // 23328
    tmp0 = tl.load(in_out_ptr0 + (x4), xmask).to(tl.float32)
    tmp1 = x6
    tmp2 = tl.full([1], 3136, tl.int64)
    tmp3 = tmp1 < tmp2
    tmp4 = tl.load(in_ptr0 + (x0 + 32*x6), tmp3 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp5 = tl.full([1], 0, tl.int32)
    tmp6 = triton_helpers.maximum(tmp5, tmp4)
    tmp7 = tl.full(tmp6.shape, 0.0, tmp6.dtype)
    tmp8 = tl.where(tmp3, tmp6, tmp7)
    tmp9 = tmp0 + tmp8
    tmp10 = x1
    tmp11 = tl.full([1], 0, tl.int64)
    tmp12 = tmp10 >= tmp11
    tmp13 = tl.full([1], 27, tl.int64)
    tmp14 = tmp10 < tmp13
    tmp15 = (-1) + x3
    tmp16 = tl.full([1], 0, tl.int64)
    tmp17 = tmp15 >= tmp16
    tmp18 = tmp17 & tmp14
    tmp19 = (-27) + 27*x3 + (x1)
    tmp20 = tl.full([1], 3136, tl.int64)
    tmp21 = tmp19 < tmp20
    tmp22 = tmp21 & tmp18
    tmp23 = tl.load(in_ptr0 + ((-848) + x0 + 32*(x1) + 864*x3), tmp22 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp24 = tl.full([1], 0, tl.int32)
    tmp25 = triton_helpers.maximum(tmp24, tmp23)
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp22, tmp25, tmp26)
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp18, tmp27, tmp28)
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp14, tmp29, tmp30)
    tmp32 = tmp10 >= tmp13
    tmp33 = tl.full([1], 54, tl.int64)
    tmp34 = tmp10 < tmp33
    tmp35 = x3
    tmp36 = tl.full([1], 0, tl.int64)
    tmp37 = tmp35 >= tmp36
    tmp38 = tmp37 & tmp32
    tmp39 = 27*x3 + ((-27) + x1)
    tmp40 = tl.full([1], 3136, tl.int64)
    tmp41 = tmp39 < tmp40
    tmp42 = tmp41 & tmp38
    tmp43 = tl.load(in_ptr0 + (16 + x0 + 32*((-27) + x1) + 864*x3), tmp42 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp44 = tl.full([1], 0, tl.int32)
    tmp45 = triton_helpers.maximum(tmp44, tmp43)
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp42, tmp45, tmp46)
    tmp48 = tl.full(tmp47.shape, 0.0, tmp47.dtype)
    tmp49 = tl.where(tmp38, tmp47, tmp48)
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp32, tmp49, tmp50)
    tmp52 = tl.where(tmp14, tmp31, tmp51)
    tmp53 = tmp9 + tmp52
    tl.store(in_out_ptr0 + (x4), tmp53, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/jc/cjcx4frpthso3ja6t7cabl7s4ferttarnpu76bxnuqbhjej7dapp.py
# Topologically Sorted Source Nodes: [input_1, input_2, le], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
# Source node to ATen node mapping:
#   input_1 => view_5
#   input_2 => relu
#   le => le
# Graph fragment:
#   %mm_2 : Tensor "bf16[3136, 32][32, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %view_5 : Tensor "bf16[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3136, 32]), kwargs = {})
#   %relu : Tensor "bf16[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_5,), kwargs = {})
#   %le : Tensor "b8[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
#   return %le
triton_poi_fused__unsafe_view_relu_threshold_backward_8 = async_compile.triton('triton_poi_fused__unsafe_view_relu_threshold_backward_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_relu_threshold_backward_8', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 401408}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_threshold_backward_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = triton_helpers.maximum(tmp1, tmp0)
    tmp3 = 0.0
    tmp4 = tmp2 <= tmp3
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7 = args
        args.clear()
        assert_size_stride(primals_1, (128, 3), (3, 1))
        assert_size_stride(primals_2, (1, 3136, 3), (9408, 3, 1))
        assert_size_stride(primals_3, (16, 5), (5, 1))
        assert_size_stride(primals_4, (1, 117, 27, 54, 5), (852930, 7290, 270, 5, 1))
        assert_size_stride(primals_5, (128, ), (1, ))
        assert_size_stride(primals_6, (128, ), (1, ))
        assert_size_stride(primals_7, (128, 32), (32, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 3136, 3), (9408, 3, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [atom_feats], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_0.run(primals_2, buf0, 9408, stream=stream0)
            del primals_2
            buf1 = empty_strided_cuda((128, 3), (3, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [atom_feats], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_1.run(primals_1, buf1, 384, stream=stream0)
            del primals_1
            buf2 = empty_strided_cuda((3136, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [atom_feats], Original ATen: [aten._to_copy, aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:3
            extern_kernels.mm(reinterpret_tensor(buf0, (3136, 3), (3, 1), 0), reinterpret_tensor(buf1, (3, 128), (1, 3), 0), out=buf2)
            del buf1
            buf3 = empty_strided_cuda((1, 117, 27, 54, 5), (853632, 7296, 270, 5, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [atompair_feats], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_2:4
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_2.run(primals_4, buf3, 852930, stream=stream0)
            del primals_4
            buf4 = empty_strided_cuda((170586, 5), (5, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [atompair_feats], Original ATen: [aten._to_copy, aten.view]
            # [Provenance debug handles] triton_poi_fused__to_copy_view_3:5
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_view_3.run(buf3, buf4, 852930, stream=stream0)
            del buf3
            buf5 = empty_strided_cuda((16, 5), (5, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [atompair_feats], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_4:6
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_4.run(primals_3, buf5, 80, stream=stream0)
            del primals_3
            buf6 = empty_strided_cuda((170586, 16), (16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [atompair_feats], Original ATen: [aten._to_copy, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:7
            extern_kernels.mm(buf4, reinterpret_tensor(buf5, (5, 16), (1, 5), 0), out=buf6)
            del buf5
            buf7 = empty_strided_cuda((1, 3136, 1), (3136, 1, 1), torch.float32)
            buf8 = empty_strided_cuda((1, 3136, 1), (3136, 1, 3136), torch.float32)
            buf10 = reinterpret_tensor(buf8, (1, 3136, 1), (3136, 1, 1), 0); del buf8  # reuse
            buf12 = empty_strided_cuda((1, 3136, 128), (401408, 128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [atom_feats, layer_norm, input_1], Original ATen: [aten._unsafe_view, aten._to_copy, aten.native_layer_norm]
            # [Provenance debug handles] triton_per_fused__to_copy__unsafe_view_native_layer_norm_5:8
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy__unsafe_view_native_layer_norm_5.run(buf10, buf2, primals_5, primals_6, buf7, buf12, 3136, 128, stream=stream0)
            del primals_6
            buf11 = empty_strided_cuda((128, 32), (32, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [getattr_1, input_1], Original ATen: [aten.permute, aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_permute_t_6:9
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_permute_t_6.run(primals_7, buf11, 4096, stream=stream0)
            del primals_7
            buf13 = empty_strided_cuda((3136, 32), (32, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [atom_feats, layer_norm, input_1], Original ATen: [aten._unsafe_view, aten._to_copy, aten.native_layer_norm, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:10
            extern_kernels.mm(reinterpret_tensor(buf12, (3136, 128), (128, 1), 0), buf11, out=buf13)
            buf14 = reinterpret_tensor(buf6, (1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1), 0); del buf6  # reuse
            # Topologically Sorted Source Nodes: [atompair_feats, input_1, input_2, t, t_1, chunk, t_2, getitem_2, getitem_3, t_3, getitem_4, atompair_feats_1, getitem_5, atompair_feats_2], Original ATen: [aten._unsafe_view, aten.relu, aten.constant_pad_nd, aten.view, aten.split, aten.slice, aten.cat, aten.unsqueeze, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_relu_slice_split_unsqueeze_view_7:11
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_constant_pad_nd_relu_slice_split_unsqueeze_view_7.run(buf14, buf13, 2729376, stream=stream0)
            buf15 = empty_strided_cuda((1, 3136, 32), (100352, 32, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_1, input_2, le], Original ATen: [aten._unsafe_view, aten.relu, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_relu_threshold_backward_8:12
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_threshold_backward_8.run(buf13, buf15, 100352, stream=stream0)
            del buf13
        return (reinterpret_tensor(buf2, (1, 3136, 128), (401408, 128, 1), 0), buf14, primals_5, reinterpret_tensor(buf0, (3136, 3), (3, 1), 0), reinterpret_tensor(buf2, (1, 3136, 128), (401408, 128, 1), 0), buf4, buf7, buf10, buf15, reinterpret_tensor(buf12, (128, 3136), (1, 128), 0), reinterpret_tensor(buf11, (32, 128), (1, 32), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((128, 3), (3, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((1, 3136, 3), (9408, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((16, 5), (5, 1), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((1, 117, 27, 54, 5), (852930, 7290, 270, 5, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((128, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
