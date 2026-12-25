# AOT ID: ['25_forward']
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


# kernel path: /tmp/mf_real_inductor_3857048/2o/c2olwozz36xmaugy5ra3mlm4jgc5ezm5zn33eaf67ixnmfgaq4d5.py
# Topologically Sorted Source Nodes: [templates, unpack, getitem_1, templates_1, num, type_1, den, getitem_2, clamp, avg_template_repr, input_1, input_2], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.view, aten.unsqueeze, aten.mul, aten.permute, aten.sum, aten.clamp, aten.div, aten.relu]
# Source node to ATen node mapping:
#   avg_template_repr => div
#   clamp => clamp_min
#   den => sum_2
#   getitem_1 => unsqueeze, unsqueeze_1, unsqueeze_2
#   getitem_2 => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   input_1 => relu
#   input_2 => convert_element_type_2
#   num => permute, sum_1
#   templates => add, add_1, convert_element_type, mul, mul_1, rsqrt, sub, var_mean
#   templates_1 => mul_2
#   type_1 => convert_element_type_1
#   unpack => view
# Graph fragment:
#   %primals_3 : Tensor "bf16[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %buf1 : Tensor "f32[1, 384, 384, 1][147456, 384, 1, 147456]cuda:0" = PlaceHolder[target=buf1]
#   %getitem_1 : Tensor "f32[1, 384, 384, 1][147456, 384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 384, 384, 1][147456, 384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_4 : Tensor "b8[1, 1][1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %convert_element_type : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_3, torch.float32), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convert_element_type, [3]), kwargs = {correction: 0, keepdim: True})
#   %add : Tensor "f32[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %sub : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_2), kwargs = {})
#   %view : Tensor "f32[1, 1, 384, 384, 64][9437184, 9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_1, [1, 1, 384, 384, 64]), kwargs = {})
#   %unsqueeze : Tensor "b8[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_4, 2), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 3), kwargs = {})
#   %unsqueeze_2 : Tensor "b8[1, 1, 1, 1, 1][1, 1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 4), kwargs = {})
#   %mul_2 : Tensor "f32[1, 1, 384, 384, 64][9437184, 9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view, %unsqueeze_2), kwargs = {})
#   %permute : Tensor "f32[1, 384, 384, 64, 1][9437184, 24576, 64, 1, 9437184]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_2, [0, 2, 3, 4, 1]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%permute, [4]), kwargs = {dtype: torch.float32})
#   %convert_element_type_1 : Tensor "bf16[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_4, torch.bfloat16), kwargs = {})
#   %sum_2 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type_1, [1]), kwargs = {dtype: torch.float32})
#   %unsqueeze_3 : Tensor "f32[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 2), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %clamp_min : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_5, 1e-05), kwargs = {})
#   %div : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_1, %clamp_min), kwargs = {})
#   %relu : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%div,), kwargs = {})
#   %convert_element_type_2 : Tensor "bf16[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%relu, torch.bfloat16), kwargs = {})
#   return %getitem_1,%buf1,%rsqrt,%convert_element_type_2
triton_per_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_unsqueeze_view_0 = async_compile.triton('triton_per_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_unsqueeze_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 262144, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*i1', 'out_ptr0': '*fp32', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_unsqueeze_view_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 3, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2359296, 'r0_': 56623616}}
)
@triton.jit
def triton_per_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_unsqueeze_view_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 147456
    r0_numel = 64
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 64*x0), None).to(tl.float32)
    tmp22 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr3 + (0)).to(tl.int1)
    tmp27 = tl.broadcast_to(tmp26, [1, 1])
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp6 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp7 = tl.full([1, 1], 64, tl.int32)
    tmp8 = tmp7.to(tl.float32)
    tmp9 = (tmp6 / tmp8)
    tmp10 = tmp2 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp15 = 64.0
    tmp16 = (tmp14 / tmp15)
    tmp17 = 1e-05
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp1 - tmp9
    tmp21 = tmp20 * tmp19
    tmp23 = tmp21 * tmp22
    tmp25 = tmp23 + tmp24
    tmp28 = tmp27.to(tl.float32)
    tmp29 = tmp25 * tmp28
    tmp30 = tmp28.to(tl.float32)
    tmp31 = triton_helpers.maximum(tmp30, tmp17)
    tmp32 = (tmp29 / tmp31)
    tmp33 = tl.full([1, 1], 0, tl.int32)
    tmp34 = triton_helpers.maximum(tmp33, tmp32)
    tmp35 = tmp34.to(tl.float32)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp19, None)
    tl.store(out_ptr1 + (r0_1 + 64*x0), tmp35, None)
    tl.store(out_ptr0 + (x0), tmp9, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/xt/cxt7fbeawhwenwr54sqltt2llnhbd76hzuvkmt6gyz32ggilnwog.py
# Topologically Sorted Source Nodes: [input_2], Original ATen: [aten._to_copy, aten.t]
# Source node to ATen node mapping:
#   input_2 => convert_element_type_3, permute_1
# Graph fragment:
#   %primals_5 : Tensor "f32[128, 64][64, 1]cuda:0" = PlaceHolder[target=primals_5]
#   %convert_element_type_3 : Tensor "bf16[128, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_5, torch.bfloat16), kwargs = {})
#   %permute_1 : Tensor "bf16[64, 128][1, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convert_element_type_3, [1, 0]), kwargs = {})
#   return %permute_1
triton_poi_fused__to_copy_t_1 = async_compile.triton('triton_poi_fused__to_copy_t_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_t_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 65536}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_t_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/mc/cmcd2utmlz6gsq7suucwul6bqvugfkwv64pq7gfoe24f4shm64fr.py
# Topologically Sorted Source Nodes: [input_2, getitem_3, out, mul_2], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.mul]
# Source node to ATen node mapping:
#   getitem_3 => unsqueeze_6, unsqueeze_7, unsqueeze_8
#   input_2 => view_2
#   mul_2 => mul_4
#   out => mul_3
# Graph fragment:
#   %mm : Tensor "bf16[147456, 128][128, 1]cuda:0" = PlaceHolder[target=mm]
#   %primals_6 : Tensor "b8[1][1]cuda:0" = PlaceHolder[target=primals_6]
#   %primals_7 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_7]
#   %view_2 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 384, 384, 128]), kwargs = {})
#   %unsqueeze_6 : Tensor "b8[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_6, 1), kwargs = {})
#   %unsqueeze_7 : Tensor "b8[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "b8[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_7, 3), kwargs = {})
#   %mul_3 : Tensor "bf16[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_2, %unsqueeze_8), kwargs = {})
#   %mul_4 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %primals_7), kwargs = {})
#   return %mul_4
triton_poi_fused__unsafe_view_mul_unsqueeze_2 = async_compile.triton('triton_poi_fused__unsafe_view_mul_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*i1', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_mul_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 188744192}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_mul_unsqueeze_2(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18874368
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 128)
    tmp0 = tl.load(in_ptr0 + (x2), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (0)).to(tl.int1)
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp6 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp0 * tmp3
    tmp5 = tmp4.to(tl.float32)
    tmp7 = tmp5 * tmp6
    tl.store(out_ptr0 + (x2), tmp7, None)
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
        assert_size_stride(primals_1, (64, ), (1, ))
        assert_size_stride(primals_2, (64, ), (1, ))
        assert_size_stride(primals_3, (1, 384, 384, 64), (9437184, 24576, 64, 1))
        assert_size_stride(primals_4, (1, 1), (1, 1))
        assert_size_stride(primals_5, (128, 64), (64, 1))
        assert_size_stride(primals_6, (1, ), (1, ))
        assert_size_stride(primals_7, (128, ), (1, ))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 384, 384, 1), (147456, 384, 1, 1), torch.float32)
            buf1 = empty_strided_cuda((1, 384, 384, 1), (147456, 384, 1, 147456), torch.float32)
            buf3 = reinterpret_tensor(buf1, (1, 384, 384, 1), (147456, 384, 1, 1), 0); del buf1  # reuse
            buf5 = empty_strided_cuda((1, 384, 384, 64), (9437184, 24576, 64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [templates, unpack, getitem_1, templates_1, num, type_1, den, getitem_2, clamp, avg_template_repr, input_1, input_2], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.view, aten.unsqueeze, aten.mul, aten.permute, aten.sum, aten.clamp, aten.div, aten.relu]
            # [Provenance debug handles] triton_per_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_unsqueeze_view_0:1
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_clamp_div_mul_native_layer_norm_permute_relu_sum_unsqueeze_view_0.run(buf3, primals_3, primals_1, primals_2, primals_4, buf0, buf5, 147456, 64, stream=stream0)
            buf4 = empty_strided_cuda((64, 128), (1, 64), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_2], Original ATen: [aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_1.run(primals_5, buf4, 8192, stream=stream0)
            del primals_5
            buf6 = empty_strided_cuda((147456, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [templates, unpack, getitem_1, templates_1, num, type_1, den, getitem_2, clamp, avg_template_repr, input_1, input_2], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.view, aten.unsqueeze, aten.mul, aten.permute, aten.sum, aten.clamp, aten.div, aten.relu, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:3
            extern_kernels.mm(reinterpret_tensor(buf5, (147456, 64), (64, 1), 0), buf4, out=buf6)
            buf7 = empty_strided_cuda((1, 384, 384, 128), (18874368, 49152, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_2, getitem_3, out, mul_2], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.mul]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_mul_unsqueeze_2:4
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_unsqueeze_2.run(buf6, primals_6, primals_7, buf7, 18874368, stream=stream0)
        return (buf7, primals_1, primals_2, primals_3, primals_4, primals_6, primals_7, buf0, buf3, reinterpret_tensor(buf5, (147456, 64), (64, 1), 0), buf6, reinterpret_tensor(buf4, (128, 64), (64, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 384, 384, 64), (9437184, 24576, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_4 = rand_strided((1, 1), (1, 1), device='cuda:0', dtype=torch.bool)
    primals_5 = rand_strided((128, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((1, ), (1, ), device='cuda:0', dtype=torch.bool)
    primals_7 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
