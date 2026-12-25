# AOT ID: ['12_backward']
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


# kernel path: /tmp/mf_real_inductor_3855572/ov/covbu5d2qnrcjuwyx3e7sdiftee3psqgqirvw6ncljlvoy7fwc6v.py
# Topologically Sorted Source Nodes: [convert_element_type_12, normed, convert_element_type_default_1, input_1, input_2, mul_5, view_4, convert_element_type_21, sub_2, mul_6, mul_7, convert_element_type_22, mul_16, sum_5, mul_17, sum_6, mul_18, sub_7, sub_8, div_1, mul_19, convert_element_type_32], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   convert_element_type_12 => convert_element_type_12
#   convert_element_type_21 => convert_element_type_21
#   convert_element_type_22 => convert_element_type_22
#   convert_element_type_32 => convert_element_type_32
#   convert_element_type_default_1 => mul_4
#   div_1 => div_1
#   input_1 => view_1
#   input_2 => sigmoid
#   mul_16 => mul_16
#   mul_17 => mul_17
#   mul_18 => mul_18
#   mul_19 => mul_19
#   mul_5 => mul_5
#   mul_6 => mul_6
#   mul_7 => mul_7
#   normed => convert_element_type, mul, sub
#   sub_2 => sub_2
#   sub_7 => sub_7
#   sub_8 => sub_8
#   sum_5 => sum_5
#   sum_6 => sum_6
#   view_4 => view_4
# Graph fragment:
#   %tangents_1 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %addmm : Tensor "bf16[3136, 128][128, 1]cuda:0" = PlaceHolder[target=addmm]
#   %primals_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %getitem_1 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %sum_5 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=sum_5]
#   %sum_6 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=sum_6]
#   %convert_element_type_12 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%tangents_1, torch.bfloat16), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_1, torch.float32), kwargs = {})
#   %sub : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %mul), kwargs = {})
#   %view_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3136, 128]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_1,), kwargs = {})
#   %mul_5 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %sigmoid), kwargs = {})
#   %view_4 : Tensor "bf16[3136, 128][128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_12, [3136, 128]), kwargs = {})
#   %convert_element_type_21 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_2 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_21), kwargs = {})
#   %mul_6 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_21, %sub_2), kwargs = {})
#   %mul_7 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %mul_6), kwargs = {})
#   %convert_element_type_22 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_7, torch.bfloat16), kwargs = {})
#   %mul_16 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, 128), kwargs = {})
#   %sum_5 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_5, [2], True), kwargs = {})
#   %mul_17 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %mul), kwargs = {})
#   %sum_6 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_17, [2], True), kwargs = {})
#   %mul_18 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %sum_6), kwargs = {})
#   %sub_7 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_16, %sum_5), kwargs = {})
#   %sub_8 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_7, %mul_18), kwargs = {})
#   %div_1 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt, 128), kwargs = {})
#   %mul_19 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, %sub_8), kwargs = {})
#   %convert_element_type_32 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_19, torch.bfloat16), kwargs = {})
#   return %sum_5,%sum_6,%view_4,%convert_element_type_22,%convert_element_type_32
triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_0 = async_compile.triton('triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*bf16', 'out_ptr3': '*bf16', 'out_ptr4': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 25088, 'r0_': 8028160}}
)
@triton.jit
def triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, out_ptr3, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 128*x0), xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp9 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp11 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.sigmoid(tmp1)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp0 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tmp10 = tmp9.to(tl.float32)
    tmp12 = tmp10 - tmp11
    tmp14 = tmp12 * tmp13
    tmp15 = tmp4 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp0.to(tl.float32)
    tmp21 = tmp0 * tmp14
    tmp22 = 1.0
    tmp23 = tmp22 - tmp3
    tmp24 = tmp3 * tmp23
    tmp25 = tmp21 * tmp24
    tmp26 = tmp25.to(tl.float32)
    tmp27 = 0.0078125
    tmp28 = tmp13 * tmp27
    tmp29 = 128.0
    tmp30 = tmp4 * tmp29
    tmp31 = tmp30 - tmp8
    tmp32 = tmp14 * tmp19
    tmp33 = tmp31 - tmp32
    tmp34 = tmp28 * tmp33
    tmp35 = tmp34.to(tl.float32)
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp20, xmask)
    tl.store(out_ptr3 + (r0_1 + 128*x0), tmp26, xmask)
    tl.store(out_ptr4 + (r0_1 + 128*x0), tmp35, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/v7/cv7ksnapgijpqw7xr3xblyk5zdrkxmbtbjnxky6bnj7pvc5fqfll.py
# Topologically Sorted Source Nodes: [convert_element_type_18], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_18 => convert_element_type_18
# Graph fragment:
#   %mm_1 : Tensor "bf16[128, 128][128, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %convert_element_type_18 : Tensor "f32[128, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_1, torch.float32), kwargs = {})
#   return %convert_element_type_18
triton_poi_fused__to_copy_1 = async_compile.triton('triton_poi_fused__to_copy_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 163840}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/ps/cpss4ll6a2jschmh2bxilh6sagpk35qptkvmccqzin22z5f2zqf3.py
# Topologically Sorted Source Nodes: [normed, convert_element_type_default_1, input_1, input_2, convert_element_type_21, sub_2, mul_6, mul_7, convert_element_type_22, view_6, sum_1], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_21 => convert_element_type_21
#   convert_element_type_22 => convert_element_type_22
#   convert_element_type_default_1 => mul_4
#   input_1 => view_1
#   input_2 => sigmoid
#   mul_6 => mul_6
#   mul_7 => mul_7
#   normed => convert_element_type, mul, sub
#   sub_2 => sub_2
#   sum_1 => sum_1
#   view_6 => view_6
# Graph fragment:
#   %convert_element_type_22 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0" = PlaceHolder[target=convert_element_type_22]
#   %convert_element_type : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_1, torch.float32), kwargs = {})
#   %sub : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %mul), kwargs = {})
#   %view_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3136, 128]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_1,), kwargs = {})
#   %convert_element_type_21 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_2 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_21), kwargs = {})
#   %mul_6 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_21, %sub_2), kwargs = {})
#   %mul_7 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %mul_6), kwargs = {})
#   %convert_element_type_22 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_7, torch.bfloat16), kwargs = {})
#   %view_6 : Tensor "bf16[3136, 128][128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_22, [3136, 128]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_6, [0], True), kwargs = {dtype: torch.float32})
#   return %buf7
triton_red_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_2 = async_compile.triton('triton_red_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 828416, 'r0_': 0}}
)
@triton.jit
def triton_red_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3200
    r0_numel = 126
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 128
    x0 = (xindex % 128)
    _tmp8 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = r0_2 + 126*x1
        tmp1 = tl.full([1, 1], 3136, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 128*r0_2 + 16128*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tl.full(tmp4.shape, 0, tmp4.dtype)
        tmp6 = tl.where(tmp2, tmp4, tmp5)
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp9 = _tmp8 + tmp7
        _tmp8 = tl.where(r0_mask & xmask, tmp9, _tmp8)
    tmp8 = tl.sum(_tmp8, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/xr/cxrw3rjm4hgo24qri3yamdf7la3gdnmkolieh5oj2ac4usotveg6.py
# Topologically Sorted Source Nodes: [normed, convert_element_type_default_1, input_1, input_2, convert_element_type_21, sub_2, mul_6, mul_7, convert_element_type_22, view_6, sum_1], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
# Source node to ATen node mapping:
#   convert_element_type_21 => convert_element_type_21
#   convert_element_type_22 => convert_element_type_22
#   convert_element_type_default_1 => mul_4
#   input_1 => view_1
#   input_2 => sigmoid
#   mul_6 => mul_6
#   mul_7 => mul_7
#   normed => convert_element_type, mul, sub
#   sub_2 => sub_2
#   sum_1 => sum_1
#   view_6 => view_6
# Graph fragment:
#   %buf7 : Tensor "f32[1, 128, 25][3200, 1, 128]cuda:0" = PlaceHolder[target=buf7]
#   %convert_element_type : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_1, torch.float32), kwargs = {})
#   %sub : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_4 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tangents_1, %mul), kwargs = {})
#   %view_1 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 3136, 128]), kwargs = {})
#   %sigmoid : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sigmoid.default](args = (%view_1,), kwargs = {})
#   %convert_element_type_21 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%sigmoid, torch.float32), kwargs = {})
#   %sub_2 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %convert_element_type_21), kwargs = {})
#   %mul_6 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_21, %sub_2), kwargs = {})
#   %mul_7 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %mul_6), kwargs = {})
#   %convert_element_type_22 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_7, torch.bfloat16), kwargs = {})
#   %view_6 : Tensor "bf16[3136, 128][128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_22, [3136, 128]), kwargs = {})
#   %sum_1 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_6, [0], True), kwargs = {dtype: torch.float32})
#   return %sum_1
triton_per_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_3 = async_compile.triton('triton_per_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 13824, 'r0_': 0}}
)
@triton.jit
def triton_per_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_3(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 25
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
    tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/pe/cpevi5tlwyjepxlber7bx3me6rxgf7wpch4k56cdzqygj7ig424a.py
# Topologically Sorted Source Nodes: [view_5, convert_element_type_19, view_8, convert_element_type_30, add_3, mul_9, mul_10, sum_2, normed_cond, mul_11, sum_3, mul_12, sub_4, sub_5, div, mul_13, convert_element_type_31], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm_backward, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_3 => add_3
#   convert_element_type_19 => convert_element_type_19
#   convert_element_type_30 => convert_element_type_30
#   convert_element_type_31 => convert_element_type_31
#   div => div
#   mul_10 => mul_10
#   mul_11 => mul_11
#   mul_12 => mul_12
#   mul_13 => mul_13
#   mul_9 => mul_9
#   normed_cond => convert_element_type_1, mul_1, sub_1
#   sub_4 => sub_4
#   sub_5 => sub_5
#   sum_2 => sum_2
#   sum_3 => sum_3
#   view_5 => view_5
#   view_8 => view_8
# Graph fragment:
#   %mm_2 : Tensor "bf16[3136, 128][128, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %mm_3 : Tensor "bf16[3136, 128][128, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %primals_2 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %getitem_3 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0" = PlaceHolder[target=getitem_3]
#   %rsqrt_1 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0" = PlaceHolder[target=rsqrt_1]
#   %sum_2 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=sum_2]
#   %sum_3 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=sum_3]
#   %view_5 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3136, 128]), kwargs = {})
#   %convert_element_type_19 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_5, torch.float32), kwargs = {})
#   %view_8 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1, 3136, 128]), kwargs = {})
#   %convert_element_type_30 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_8, torch.float32), kwargs = {})
#   %add_3 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_19, %convert_element_type_30), kwargs = {})
#   %mul_9 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_3, %primals_2), kwargs = {})
#   %mul_10 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, 128), kwargs = {})
#   %sum_2 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_9, [2], True), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_3, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_1, %getitem_3), kwargs = {})
#   %mul_1 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %mul_1), kwargs = {})
#   %sum_3 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_11, [2], True), kwargs = {})
#   %mul_12 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %sum_3), kwargs = {})
#   %sub_4 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_10, %sum_2), kwargs = {})
#   %sub_5 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_4, %mul_12), kwargs = {})
#   %div : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_1, 128), kwargs = {})
#   %mul_13 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div, %sub_5), kwargs = {})
#   %convert_element_type_31 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_13, torch.bfloat16), kwargs = {})
#   return %sum_2,%sum_3,%convert_element_type_31
triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_4 = async_compile.triton('triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_4', '''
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
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*fp32', 'in_ptr3': '*bf16', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 25088, 'r0_': 4014592}}
)
@triton.jit
def triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp2 = tl.load(in_ptr1 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp5 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr3 + (r0_1 + 128*x0), xmask, other=0.0).to(tl.float32)
    tmp13 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 + tmp3
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tmp12 = tmp11.to(tl.float32)
    tmp14 = tmp12 - tmp13
    tmp16 = tmp14 * tmp15
    tmp17 = tmp6 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = 0.0078125
    tmp23 = tmp15 * tmp22
    tmp24 = 128.0
    tmp25 = tmp6 * tmp24
    tmp26 = tmp25 - tmp10
    tmp27 = tmp16 * tmp21
    tmp28 = tmp26 - tmp27
    tmp29 = tmp23 * tmp28
    tmp30 = tmp29.to(tl.float32)
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/rc/crcvpjsbnph3ckskltaqvwtdlb4pij4c2uxyvx5upz46nvpgfngg.py
# Topologically Sorted Source Nodes: [view_5, convert_element_type_19, view_8, convert_element_type_30, add_3, normed_cond, mul_14, sum_4], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   add_3 => add_3
#   convert_element_type_19 => convert_element_type_19
#   convert_element_type_30 => convert_element_type_30
#   mul_14 => mul_14
#   normed_cond => convert_element_type_1, mul_1, sub_1
#   sum_4 => sum_4
#   view_5 => view_5
#   view_8 => view_8
# Graph fragment:
#   %mm_2 : Tensor "bf16[3136, 128][128, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %mm_3 : Tensor "bf16[3136, 128][128, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %primals_3 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %getitem_3 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0" = PlaceHolder[target=getitem_3]
#   %rsqrt_1 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0" = PlaceHolder[target=rsqrt_1]
#   %view_5 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 3136, 128]), kwargs = {})
#   %convert_element_type_19 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_5, torch.float32), kwargs = {})
#   %view_8 : Tensor "bf16[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1, 3136, 128]), kwargs = {})
#   %convert_element_type_30 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_8, torch.float32), kwargs = {})
#   %add_3 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_19, %convert_element_type_30), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_3, torch.float32), kwargs = {})
#   %sub_1 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_1, %getitem_3), kwargs = {})
#   %mul_1 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 3136, 128][401408, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_3, %mul_1), kwargs = {})
#   %sum_4 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_14, [0, 1]), kwargs = {})
#   return %buf12
triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_5 = async_compile.triton('triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2434048, 'r0_': 25088}}
)
@triton.jit
def triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3200
    r0_numel = 126
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 128
    x0 = (xindex % 128)
    _tmp18 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = r0_2 + 126*x1
        tmp1 = tl.full([1, 1], 3136, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 128*r0_2 + 16128*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tl.load(in_ptr1 + (x0 + 128*r0_2 + 16128*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp6 = tmp5.to(tl.float32)
        tmp7 = tmp4 + tmp6
        tmp8 = tl.load(in_ptr2 + (x0 + 128*r0_2 + 16128*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tl.load(in_ptr3 + (r0_2 + 126*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
        tmp11 = tmp9 - tmp10
        tmp12 = tl.load(in_ptr4 + (r0_2 + 126*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
        tmp13 = tmp11 * tmp12
        tmp14 = tmp7 * tmp13
        tmp15 = tl.full(tmp14.shape, 0, tmp14.dtype)
        tmp16 = tl.where(tmp2, tmp14, tmp15)
        tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
        tmp19 = _tmp18 + tmp17
        _tmp18 = tl.where(r0_mask & xmask, tmp19, _tmp18)
    tmp18 = tl.sum(_tmp18, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp18, xmask)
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
        primals_1, primals_2, primals_3, getitem_1, rsqrt, getitem_3, rsqrt_1, view, addmm, permute_4, permute_6, tangents_1 = args
        args.clear()
        assert_size_stride(primals_1, (1, 3136, 128), (401408, 128, 1))
        assert_size_stride(primals_2, (128, ), (1, ))
        assert_size_stride(primals_3, (1, 3136, 128), (401408, 128, 1))
        assert_size_stride(getitem_1, (1, 3136, 1), (3136, 1, 1))
        assert_size_stride(rsqrt, (1, 3136, 1), (3136, 1, 1))
        assert_size_stride(getitem_3, (1, 3136, 1), (3136, 1, 1))
        assert_size_stride(rsqrt_1, (1, 3136, 1), (3136, 1, 1))
        assert_size_stride(view, (3136, 128), (128, 1))
        assert_size_stride(addmm, (3136, 128), (128, 1))
        assert_size_stride(permute_4, (128, 128), (128, 1))
        assert_size_stride(permute_6, (128, 128), (128, 1))
        assert_size_stride(tangents_1, (1, 3136, 128), (401408, 128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((3136, 128), (128, 1), torch.bfloat16)
            buf4 = empty_strided_cuda((1, 3136, 128), (401408, 128, 1), torch.bfloat16)
            buf17 = empty_strided_cuda((1, 3136, 128), (401408, 128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [convert_element_type_12, normed, convert_element_type_default_1, input_1, input_2, mul_5, view_4, convert_element_type_21, sub_2, mul_6, mul_7, convert_element_type_22, mul_16, sum_5, mul_17, sum_6, mul_18, sub_7, sub_8, div_1, mul_19, convert_element_type_32], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_0:238
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_mul_native_layer_norm_native_layer_norm_backward_sigmoid_sigmoid_backward_view_0.run(tangents_1, addmm, primals_1, getitem_1, rsqrt, buf0, buf4, buf17, 3136, 128, stream=stream0)
            del addmm
            del getitem_1
            del primals_1
            del rsqrt
            del tangents_1
            buf1 = empty_strided_cuda((128, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_2, permute_5], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:239
            extern_kernels.mm(reinterpret_tensor(buf0, (128, 3136), (1, 128), 0), view, out=buf1)
            buf2 = empty_strided_cuda((3136, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [mm_2], Original ATen: [aten.mm]
            # [Provenance debug handles] extern_kernels.mm:240
            extern_kernels.mm(buf0, permute_4, out=buf2)
            del buf0
            del permute_4
            buf3 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_18], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_1:241
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_1.run(buf1, buf3, 16384, stream=stream0)
            del buf1
            buf5 = empty_strided_cuda((3136, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [normed, convert_element_type_default_1, input_1, input_2, convert_element_type_21, sub_2, mul_6, mul_7, convert_element_type_22, view_6, mm_3], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:242
            extern_kernels.mm(reinterpret_tensor(buf4, (3136, 128), (128, 1), 0), permute_6, out=buf5)
            del permute_6
            buf6 = empty_strided_cuda((128, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [normed, convert_element_type_default_1, input_1, input_2, convert_element_type_21, sub_2, mul_6, mul_7, convert_element_type_22, view_6, permute_7, permute_9], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:243
            extern_kernels.mm(reinterpret_tensor(buf4, (128, 3136), (1, 128), 0), view, out=buf6)
            del view
            buf7 = empty_strided_cuda((1, 128, 25), (3200, 1, 128), torch.float32)
            # Topologically Sorted Source Nodes: [normed, convert_element_type_default_1, input_1, input_2, convert_element_type_21, sub_2, mul_6, mul_7, convert_element_type_22, view_6, sum_1], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_red_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_2:244
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_2.run(buf4, buf7, 3200, 126, stream=stream0)
            buf8 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [normed, convert_element_type_default_1, input_1, input_2, convert_element_type_21, sub_2, mul_6, mul_7, convert_element_type_22, view_6, sum_1], Original ATen: [aten._to_copy, aten.native_layer_norm, aten.mul, aten.view, aten.sigmoid, aten.sigmoid_backward, aten.sum]
            # [Provenance debug handles] triton_per_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_3:245
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_3.run(buf7, buf8, 128, 25, stream=stream0)
            buf9 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_29], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_1:246
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_1.run(buf6, buf9, 16384, stream=stream0)
            del buf6
            buf14 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [view_5, convert_element_type_19, view_8, convert_element_type_30, add_3, mul_9, mul_10, sum_2, normed_cond, mul_11, sum_3, mul_12, sub_4, sub_5, div, mul_13, convert_element_type_31], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm_backward, aten.native_layer_norm]
            # [Provenance debug handles] triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_4:247
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_4.run(buf2, buf5, primals_2, primals_3, getitem_3, rsqrt_1, buf14, 3136, 128, stream=stream0)
            del primals_2
            buf12 = reinterpret_tensor(buf7, (128, 25), (1, 128), 0); del buf7  # reuse
            # Topologically Sorted Source Nodes: [view_5, convert_element_type_19, view_8, convert_element_type_30, add_3, normed_cond, mul_14, sum_4], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_5:248
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_add_native_layer_norm_native_layer_norm_backward_view_5.run(buf2, buf5, primals_3, getitem_3, rsqrt_1, buf12, 3200, 126, stream=stream0)
            del buf2
            del buf5
            del getitem_3
            del primals_3
            del rsqrt_1
            buf13 = empty_strided_cuda((128, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [view_5, convert_element_type_19, view_8, convert_element_type_30, add_3, normed_cond, mul_14, sum_4], Original ATen: [aten.view, aten._to_copy, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_3:249
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_mul_native_layer_norm_sigmoid_sigmoid_backward_sum_view_3.run(buf12, buf13, 128, 25, stream=stream0)
            del buf12
        return (buf17, buf13, buf14, buf9, reinterpret_tensor(buf8, (128, ), (1, ), 0), buf3, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 3136, 128), (401408, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    primals_2 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 3136, 128), (401408, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    getitem_1 = rand_strided((1, 3136, 1), (3136, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt = rand_strided((1, 3136, 1), (3136, 1, 1), device='cuda:0', dtype=torch.float32)
    getitem_3 = rand_strided((1, 3136, 1), (3136, 1, 1), device='cuda:0', dtype=torch.float32)
    rsqrt_1 = rand_strided((1, 3136, 1), (3136, 1, 1), device='cuda:0', dtype=torch.float32)
    view = rand_strided((3136, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    addmm = rand_strided((3136, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_4 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    permute_6 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 3136, 128), (401408, 128, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, getitem_1, rsqrt, getitem_3, rsqrt_1, view, addmm, permute_4, permute_6, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
