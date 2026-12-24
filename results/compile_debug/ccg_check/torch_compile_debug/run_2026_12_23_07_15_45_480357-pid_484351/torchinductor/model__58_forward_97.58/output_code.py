# AOT ID: ['58_forward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/ux/cuxvfxepto7mdiwqfcyfljj655mf6txi3pzasxfmtnvwcwea5z3o.py
# Topologically Sorted Source Nodes: [single_repr, single_repr_1], Original ATen: [aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   single_repr => cat
#   single_repr_1 => add, add_1, mul, mul_1, rsqrt, sub, var_mean
# Graph fragment:
#   %primals_1 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %cat : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=cat]
#   %buf2 : Tensor "f32[1, 384, 1][384, 1, 384]cuda:0" = PlaceHolder[target=buf2]
#   %getitem_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_3 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_4 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_4]
#   %cat : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%primals_1, %primals_2], -1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat, [2]), kwargs = {correction: 0, keepdim: True})
#   %add : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_3), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_4), kwargs = {})
#   return %cat,%getitem_1,%buf2,%rsqrt,%add_1
triton_per_fused_cat_native_layer_norm_0 = async_compile.triton('triton_per_fused_cat_native_layer_norm_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_cat_native_layer_norm_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 4, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6144, 'r0_': 6158088}}
)
@triton.jit
def triton_per_fused_cat_native_layer_norm_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 384
    r0_numel = 801
    R0_BLOCK: tl.constexpr = 1024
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
    tmp34 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp36 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp0 = r0_1
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1, 1], 384, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (384*x0 + (r0_1)), r0_mask & tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1, 1], 801, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (417*x0 + ((-384) + r0_1)), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(r0_mask & xmask, tmp11, 0)
    tmp14 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tl.full([1, 1], 801, tl.int32)
    tmp19 = tmp18.to(tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tmp11 - tmp20
    tmp22 = tmp21 * tmp21
    tmp23 = tl.broadcast_to(tmp22, [XBLOCK, R0_BLOCK])
    tmp25 = tl.where(r0_mask & xmask, tmp23, 0)
    tmp26 = tl.sum(tmp25, 1)[:, None].to(tl.float32)
    tmp27 = 801.0
    tmp28 = (tmp26 / tmp27)
    tmp29 = 1e-05
    tmp30 = tmp28 + tmp29
    tmp31 = libdevice.rsqrt(tmp30)
    tmp32 = tmp10 - tmp20
    tmp33 = tmp32 * tmp31
    tmp35 = tmp33 * tmp34
    tmp37 = tmp35 + tmp36
    tl.store(out_ptr0 + (r0_1 + 801*x0), tmp10, r0_mask & xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp31, xmask)
    tl.store(out_ptr2 + (r0_1 + 801*x0), tmp37, r0_mask & xmask)
    tl.store(out_ptr1 + (x0), tmp20, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/nj/cnjzg2fm3mtnuia67oqfo3ur2jrd2eglsk7b63lfsgcbd6widb5p.py
# Topologically Sorted Source Nodes: [truediv, clamp, log, mul], Original ATen: [aten.div, aten.clamp, aten.log, aten.mul]
# Source node to ATen node mapping:
#   clamp => clamp_min
#   log => log
#   mul => mul_2
#   truediv => div
# Graph fragment:
#   %primals_5 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=primals_5]
#   %div : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%primals_5, 16), kwargs = {})
#   %clamp_min : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div, 1e-20), kwargs = {})
#   %log : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%clamp_min,), kwargs = {})
#   %mul_2 : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%log, 0.25), kwargs = {})
#   return %mul_2
triton_poi_fused_clamp_div_log_mul_1 = async_compile.triton('triton_poi_fused_clamp_div_log_mul_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clamp_div_log_mul_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 24}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_div_log_mul_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = 0.0625
    tmp2 = tmp0 * tmp1
    tmp3 = 1e-20
    tmp4 = triton_helpers.maximum(tmp2, tmp3)
    tmp5 = tl_math.log(tmp4)
    tmp6 = 0.25
    tmp7 = tmp5 * tmp6
    tl.store(out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/r2/cr2mruvfjmvhpja67ha53d5alesb74hoppzscdt7eqnzlk3rd3og.py
# Topologically Sorted Source Nodes: [mul_1, fourier_embed, normed_fourier], Original ATen: [aten.mul, aten.cos, aten.native_layer_norm]
# Source node to ATen node mapping:
#   fourier_embed => cos
#   mul_1 => mul_3
#   normed_fourier => add_2, add_3, mul_4, mul_5, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %addmm : Tensor "f32[4, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %buf8 : Tensor "f32[4, 1][1, 4]cuda:0" = PlaceHolder[target=buf8]
#   %getitem_3 : Tensor "f32[4, 1][1, 1]cuda:0" = PlaceHolder[target=getitem_3]
#   %rsqrt_1 : Tensor "f32[4, 1][1, 1]cuda:0" = PlaceHolder[target=rsqrt_1]
#   %primals_8 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=primals_8]
#   %primals_9 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=primals_9]
#   %mul_3 : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%addmm, 6.283185307179586), kwargs = {})
#   %cos : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%mul_3,), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cos, [1]), kwargs = {correction: 0, keepdim: True})
#   %add_2 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %sub_1 : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cos, %getitem_3), kwargs = {})
#   %mul_4 : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_5 : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %primals_8), kwargs = {})
#   %add_3 : Tensor "f32[4, 256][256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %primals_9), kwargs = {})
#   return %getitem_3,%buf8,%rsqrt_1,%add_3
triton_per_fused_cos_mul_native_layer_norm_2 = async_compile.triton('triton_per_fused_cos_mul_native_layer_norm_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_cos_mul_native_layer_norm_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 32, 'r0_': 14336}}
)
@triton.jit
def triton_per_fused_cos_mul_native_layer_norm_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 256*x0), xmask, other=0.0)
    tmp27 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = 6.283185307179586
    tmp2 = tmp0 * tmp1
    tmp3 = tl_math.cos(tmp2)
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(xmask, tmp4, 0)
    tmp7 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tmp11 = tl.full([1, 1], 256, tl.int32)
    tmp12 = tmp11.to(tl.float32)
    tmp13 = (tmp10 / tmp12)
    tmp14 = tmp4 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = 256.0
    tmp21 = (tmp19 / tmp20)
    tmp22 = 1e-05
    tmp23 = tmp21 + tmp22
    tmp24 = libdevice.rsqrt(tmp23)
    tmp25 = tmp3 - tmp13
    tmp26 = tmp25 * tmp24
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp24, xmask)
    tl.store(out_ptr1 + (r0_1 + 256*x0), tmp30, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/5u/c5uqwj6bu3gffooe55cppw6dygvatlldvh5hrzascyexs4czr54a.py
# Topologically Sorted Source Nodes: [fourier_to_single, ], Original ATen: [aten.t, aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_8
#   fourier_to_single => permute_1
# Graph fragment:
#   %primals_10 : Tensor "f32[801, 256][256, 1]cuda:0" = PlaceHolder[target=primals_10]
#   %permute_1 : Tensor "f32[256, 801][1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%primals_10, [1, 0]), kwargs = {})
#   %constant_pad_nd_default_8 : Tensor "f32[256, 804][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%permute_1, [0, 3, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default_8
triton_poi_fused_mm_t_3 = async_compile.triton('triton_poi_fused_mm_t_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_t_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2466816}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_t_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 205824
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 256
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 801, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/gj/cgjg5rmie3cov22aok6s4mmjsrbsn2qfw4vad7zu4kiceukm6mv5.py
# Topologically Sorted Source Nodes: [single_repr_1, , rearrange_1, single_repr_2, layer_norm_2], Original ATen: [aten.native_layer_norm, aten.mm, aten.view, aten.add]
# Source node to ATen node mapping:
#    => slice_tensor_3
#   layer_norm_2 => add_5, add_6, mul_6, mul_7, rsqrt_2, sub_2, var_mean_2
#   rearrange_1 => view_1
#   single_repr_1 => add_1, mul, mul_1, sub
#   single_repr_2 => add_4
# Graph fragment:
#   %mm_default_5 : Tensor "f32[4, 804][804, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_1]
#   %buf16 : Tensor "f32[4, 384, 1][384, 1, 1536]cuda:0" = PlaceHolder[target=buf16]
#   %getitem_5 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_5]
#   %rsqrt_2 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt_2]
#   %primals_11 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_11]
#   %primals_12 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_12]
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_3), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_4), kwargs = {})
#   %slice_tensor_3 : Tensor "f32[4, 801][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default_5, 1, 0, -3), kwargs = {})
#   %view_1 : Tensor "f32[4, 1, 801][804, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor_3, [4, 1, 801]), kwargs = {})
#   %add_4 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %add_1), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_5 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_5,), kwargs = {})
#   %sub_2 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_4, %getitem_5), kwargs = {})
#   %mul_6 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_7 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %primals_11), kwargs = {})
#   %add_6 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %primals_12), kwargs = {})
#   return %getitem_5,%buf16,%rsqrt_2,%add_6
triton_red_fused_add_mm_native_layer_norm_view_4 = async_compile.triton('triton_red_fused_add_mm_native_layer_norm_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 1024},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mm_native_layer_norm_view_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 3, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 24576, 'r0_': 11092248}}
)
@triton.jit
def triton_red_fused_add_mm_native_layer_norm_view_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1536
    r0_numel = 801
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 384
    x0 = (xindex % 384)
    tmp4_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp4_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp4_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_2 + 804*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2 + 801*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp4_mean_next, tmp4_m2_next, tmp4_weight_next = triton_helpers.welford_reduce(
            tmp3, tmp4_mean, tmp4_m2, tmp4_weight, roffset == 0
        )
        tmp4_mean = tl.where(r0_mask & xmask, tmp4_mean_next, tmp4_mean)
        tmp4_m2 = tl.where(r0_mask & xmask, tmp4_m2_next, tmp4_m2)
        tmp4_weight = tl.where(r0_mask & xmask, tmp4_weight_next, tmp4_weight)
    tmp5, tmp6, tmp7 = triton_helpers.welford(tmp4_mean, tmp4_m2, tmp4_weight, 1)
    tmp4 = tmp5[:, None]
    tmp8 = tmp6[:, None]
    tmp9 = tmp7[:, None]
    tl.store(out_ptr0 + (x3), tmp4, xmask)
    tmp10 = 801.0
    tmp11 = (tmp8 / tmp10)
    tmp12 = 1e-05
    tmp13 = tmp11 + tmp12
    tmp14 = libdevice.rsqrt(tmp13)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x3), tmp14, xmask)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp15 = tl.load(in_ptr0 + (r0_2 + 804*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp16 = tl.load(in_ptr1 + (r0_2 + 801*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp20 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp22 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp17 = tmp15 + tmp16
        tmp18 = tmp17 - tmp4
        tmp19 = tmp18 * tmp14
        tmp21 = tmp19 * tmp20
        tmp23 = tmp21 + tmp22
        tl.store(out_ptr1 + (r0_2 + 801*x3), tmp23, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/2k/c2krrkij3gkraz5v7tak3qgqgxkgx435qbzqiy3yevd3op3n5kse.py
# Topologically Sorted Source Nodes: [single_repr_1, , rearrange_1, single_repr_2, layer_norm_2, input_1], Original ATen: [aten.native_layer_norm, aten.mm, aten.view, aten.add]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_6, slice_tensor_3
#   input_1 => view_2
#   layer_norm_2 => add_6, mul_6, mul_7, sub_2
#   rearrange_1 => view_1
#   single_repr_1 => add_1, mul, mul_1, sub
#   single_repr_2 => add_4
# Graph fragment:
#   %add_6 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_6]
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_3), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_4), kwargs = {})
#   %slice_tensor_3 : Tensor "f32[4, 801][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default_5, 1, 0, -3), kwargs = {})
#   %view_1 : Tensor "f32[4, 1, 801][804, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor_3, [4, 1, 801]), kwargs = {})
#   %add_4 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %add_1), kwargs = {})
#   %sub_2 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_4, %getitem_5), kwargs = {})
#   %mul_6 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_7 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %primals_11), kwargs = {})
#   %add_6 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %primals_12), kwargs = {})
#   %view_2 : Tensor "f32[1536, 801][801, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_6, [1536, 801]), kwargs = {})
#   %constant_pad_nd_default_6 : Tensor "f32[1536, 804][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_2, [0, 3, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default_6
triton_poi_fused_add_mm_native_layer_norm_view_5 = async_compile.triton('triton_poi_fused_add_mm_native_layer_norm_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mm_native_layer_norm_view_5', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 14800896}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mm_native_layer_norm_view_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1234944
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 804)
    x1 = xindex // 804
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 801, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x0 + 801*x1), tmp2 & xmask, other=0.0)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/7q/c7qceep3uf4zjruxxx6yljx3up2qp26j6cnw6xplx2a57birxljq.py
# Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_7
# Graph fragment:
#   %primals_13 : Tensor "f32[801, 3204][3204, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %constant_pad_nd_default_7 : Tensor "f32[804, 3204][3204, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_13, [0, 0, 0, 3]), kwargs = {})
#   return %constant_pad_nd_default_7
triton_poi_fused_mm_6 = async_compile.triton('triton_poi_fused_mm_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 30873744}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2576016
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3204
    x2 = xindex
    x0 = (xindex % 3204)
    tmp0 = x1
    tmp1 = tl.full([1], 801, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tl.store(out_ptr0 + (x0 + 3232*x1), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/dl/cdlg7dkxwdnzbzrzssugh5ltgtxxeq453tgovnt4lb2chvfpqml4.py
# Topologically Sorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
#    => triton_kernel_wrapper_mutation_1
# Graph fragment:
#   %mm_default_4 : Tensor "f32[1536, 3204][3232, 1]cuda:0" = PlaceHolder[target=mm_default_4]
#   %triton_kernel_wrapper_mutation_1 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 48, constant_args_idx: 44, grid: [(1536, 1, 1)], tma_descriptor_metadata: {}, kwargs: {x_ptr: %mm_default_4, y_ptr: %empty}})
#   return %buf24
triton_poi_fused_7 = async_compile.triton('triton_poi_fused_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_7', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 59056128}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_7(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4921344
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3204)
    x1 = xindex // 3204
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3232*x1), xmask)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# Original path: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:37
_swiglu_forward_kernel_0 = async_compile.triton('_swiglu_forward_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[{'num_warps': 8, 'num_stages': 3}],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'kernel_name': '_swiglu_forward_kernel_0', 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'x_ptr': '*fp32', 'y_ptr': '*fp32', 'stride_y': 'i32', 'D': 'constexpr', 'BLOCK_SIZE': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'D': 3204, 'BLOCK_SIZE': 2048}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _swiglu_forward_kernel(x_ptr, y_ptr, stride_y, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0).to(tl.int64)

    a_ptr = x_ptr + row_idx * stride_y * 2  # left half of x
    b_ptr = x_ptr + row_idx * stride_y * 2 + stride_y # right half of x 
    y_ptr += row_idx * stride_y

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < stride_y

    a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0)
    b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0).to(tl.float32)
    c_row = b_row * tl.sigmoid(b_row) * a_row # F.silu(b) * a

    tl.store(y_ptr + col_offsets, c_row, mask=mask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/4p/c4pmsf3zbueqlsz37pl5ltzdyyqqly74d2arnekxceyoljuplc42.py
# Topologically Sorted Source Nodes: [single_repr_1, , rearrange_1, single_repr_2, input_3, single_repr_3, layer_norm_3, div_1], Original ATen: [aten.native_layer_norm, aten.mm, aten.view, aten.add, aten._unsafe_view, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#    => slice_tensor_3
#   div_1 => div_1
#   input_3 => view_10
#   layer_norm_3 => add_8, add_9, mul_8, mul_9, rsqrt_3, sub_3, var_mean_3
#   rearrange_1 => view_1
#   single_repr_1 => add_1, mul, mul_1, sub
#   single_repr_2 => add_4
#   single_repr_3 => add_7
# Graph fragment:
#   %mm_2 : Tensor "f32[1536, 801][801, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %mm_default_5 : Tensor "f32[4, 804][804, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_1]
#   %getitem_8 : Tensor "f32[4, 384, 1][384, 1, 1536]cuda:0" = PlaceHolder[target=getitem_8]
#   %buf28 : Tensor "f32[4, 384, 1][384, 1, 1536]cuda:0" = PlaceHolder[target=buf28]
#   %mul_8 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=mul_8]
#   %primals_15 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_15]
#   %primals_16 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_16]
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_3), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_4), kwargs = {})
#   %slice_tensor_3 : Tensor "f32[4, 801][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default_5, 1, 0, -3), kwargs = {})
#   %view_1 : Tensor "f32[4, 1, 801][804, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor_3, [4, 1, 801]), kwargs = {})
#   %add_4 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %add_1), kwargs = {})
#   %view_10 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [4, 384, 801]), kwargs = {})
#   %add_7 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_10, %add_4), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_7, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_8 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_7, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_8,), kwargs = {})
#   %sub_3 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_7, %getitem_8), kwargs = {})
#   %mul_8 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_9 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %primals_15), kwargs = {})
#   %add_9 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %primals_16), kwargs = {})
#   %div_1 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_3, 801), kwargs = {})
#   return %getitem_8,%buf28,%mul_8,%add_9,%div_1
triton_per_fused__unsafe_view_add_mm_native_layer_norm_native_layer_norm_backward_view_8 = async_compile.triton('triton_per_fused__unsafe_view_add_mm_native_layer_norm_native_layer_norm_backward_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__unsafe_view_add_mm_native_layer_norm_native_layer_norm_backward_view_8', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 12288, 'r0_': 25856280}}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mm_native_layer_norm_native_layer_norm_backward_view_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, out_ptr3, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1536
    r0_numel = 801
    R0_BLOCK: tl.constexpr = 1024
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
    r0_2 = r0_index
    x3 = xindex
    x1 = xindex // 384
    x0 = (xindex % 384)
    tmp0 = tl.load(in_ptr0 + (r0_2 + 801*x3), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 804*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_2 + 801*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = tl.full([1, 1], 801, tl.int32)
    tmp13 = tmp12.to(tl.float32)
    tmp14 = (tmp11 / tmp13)
    tmp15 = tmp5 - tmp14
    tmp16 = tmp15 * tmp15
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(r0_mask & xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tmp4 - tmp14
    tmp22 = 801.0
    tmp23 = (tmp20 / tmp22)
    tmp24 = 1e-05
    tmp25 = tmp23 + tmp24
    tmp26 = libdevice.rsqrt(tmp25)
    tmp27 = tmp21 * tmp26
    tmp29 = tmp27 * tmp28
    tmp31 = tmp29 + tmp30
    tmp32 = 0.0012484394506866417
    tmp33 = tmp26 * tmp32
    tl.store(out_ptr2 + (r0_2 + 801*x3), tmp27, r0_mask & xmask)
    tl.store(out_ptr3 + (r0_2 + 801*x3), tmp31, r0_mask & xmask)
    tl.store(out_ptr4 + (x3), tmp33, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/sb/csbs4n5hy4awqcc4bmlx2dwm7ali42ar53ee4k5fcv3wbztiqkvp.py
# Topologically Sorted Source Nodes: [single_repr_1, , rearrange_1, single_repr_2, input_3, single_repr_3, input_6, single_repr_4], Original ATen: [aten.native_layer_norm, aten.mm, aten.view, aten.add, aten._unsafe_view]
# Source node to ATen node mapping:
#    => slice_tensor_3
#   input_3 => view_10
#   input_6 => view_19
#   rearrange_1 => view_1
#   single_repr_1 => add_1, mul, mul_1, sub
#   single_repr_2 => add_4
#   single_repr_3 => add_7
#   single_repr_4 => add_10
# Graph fragment:
#   %mm_4 : Tensor "f32[1536, 801][801, 1]cuda:0" = PlaceHolder[target=mm_4]
#   %mm_2 : Tensor "f32[1536, 801][801, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %mm_default_5 : Tensor "f32[4, 804][804, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_1]
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_3), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_4), kwargs = {})
#   %slice_tensor_3 : Tensor "f32[4, 801][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mm_default_5, 1, 0, -3), kwargs = {})
#   %view_1 : Tensor "f32[4, 1, 801][804, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_tensor_3, [4, 1, 801]), kwargs = {})
#   %add_4 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %add_1), kwargs = {})
#   %view_10 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [4, 384, 801]), kwargs = {})
#   %add_7 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_10, %add_4), kwargs = {})
#   %view_19 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [4, 384, 801]), kwargs = {})
#   %add_10 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_19, %add_7), kwargs = {})
#   return %add_10
triton_poi_fused__unsafe_view_add_mm_native_layer_norm_view_9 = async_compile.triton('triton_poi_fused__unsafe_view_add_mm_native_layer_norm_view_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_mm_native_layer_norm_view_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 20928528}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_mm_native_layer_norm_view_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1230336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 801)
    x2 = xindex // 307584
    x4 = (xindex % 307584)
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr0 + (x3), xmask)
    tmp2 = tl.load(in_ptr1 + (x0 + 804*x2), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x4), xmask, eviction_policy='evict_last')
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 + tmp4
    tmp6 = tmp0 + tmp5
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18 = args
        args.clear()
        assert_size_stride(primals_1, (1, 384, 384), (147456, 384, 1))
        assert_size_stride(primals_2, (1, 384, 417), (160128, 417, 1))
        assert_size_stride(primals_3, (801, ), (1, ))
        assert_size_stride(primals_4, (801, ), (1, ))
        assert_size_stride(primals_5, (4, ), (1, ))
        assert_size_stride(primals_6, (256, 1), (1, 1))
        assert_size_stride(primals_7, (256, ), (1, ))
        assert_size_stride(primals_8, (256, ), (1, ))
        assert_size_stride(primals_9, (256, ), (1, ))
        assert_size_stride(primals_10, (801, 256), (256, 1))
        assert_size_stride(primals_11, (801, ), (1, ))
        assert_size_stride(primals_12, (801, ), (1, ))
        assert_size_stride(primals_13, (801, 3204), (3204, 1))
        assert_size_stride(primals_14, (801, 1602), (1602, 1))
        assert_size_stride(primals_15, (801, ), (1, ))
        assert_size_stride(primals_16, (801, ), (1, ))
        assert_size_stride(primals_17, (801, 3204), (3204, 1))
        assert_size_stride(primals_18, (801, 1602), (1602, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 384, 801), (307584, 801, 1), torch.float32)
            buf1 = empty_strided_cuda((1, 384, 1), (384, 1, 1), torch.float32)
            buf2 = empty_strided_cuda((1, 384, 1), (384, 1, 384), torch.float32)
            buf4 = reinterpret_tensor(buf2, (1, 384, 1), (384, 1, 1), 0); del buf2  # reuse
            buf14 = empty_strided_cuda((1, 384, 801), (307584, 801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [single_repr, single_repr_1], Original ATen: [aten.cat, aten.native_layer_norm]
            # [Provenance debug handles] triton_per_fused_cat_native_layer_norm_0:1
            stream0 = get_raw_stream(0)
            triton_per_fused_cat_native_layer_norm_0.run(buf4, primals_1, primals_2, primals_3, primals_4, buf0, buf1, buf14, 384, 801, stream=stream0)
            del primals_1
            del primals_2
            buf5 = empty_strided_cuda((4, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [truediv, clamp, log, mul], Original ATen: [aten.div, aten.clamp, aten.log, aten.mul]
            # [Provenance debug handles] triton_poi_fused_clamp_div_log_mul_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_div_log_mul_1.run(primals_5, buf5, 4, stream=stream0)
            del primals_5
            buf6 = empty_strided_cuda((4, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [truediv, clamp, log, mul, times, rand_proj], Original ATen: [aten.div, aten.clamp, aten.log, aten.mul, aten.view, aten.t, aten.addmm]
            # [Provenance debug handles] extern_kernels.addmm:3
            extern_kernels.addmm(primals_7, reinterpret_tensor(buf5, (4, 1), (1, 0), 0), reinterpret_tensor(primals_6, (1, 256), (1, 1), 0), alpha=1, beta=1, out=buf6)
            del primals_6
            del primals_7
            buf7 = reinterpret_tensor(buf5, (4, 1), (1, 1), 0); del buf5  # reuse
            buf8 = empty_strided_cuda((4, 1), (1, 4), torch.float32)
            buf10 = reinterpret_tensor(buf8, (4, 1), (1, 1), 0); del buf8  # reuse
            buf11 = empty_strided_cuda((4, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_1, fourier_embed, normed_fourier], Original ATen: [aten.mul, aten.cos, aten.native_layer_norm]
            # [Provenance debug handles] triton_per_fused_cos_mul_native_layer_norm_2:4
            stream0 = get_raw_stream(0)
            triton_per_fused_cos_mul_native_layer_norm_2.run(buf10, buf6, primals_8, primals_9, buf7, buf11, 4, 256, stream=stream0)
            del primals_8
            del primals_9
            buf12 = empty_strided_cuda((256, 804), (1, 256), torch.float32)
            # Topologically Sorted Source Nodes: [fourier_to_single, ], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_t_3:5
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_t_3.run(primals_10, buf12, 205824, stream=stream0)
            buf13 = empty_strided_cuda((4, 804), (804, 1), torch.float32)
            # Topologically Sorted Source Nodes: [fourier_to_single, ], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:6
            extern_kernels.mm(buf11, buf12, out=buf13)
            del buf12
            buf15 = empty_strided_cuda((4, 384, 1), (384, 1, 1), torch.float32)
            buf16 = empty_strided_cuda((4, 384, 1), (384, 1, 1536), torch.float32)
            buf18 = reinterpret_tensor(buf16, (4, 384, 1), (384, 1, 1), 0); del buf16  # reuse
            buf19 = empty_strided_cuda((4, 384, 801), (307584, 801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [single_repr_1, , rearrange_1, single_repr_2, layer_norm_2], Original ATen: [aten.native_layer_norm, aten.mm, aten.view, aten.add]
            # [Provenance debug handles] triton_red_fused_add_mm_native_layer_norm_view_4:7
            stream0 = get_raw_stream(0)
            triton_red_fused_add_mm_native_layer_norm_view_4.run(buf18, buf13, buf14, primals_11, primals_12, buf15, buf19, 1536, 801, stream=stream0)
            del primals_12
            buf20 = empty_strided_cuda((1536, 804), (804, 1), torch.float32)
            # Topologically Sorted Source Nodes: [single_repr_1, , rearrange_1, single_repr_2, layer_norm_2, input_1], Original ATen: [aten.native_layer_norm, aten.mm, aten.view, aten.add]
            # [Provenance debug handles] triton_poi_fused_add_mm_native_layer_norm_view_5:8
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_mm_native_layer_norm_view_5.run(buf19, buf20, 1234944, stream=stream0)
            buf21 = empty_strided_cuda((804, 3204), (3232, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_6:9
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_6.run(primals_13, buf21, 2576016, stream=stream0)
            buf22 = empty_strided_cuda((1536, 3204), (3232, 1), torch.float32)
            # Topologically Sorted Source Nodes: [single_repr_1, , rearrange_1, single_repr_2, layer_norm_2, input_1], Original ATen: [aten.native_layer_norm, aten.mm, aten.view, aten.add]
            # [Provenance debug handles] extern_kernels.mm:10
            extern_kernels.mm(buf20, buf21, out=buf22)
            buf23 = empty_strided_cuda((1536, 1602), (1602, 1), torch.float32)
            buf24 = empty_strided_cuda((1536, 3204), (3204, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] triton_poi_fused_7:11
            stream0 = get_raw_stream(0)
            triton_poi_fused_7.run(buf22, buf24, 4921344, stream=stream0)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] _swiglu_forward_kernel_0:12
            stream0 = get_raw_stream(0)
            _swiglu_forward_kernel_0.run(buf24, buf23, 1602, 1536, 1, 1, stream=stream0)
            del buf24
            buf26 = empty_strided_cuda((1536, 801), (801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_3], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:13
            extern_kernels.mm(buf23, reinterpret_tensor(primals_14, (1602, 801), (1, 1602), 0), out=buf26)
            buf30 = empty_strided_cuda((4, 384, 801), (307584, 801, 1), torch.float32)
            buf31 = empty_strided_cuda((4, 384, 801), (307584, 801, 1), torch.float32)
            buf40 = empty_strided_cuda((4, 384, 1), (384, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [single_repr_1, , rearrange_1, single_repr_2, input_3, single_repr_3, layer_norm_3, div_1], Original ATen: [aten.native_layer_norm, aten.mm, aten.view, aten.add, aten._unsafe_view, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused__unsafe_view_add_mm_native_layer_norm_native_layer_norm_backward_view_8:14
            stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mm_native_layer_norm_native_layer_norm_backward_view_8.run(buf26, buf13, buf14, primals_15, primals_16, buf30, buf31, buf40, 1536, 801, stream=stream0)
            del primals_16
            buf32 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_3, input_4, ], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            # [Provenance debug handles] triton_poi_fused_add_mm_native_layer_norm_view_5:15
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_mm_native_layer_norm_view_5.run(buf31, buf32, 1234944, stream=stream0)
            buf33 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_6:16
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_6.run(primals_17, buf33, 2576016, stream=stream0)
            buf34 = empty_strided_cuda((1536, 3204), (3232, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_3, input_4, ], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:17
            extern_kernels.mm(buf32, buf33, out=buf34)
            del buf32
            del buf33
            buf35 = empty_strided_cuda((1536, 1602), (1602, 1), torch.float32)
            buf36 = empty_strided_cuda((1536, 3204), (3204, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] triton_poi_fused_7:18
            stream0 = get_raw_stream(0)
            triton_poi_fused_7.run(buf34, buf36, 4921344, stream=stream0)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] _swiglu_forward_kernel_0:19
            stream0 = get_raw_stream(0)
            _swiglu_forward_kernel_0.run(buf36, buf35, 1602, 1536, 1, 1, stream=stream0)
            del buf36
            buf38 = empty_strided_cuda((1536, 801), (801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_6], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:20
            extern_kernels.mm(buf35, reinterpret_tensor(primals_18, (1602, 801), (1, 1602), 0), out=buf38)
            buf39 = reinterpret_tensor(buf38, (4, 384, 801), (307584, 801, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [single_repr_1, , rearrange_1, single_repr_2, input_3, single_repr_3, input_6, single_repr_4], Original ATen: [aten.native_layer_norm, aten.mm, aten.view, aten.add, aten._unsafe_view]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_mm_native_layer_norm_view_9:21
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_native_layer_norm_view_9.run(buf39, buf26, buf13, buf14, 1230336, stream=stream0)
            del buf14
            del buf26
        return (buf39, primals_3, primals_4, primals_10, primals_11, primals_13, primals_14, primals_15, primals_17, primals_18, buf0, buf1, buf4, buf6, buf7, buf10, buf11, buf13, buf15, buf18, buf22, buf23, buf30, buf34, buf35, reinterpret_tensor(buf31, (801, 1536), (1, 801), 0), buf40, reinterpret_tensor(buf19, (801, 1536), (1, 801), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 384, 384), (147456, 384, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((1, 384, 417), (160128, 417, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((256, 1), (1, 1), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((801, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    primals_11 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_12 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_13 = rand_strided((801, 3204), (3204, 1), device='cuda:0', dtype=torch.float32)
    primals_14 = rand_strided((801, 1602), (1602, 1), device='cuda:0', dtype=torch.float32)
    primals_15 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_16 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_17 = rand_strided((801, 3204), (3204, 1), device='cuda:0', dtype=torch.float32)
    primals_18 = rand_strided((801, 1602), (1602, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
