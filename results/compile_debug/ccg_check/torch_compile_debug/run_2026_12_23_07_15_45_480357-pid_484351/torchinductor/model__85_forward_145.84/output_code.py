# AOT ID: ['85_forward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/kt/cktdwutnn523upezkkwhpu2nwyv5pfl3wy7dbjko3g5f4ynxxrql.py
# Topologically Sorted Source Nodes: [truediv, clamp, log, mul, times, rand_proj], Original ATen: [aten.div, aten.clamp, aten.log, aten.mul, aten.view, aten.t, aten.addmm]
# Source node to ATen node mapping:
#   clamp => clamp_min
#   log => log
#   mul => mul_2
#   rand_proj => addmm, permute
#   times => view
#   truediv => div
# Graph fragment:
#   %primals_5 : Tensor "f32[1][1]cuda:0" = PlaceHolder[target=primals_5]
#   %mul_2 : Tensor "f32[1][1]cuda:0" = PlaceHolder[target=mul_2]
#   %div : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%primals_5, 16), kwargs = {})
#   %clamp_min : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div, 1e-20), kwargs = {})
#   %log : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%clamp_min,), kwargs = {})
#   %mul_2 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%log, 0.25), kwargs = {})
#   %view : Tensor "f32[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_2, [1, 1]), kwargs = {})
#   %permute : Tensor "f32[1, 256][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%primals_6, [1, 0]), kwargs = {})
#   %addmm : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.addmm.default](args = (%primals_7, %view, %permute), kwargs = {})
#   return %mul_2,%buf6
triton_poi_fused_addmm_clamp_div_log_mul_t_view_0 = async_compile.triton('triton_poi_fused_addmm_clamp_div_log_mul_t_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_addmm_clamp_div_log_mul_t_view_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_addmm_clamp_div_log_mul_t_view_0(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = 0.0625
    tmp3 = tmp1 * tmp2
    tmp4 = 1e-20
    tmp5 = triton_helpers.maximum(tmp3, tmp4)
    tmp6 = tl_math.log(tmp5)
    tmp7 = 0.25
    tmp8 = tmp6 * tmp7
    tl.store(in_out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp8, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/5l/c5lqeogdmxmquxkxos6v6zzjkuxpnnlucoijsnb2d3i527e2auyd.py
# Topologically Sorted Source Nodes: [mul_1, fourier_embed, normed_fourier], Original ATen: [aten.mul, aten.cos, aten.native_layer_norm]
# Source node to ATen node mapping:
#   fourier_embed => cos
#   mul_1 => mul_3
#   normed_fourier => add_2, add_3, mul_4, mul_5, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %addmm : Tensor "f32[1, 256][256, 1]cuda:0" = PlaceHolder[target=addmm]
#   %buf9 : Tensor "f32[1, 1][1, 1]cuda:0" = PlaceHolder[target=buf9]
#   %getitem_3 : Tensor "f32[1, 1][1, 1]cuda:0" = PlaceHolder[target=getitem_3]
#   %rsqrt_1 : Tensor "f32[1, 1][1, 1]cuda:0" = PlaceHolder[target=rsqrt_1]
#   %primals_8 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=primals_8]
#   %primals_9 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=primals_9]
#   %mul_3 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%addmm, 6.283185307179586), kwargs = {})
#   %cos : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%mul_3,), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cos, [1]), kwargs = {correction: 0, keepdim: True})
#   %add_2 : Tensor "f32[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %sub_1 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cos, %getitem_3), kwargs = {})
#   %mul_4 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %primals_8), kwargs = {})
#   %add_3 : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %primals_9), kwargs = {})
#   return %getitem_3,%buf9,%rsqrt_1,%add_3
triton_per_fused_cos_mul_native_layer_norm_1 = async_compile.triton('triton_per_fused_cos_mul_native_layer_norm_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_cos_mul_native_layer_norm_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 5120}}
)
@triton.jit
def triton_per_fused_cos_mul_native_layer_norm_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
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
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), None)
    tmp24 = tl.load(in_ptr1 + (r0_0), None)
    tmp26 = tl.load(in_ptr2 + (r0_0), None)
    tmp1 = 6.283185307179586
    tmp2 = tmp0 * tmp1
    tmp3 = tl_math.cos(tmp2)
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp8 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp9 = tl.full([1, 1], 256, tl.int32)
    tmp10 = tmp9.to(tl.float32)
    tmp11 = (tmp8 / tmp10)
    tmp12 = tmp4 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp17 = 256.0
    tmp18 = (tmp16 / tmp17)
    tmp19 = 1e-05
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp3 - tmp11
    tmp23 = tmp22 * tmp21
    tmp25 = tmp23 * tmp24
    tmp27 = tmp25 + tmp26
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp21, None)
    tl.store(out_ptr1 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp27, None)
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp11, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/7c/c7cutmjaymms3d6cdwryjrkkilgfmhjhgbdrj6fbbmbvy7c3p2fw.py
# Topologically Sorted Source Nodes: [single_repr, single_repr_1, rearrange_1, single_repr_2, layer_norm_2], Original ATen: [aten.cat, aten.native_layer_norm, aten.view, aten.add]
# Source node to ATen node mapping:
#   layer_norm_2 => add_5, add_6, mul_6, mul_7, rsqrt_2, sub_2, var_mean_2
#   rearrange_1 => view_1
#   single_repr => cat
#   single_repr_1 => add, add_1, mul, mul_1, rsqrt, sub, var_mean
#   single_repr_2 => add_4
# Graph fragment:
#   %primals_1 : Tensor "f32[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %cat : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=cat]
#   %buf2 : Tensor "f32[1, 384, 1][384, 1, 384]cuda:0" = PlaceHolder[target=buf2]
#   %mm : Tensor "f32[1, 801][801, 1]cuda:0" = PlaceHolder[target=mm]
#   %getitem_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_3 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_4 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_4]
#   %add_4 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_4]
#   %buf16 : Tensor "f32[1, 384, 1][384, 1, 384]cuda:0" = PlaceHolder[target=buf16]
#   %getitem_5 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_5]
#   %rsqrt_2 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt_2]
#   %primals_11 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_11]
#   %primals_12 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_12]
#   %cat : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%primals_1, %primals_2], -1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat, [2]), kwargs = {correction: 0, keepdim: True})
#   %add : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %sub : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_3), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_4), kwargs = {})
#   %view_1 : Tensor "f32[1, 1, 801][801, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 1, 801]), kwargs = {})
#   %add_4 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %add_1), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_5 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_5,), kwargs = {})
#   %sub_2 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_4, %getitem_5), kwargs = {})
#   %mul_6 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_7 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %primals_11), kwargs = {})
#   %add_6 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %primals_12), kwargs = {})
#   return %cat,%getitem_1,%buf2,%rsqrt,%add_4,%getitem_5,%buf16,%rsqrt_2,%add_6
triton_per_fused_add_cat_native_layer_norm_view_2 = async_compile.triton('triton_per_fused_add_cat_native_layer_norm_view_2', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_cat_native_layer_norm_view_2', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 7, 'num_reduction': 8, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 12288, 'r0_': 8628372}}
)
@triton.jit
def triton_per_fused_add_cat_native_layer_norm_view_2(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp32 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp35 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp37 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp59 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp61 = tl.load(in_ptr6 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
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
    tmp33 = tmp10 - tmp20
    tmp34 = tmp33 * tmp31
    tmp36 = tmp34 * tmp35
    tmp38 = tmp36 + tmp37
    tmp39 = tmp32 + tmp38
    tmp40 = tl.broadcast_to(tmp39, [XBLOCK, R0_BLOCK])
    tmp42 = tl.where(r0_mask & xmask, tmp40, 0)
    tmp43 = tl.broadcast_to(tmp40, [XBLOCK, R0_BLOCK])
    tmp45 = tl.where(r0_mask & xmask, tmp43, 0)
    tmp46 = tl.sum(tmp45, 1)[:, None].to(tl.float32)
    tmp47 = (tmp46 / tmp19)
    tmp48 = tmp40 - tmp47
    tmp49 = tmp48 * tmp48
    tmp50 = tl.broadcast_to(tmp49, [XBLOCK, R0_BLOCK])
    tmp52 = tl.where(r0_mask & xmask, tmp50, 0)
    tmp53 = tl.sum(tmp52, 1)[:, None].to(tl.float32)
    tmp54 = (tmp53 / tmp27)
    tmp55 = tmp54 + tmp29
    tmp56 = libdevice.rsqrt(tmp55)
    tmp57 = tmp39 - tmp47
    tmp58 = tmp57 * tmp56
    tmp60 = tmp58 * tmp59
    tmp62 = tmp60 + tmp61
    tl.store(out_ptr0 + (r0_1 + 801*x0), tmp10, r0_mask & xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp31, xmask)
    tl.store(out_ptr2 + (r0_1 + 801*x0), tmp39, r0_mask & xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr1 + (x0), tmp56, xmask)
    tl.store(out_ptr4 + (r0_1 + 801*x0), tmp62, r0_mask & xmask)
    tl.store(out_ptr1 + (x0), tmp20, xmask)
    tl.store(out_ptr3 + (x0), tmp47, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/b7/cb7pgfms2bdf7qbdgokc65ga5nwlb5aqbx5op3onfdb2ipcm5dex.py
# Topologically Sorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
#    => triton_kernel_wrapper_mutation_1
# Graph fragment:
#   %mm_1 : Tensor "f32[384, 3204][3232, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %triton_kernel_wrapper_mutation_1 : [num_users=0] = call_function[target=torch.ops.higher_order.triton_kernel_wrapper_mutation](args = (), kwargs = {kernel_idx: 79, constant_args_idx: 75, grid: [(384, 1, 1)], tma_descriptor_metadata: {}, kwargs: {x_ptr: %mm_1, y_ptr: %empty}})
#   return %buf22
triton_poi_fused_3 = async_compile.triton('triton_poi_fused_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 14764032}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1230336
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


# kernel path: /tmp/mf_prof_inductor_3841183/qr/cqrih7rkt5nkyt4xvrqaxmrqa7kvzbh6j7cibw7uq7mkcys23jsk.py
# Topologically Sorted Source Nodes: [input_3, single_repr_3, layer_norm_3, div_1], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   div_1 => div_1
#   input_3 => view_10
#   layer_norm_3 => add_8, add_9, mul_8, mul_9, rsqrt_3, sub_3, var_mean_3
#   single_repr_3 => add_7
# Graph fragment:
#   %mm_2 : Tensor "f32[384, 801][801, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %add_4 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_4]
#   %getitem_8 : Tensor "f32[1, 384, 1][384, 1, 384]cuda:0" = PlaceHolder[target=getitem_8]
#   %buf26 : Tensor "f32[1, 384, 1][384, 1, 384]cuda:0" = PlaceHolder[target=buf26]
#   %mul_8 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=mul_8]
#   %primals_15 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_15]
#   %primals_16 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_16]
#   %view_10 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 384, 801]), kwargs = {})
#   %add_7 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_10, %add_4), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_7, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_8 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_7, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_8,), kwargs = {})
#   %sub_3 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_7, %getitem_8), kwargs = {})
#   %mul_8 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_9 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %primals_15), kwargs = {})
#   %add_9 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %primals_16), kwargs = {})
#   %div_1 : Tensor "f32[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_3, 801), kwargs = {})
#   return %getitem_8,%buf26,%mul_8,%add_9,%div_1
triton_per_fused__unsafe_view_add_native_layer_norm_native_layer_norm_backward_4 = async_compile.triton('triton_per_fused__unsafe_view_add_native_layer_norm_native_layer_norm_backward_4', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__unsafe_view_add_native_layer_norm_native_layer_norm_backward_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 3, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3072, 'r0_': 7388424}}
)
@triton.jit
def triton_per_fused__unsafe_view_add_native_layer_norm_native_layer_norm_backward_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, out_ptr3, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp26 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = tl.full([1, 1], 801, tl.int32)
    tmp11 = tmp10.to(tl.float32)
    tmp12 = (tmp9 / tmp11)
    tmp13 = tmp3 - tmp12
    tmp14 = tmp13 * tmp13
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp17 = tl.where(r0_mask & xmask, tmp15, 0)
    tmp18 = tl.sum(tmp17, 1)[:, None].to(tl.float32)
    tmp19 = tmp2 - tmp12
    tmp20 = 801.0
    tmp21 = (tmp18 / tmp20)
    tmp22 = 1e-05
    tmp23 = tmp21 + tmp22
    tmp24 = libdevice.rsqrt(tmp23)
    tmp25 = tmp19 * tmp24
    tmp27 = tmp25 * tmp26
    tmp29 = tmp27 + tmp28
    tmp30 = 0.0012484394506866417
    tmp31 = tmp24 * tmp30
    tl.store(out_ptr2 + (r0_1 + 801*x0), tmp25, r0_mask & xmask)
    tl.store(out_ptr3 + (r0_1 + 801*x0), tmp29, r0_mask & xmask)
    tl.store(out_ptr4 + (x0), tmp31, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/7u/c7uz5wb3zmp2znmgysmwitbppdu2dhtcsrqlkoolfhcn2faxbzqu.py
# Topologically Sorted Source Nodes: [input_3, single_repr_3, input_6, single_repr_4], Original ATen: [aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   input_3 => view_10
#   input_6 => view_19
#   single_repr_3 => add_7
#   single_repr_4 => add_10
# Graph fragment:
#   %mm_4 : Tensor "f32[384, 801][801, 1]cuda:0" = PlaceHolder[target=mm_4]
#   %mm_2 : Tensor "f32[384, 801][801, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %add_4 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_4]
#   %view_10 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 384, 801]), kwargs = {})
#   %add_7 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_10, %add_4), kwargs = {})
#   %view_19 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [1, 384, 801]), kwargs = {})
#   %add_10 : Tensor "f32[1, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_19, %add_7), kwargs = {})
#   return %add_10
triton_poi_fused__unsafe_view_add_5 = async_compile.triton('triton_poi_fused__unsafe_view_add_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6151680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_5(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 307584
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tl.store(in_out_ptr0 + (x0), tmp4, xmask)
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
        assert_size_stride(primals_5, (1, ), (1, ))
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
            buf5 = empty_strided_cuda((1, ), (1, ), torch.float32)
            buf6 = reinterpret_tensor(buf5, (1, 1), (1, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [truediv, clamp, log, mul, times, rand_proj], Original ATen: [aten.div, aten.clamp, aten.log, aten.mul, aten.view, aten.t, aten.addmm]
            # [Provenance debug handles] triton_poi_fused_addmm_clamp_div_log_mul_t_view_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_addmm_clamp_div_log_mul_t_view_0.run(buf6, primals_5, 1, stream=stream0)
            del primals_5
            buf7 = empty_strided_cuda((1, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [truediv, clamp, log, mul, times, rand_proj], Original ATen: [aten.div, aten.clamp, aten.log, aten.mul, aten.view, aten.t, aten.addmm]
            # [Provenance debug handles] extern_kernels.addmm:2
            extern_kernels.addmm(primals_7, buf6, reinterpret_tensor(primals_6, (1, 256), (1, 1), 0), alpha=1, beta=1, out=buf7)
            del primals_6
            del primals_7
            buf8 = buf6; del buf6  # reuse
            buf9 = empty_strided_cuda((1, 1), (1, 1), torch.float32)
            buf11 = buf9; del buf9  # reuse
            buf12 = empty_strided_cuda((1, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_1, fourier_embed, normed_fourier], Original ATen: [aten.mul, aten.cos, aten.native_layer_norm]
            # [Provenance debug handles] triton_per_fused_cos_mul_native_layer_norm_1:3
            stream0 = get_raw_stream(0)
            triton_per_fused_cos_mul_native_layer_norm_1.run(buf11, buf7, primals_8, primals_9, buf8, buf12, 1, 256, stream=stream0)
            del primals_8
            del primals_9
            buf13 = empty_strided_cuda((1, 801), (801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [fourier_to_single], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:4
            extern_kernels.mm(buf12, reinterpret_tensor(primals_10, (256, 801), (1, 256), 0), out=buf13)
            buf0 = empty_strided_cuda((1, 384, 801), (307584, 801, 1), torch.float32)
            buf1 = empty_strided_cuda((1, 384, 1), (384, 1, 1), torch.float32)
            buf2 = empty_strided_cuda((1, 384, 1), (384, 1, 384), torch.float32)
            buf4 = reinterpret_tensor(buf2, (1, 384, 1), (384, 1, 1), 0); del buf2  # reuse
            buf14 = empty_strided_cuda((1, 384, 801), (307584, 801, 1), torch.float32)
            buf15 = empty_strided_cuda((1, 384, 1), (384, 1, 1), torch.float32)
            buf16 = empty_strided_cuda((1, 384, 1), (384, 1, 384), torch.float32)
            buf18 = reinterpret_tensor(buf16, (1, 384, 1), (384, 1, 1), 0); del buf16  # reuse
            buf19 = empty_strided_cuda((1, 384, 801), (307584, 801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [single_repr, single_repr_1, rearrange_1, single_repr_2, layer_norm_2], Original ATen: [aten.cat, aten.native_layer_norm, aten.view, aten.add]
            # [Provenance debug handles] triton_per_fused_add_cat_native_layer_norm_view_2:5
            stream0 = get_raw_stream(0)
            triton_per_fused_add_cat_native_layer_norm_view_2.run(buf4, buf18, primals_1, primals_2, buf13, primals_3, primals_4, primals_11, primals_12, buf0, buf1, buf14, buf15, buf19, 384, 801, stream=stream0)
            del primals_1
            del primals_12
            del primals_2
            buf20 = empty_strided_cuda((384, 3204), (3232, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_2, input_1], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:6
            extern_kernels.mm(reinterpret_tensor(buf19, (384, 801), (801, 1), 0), primals_13, out=buf20)
            buf21 = empty_strided_cuda((384, 1602), (1602, 1), torch.float32)
            buf22 = empty_strided_cuda((384, 3204), (3204, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] triton_poi_fused_3:7
            stream0 = get_raw_stream(0)
            triton_poi_fused_3.run(buf20, buf22, 1230336, stream=stream0)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] _swiglu_forward_kernel_0:8
            stream0 = get_raw_stream(0)
            _swiglu_forward_kernel_0.run(buf22, buf21, 1602, 384, 1, 1, stream=stream0)
            buf24 = empty_strided_cuda((384, 801), (801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_3], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:9
            extern_kernels.mm(buf21, reinterpret_tensor(primals_14, (1602, 801), (1, 1602), 0), out=buf24)
            buf28 = empty_strided_cuda((1, 384, 801), (307584, 801, 1), torch.float32)
            buf29 = empty_strided_cuda((1, 384, 801), (307584, 801, 1), torch.float32)
            buf36 = empty_strided_cuda((1, 384, 1), (384, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_3, single_repr_3, layer_norm_3, div_1], Original ATen: [aten._unsafe_view, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            # [Provenance debug handles] triton_per_fused__unsafe_view_add_native_layer_norm_native_layer_norm_backward_4:10
            stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_native_layer_norm_native_layer_norm_backward_4.run(buf24, buf14, primals_15, primals_16, buf28, buf29, buf36, 384, 801, stream=stream0)
            del primals_16
            buf30 = empty_strided_cuda((384, 3204), (3232, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_3, input_4], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:11
            extern_kernels.mm(reinterpret_tensor(buf29, (384, 801), (801, 1), 0), primals_17, out=buf30)
            buf31 = empty_strided_cuda((384, 1602), (1602, 1), torch.float32)
            buf32 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] triton_poi_fused_3:12
            stream0 = get_raw_stream(0)
            triton_poi_fused_3.run(buf30, buf32, 1230336, stream=stream0)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] _swiglu_forward_kernel_0:13
            stream0 = get_raw_stream(0)
            _swiglu_forward_kernel_0.run(buf32, buf31, 1602, 384, 1, 1, stream=stream0)
            del buf32
            buf34 = empty_strided_cuda((384, 801), (801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_6], Original ATen: [aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:14
            extern_kernels.mm(buf31, reinterpret_tensor(primals_18, (1602, 801), (1, 1602), 0), out=buf34)
            buf35 = reinterpret_tensor(buf34, (1, 384, 801), (307584, 801, 1), 0); del buf34  # reuse
            # Topologically Sorted Source Nodes: [input_3, single_repr_3, input_6, single_repr_4], Original ATen: [aten._unsafe_view, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_5:15
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_5.run(buf35, buf24, buf14, 307584, stream=stream0)
            del buf14
            del buf24
        return (buf35, primals_3, primals_4, primals_10, primals_11, primals_13, primals_14, primals_15, primals_17, primals_18, buf0, buf1, buf4, buf7, buf8, buf11, buf12, buf13, buf15, buf18, buf20, buf21, buf28, buf30, buf31, reinterpret_tensor(buf29, (801, 384), (1, 801), 0), buf36, reinterpret_tensor(buf19, (801, 384), (1, 801), 0), )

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
    primals_5 = rand_strided((1, ), (1, ), device='cuda:0', dtype=torch.float32)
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
