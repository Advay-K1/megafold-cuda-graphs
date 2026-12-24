# AOT ID: ['79_forward']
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


# kernel path: /tmp/mf_prof_inductor_3841183/m5/cm5mhassuw44vrdby2bztin4lptl7vsfdo6dmhsgi7aeb3jaijce.py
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
#   %primals_3 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %sum_1 : Tensor "i64[1][1]cuda:0" = PlaceHolder[target=sum_1]
#   %logical_not_1 : Tensor "b8[][]cuda:0" = PlaceHolder[target=logical_not_1]
#   %gt : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%primals_3, 0), kwargs = {})
#   %sum_1 : Tensor "i64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%primals_3, [-1]), kwargs = {})
#   %le : Tensor "b8[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%sum_1, 3481), kwargs = {})
#   %logical_not : Tensor "b8[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le,), kwargs = {})
#   %any_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%logical_not,), kwargs = {})
#   %logical_not_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %_assert_async : [num_users=0] = call_function[target=torch.ops.aten._assert_async.msg](args = (%logical_not_1, One of the lengths given exceeds the total sequence length of the features passed in.), kwargs = {})
#   %cumsum_1 : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cumsum.default](args = (%primals_3, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%gt, -1), kwargs = {})
#   %bitwise_not : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_2,), kwargs = {})
#   return %sum_1,%cumsum_1,%bitwise_not,%logical_not_1,%_assert_async
triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_0 = async_compile.triton('triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_0', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 9984}}
)
@triton.jit
def triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_0(in_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp11 = tl.full([1, 1], 3481, tl.int64)
    tmp12 = tmp4 <= tmp11
    tmp13 = tmp12 == 0
    tmp14 = tmp13 == 0
    tl.device_assert(tmp14, 'One of the lengths given exceeds the total sequence length of the features passed in.')
    tl.store(out_ptr1 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp7, r0_mask)
    tl.store(out_ptr2 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp10, r0_mask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/bp/cbp56ak3xfwx52fu5a43dbb2k4ppuktcw5jzdq2rnbg73lcj7pgg.py
# Topologically Sorted Source Nodes: [input_1, input_2, cumsum_feats, le_1], Original ATen: [aten._unsafe_view, aten.relu, aten.cumsum, aten.threshold_backward]
# Source node to ATen node mapping:
#   cumsum_feats => cumsum
#   input_1 => view_1
#   input_2 => relu
#   le_1 => le_1
# Graph fragment:
#   %mm : Tensor "f32[13924, 768][768, 1]cuda:0" = PlaceHolder[target=mm]
#   %view_1 : Tensor "f32[4, 3481, 768][2673408, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [4, 3481, 768]), kwargs = {})
#   %relu : Tensor "f32[4, 3481, 768][2673408, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_1,), kwargs = {})
#   %cumsum : Tensor "f32[4, 3481, 768][2673408, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cumsum.default](args = (%relu, 1), kwargs = {})
#   %le_1 : Tensor "b8[4, 3481, 768][2673408, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%relu, 0), kwargs = {})
#   return %cumsum,%le_1
triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_1 = async_compile.triton('triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_1', '''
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
    size_hints={'x': 4096, 'r0_': 4096},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*i1', 'ws_ptr': '*u8', 'xnumel': 'i32', 'r0_numel': 'i32', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'SplitScanGrid', 'autotune_hints': set(), 'kernel_name': 'triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_1', 'mutated_arg_names': ['ws_ptr'], 'optimize_mem': False, 'no_x_dim': True, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 149710848, 'r0_': 0}}
)
@triton.jit
def triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_1(in_ptr0, out_ptr0, out_ptr1, ws_ptr, xnumel, r0_numel, R0_BLOCK : tl.constexpr):
    xnumel = 3072
    XBLOCK: tl.constexpr = 1
    r0_numel = 3481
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
    r0_2 = r0_index
    x0 = (xindex % 768)
    x1 = xindex // 768
    tmp0 = tl.load(in_ptr0 + (x0 + 768*r0_2 + 2673408*x1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.num_programs(0)
    tmp4 = ws_ptr.to(tl.pointer_type(tl.uint64)) + xoffset * 1 * tmp3
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = triton_helpers.maximum(tmp1, tmp0)
    tmp5 = tmp2.to(tl.float32)
    tmp6 = tl.broadcast_to(tmp5, [R0_BLOCK])
    tmp7 = tl.reduce(tmp6, 0, _triton_helper_fn_add0)
    tmp8 = triton_helpers.exclusive_scan_decoupled_lookback(
        tmp4,
        tmp7,
        tl.program_id(0),
        _triton_helper_fn_add0,
        DTYPE_VALUE_AS_UINT=tl.uint32,
        DTYPE_PACK=tl.uint64,
    )
    tmp9 = tl.associative_scan(tmp6, 0, _triton_helper_fn_add0)
    tmp10 = _triton_helper_fn_add0(tmp8, tmp9)
    tmp11 = tl.where(roffset == 0, tmp9, tmp10)
    tmp12 = 0.0
    tmp13 = tmp2 <= tmp12
    tl.store(out_ptr0 + (x0 + 768*r0_2 + 2673408*x1), tmp11, r0_mask)
    tl.store(out_ptr1 + (x0 + 768*r0_2 + 2673408*x1), tmp13, r0_mask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/4s/c4sdcok4yvl5cdnqf24orqbage5r2divygxc7wdsmvmlq3ybbmxc.py
# Topologically Sorted Source Nodes: [cumsum_indices_1], Original ATen: [aten.constant_pad_nd]
# Source node to ATen node mapping:
#   cumsum_indices_1 => constant_pad_nd_1
# Graph fragment:
#   %cumsum_1 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=cumsum_1]
#   %constant_pad_nd_1 : Tensor "i64[1, 385][385, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%cumsum_1, [1, 0], 0.0), kwargs = {})
#   return %constant_pad_nd_1
triton_poi_fused_constant_pad_nd_2 = async_compile.triton('triton_poi_fused_constant_pad_nd_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 9232}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /tmp/mf_prof_inductor_3841183/vr/cvrsip63ui6upowe2exdplreloot6oj7uzpjx6wz7zfhcezvgpgn.py
# Topologically Sorted Source Nodes: [layer_norm], Original ATen: [aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm => add, add_1, mul, mul_1, rsqrt, sub_1, var_mean
# Graph fragment:
#   %primals_4 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %buf9 : Tensor "f32[4, 384, 1][384, 1, 1536]cuda:0" = PlaceHolder[target=buf9]
#   %getitem_1 : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_5 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_5]
#   %primals_6 : Tensor "f32[801][1]cuda:0" = PlaceHolder[target=primals_6]
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%primals_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %add : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[4, 384, 1][384, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %sub_1 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_5), kwargs = {})
#   %add_1 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_6), kwargs = {})
#   return %getitem_1,%buf9,%rsqrt,%add_1
triton_per_fused_native_layer_norm_3 = async_compile.triton('triton_per_fused_native_layer_norm_3', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_native_layer_norm_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 4, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 24576, 'r0_': 14770440}}
)
@triton.jit
def triton_per_fused_native_layer_norm_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 801*x0), r0_mask & xmask, other=0.0)
    tmp24 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp26 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = tl.full([1, 1], 801, tl.int32)
    tmp9 = tmp8.to(tl.float32)
    tmp10 = (tmp7 / tmp9)
    tmp11 = tmp1 - tmp10
    tmp12 = tmp11 * tmp11
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(r0_mask & xmask, tmp13, 0)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tmp17 = 801.0
    tmp18 = (tmp16 / tmp17)
    tmp19 = 1e-05
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp0 - tmp10
    tmp23 = tmp22 * tmp21
    tmp25 = tmp23 * tmp24
    tmp27 = tmp25 + tmp26
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp21, xmask)
    tl.store(out_ptr1 + (r0_1 + 801*x0), tmp27, r0_mask & xmask)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/6z/c6zoi5lhoezgv3evsfp3oiidvjvczukfvcawtwgsyn35di5vdidg.py
# Topologically Sorted Source Nodes: [layer_norm, linear_1, ], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default
#   layer_norm => add_1, mul, mul_1, sub_1
#   linear_1 => view_2
# Graph fragment:
#   %add_1 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0" = PlaceHolder[target=add_1]
#   %sub_1 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_5), kwargs = {})
#   %add_1 : Tensor "f32[4, 384, 801][307584, 801, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_6), kwargs = {})
#   %view_2 : Tensor "f32[1536, 801][801, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_1, [1536, 801]), kwargs = {})
#   %constant_pad_nd_default : Tensor "f32[1536, 804][804, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_2, [0, 3, 0, 0]), kwargs = {})
#   return %constant_pad_nd_default
triton_poi_fused_mm_native_layer_norm_view_4 = async_compile.triton('triton_poi_fused_mm_native_layer_norm_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_native_layer_norm_view_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 14800896}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_native_layer_norm_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /tmp/mf_prof_inductor_3841183/gq/cgqriijjyijvvulmqmatx2aemrcadxt4sm2tjfjdebmuxqgmoufh.py
# Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#    => constant_pad_nd_default_1
# Graph fragment:
#   %primals_7 : Tensor "f32[801, 768][768, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %constant_pad_nd_default_1 : Tensor "f32[804, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_7, [0, 0, 0, 3]), kwargs = {})
#   return %constant_pad_nd_default_1
triton_poi_fused_mm_5 = async_compile.triton('triton_poi_fused_mm_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mm_5', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 7400448}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mm_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 617472
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 768
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 801, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tl.store(out_ptr0 + (x2), tmp3, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/nh/cnh32yeplz5ebhfqeeaug7rvakwxgtmlcefypa7yeb7ovktlthpq.py
# Topologically Sorted Source Nodes: [cumsum_feats_1, cumsum_indices_2, sel_cumsum, getitem, getitem_1, summed, clamp, unsqueeze, avg, avg_1], Original ATen: [aten.constant_pad_nd, aten.unsqueeze, aten.expand, aten.gather, aten.slice, aten.sub, aten.clamp, aten.div, aten.masked_fill]
# Source node to ATen node mapping:
#   avg => div
#   avg_1 => full_default, where
#   clamp => clamp_min
#   cumsum_feats_1 => constant_pad_nd
#   cumsum_indices_2 => expand, unsqueeze
#   getitem => slice_1
#   getitem_1 => slice_2
#   sel_cumsum => gather
#   summed => sub
#   unsqueeze => unsqueeze_1
# Graph fragment:
#   %bitwise_not : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=bitwise_not]
#   %constant_pad_nd_1 : Tensor "i64[1, 385][385, 1]cuda:0" = PlaceHolder[target=constant_pad_nd_1]
#   %cumsum : Tensor "f32[4, 3481, 768][2673408, 768, 1]cuda:0" = PlaceHolder[target=cumsum]
#   %primals_3 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %constant_pad_nd : Tensor "f32[4, 3482, 768][2674176, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%cumsum, [0, 0, 1, 0], 0.0), kwargs = {})
#   %unsqueeze : Tensor "i64[1, 385, 1][385, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%constant_pad_nd_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 385, 768][385, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 768]), kwargs = {})
#   %gather : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.gather.default](args = (%constant_pad_nd, -2, %expand), kwargs = {})
#   %slice_1 : Tensor "f32[1, 384, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%gather, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_2 : Tensor "f32[1, 384, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%gather, 1, 0, -1), kwargs = {})
#   %sub : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_1, %slice_2), kwargs = {})
#   %clamp_min : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%primals_3, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, -1), kwargs = {})
#   %div : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub, %unsqueeze_1), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %div), kwargs = {})
#   return %where
triton_poi_fused_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_6 = async_compile.triton('triton_poi_fused_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_6(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 294912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = xindex // 768
    x0 = (xindex % 768)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last').to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (1 + x1), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last')
    tmp2 = tl.full([XBLOCK], 3482, tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert((0 <= tmp5) & (tmp5 < 3482), "index out of bounds: 0 <= tmp5 < 3482")
    tmp7 = (-1) + tmp5
    tmp8 = tmp7.to(tl.int32)
    tmp9 = tl.full([1], 0, tl.int64)
    tmp10 = tmp8 >= tmp9
    tmp11 = tl.load(in_ptr2 + ((-768) + x0 + 768*tmp5), tmp10, other=0.0)
    tmp13 = tmp12 + tmp2
    tmp14 = tmp12 < 0
    tmp15 = tl.where(tmp14, tmp13, tmp12)
    tl.device_assert((0 <= tmp15) & (tmp15 < 3482), "index out of bounds: 0 <= tmp15 < 3482")
    tmp17 = (-1) + tmp15
    tmp18 = tmp17.to(tl.int32)
    tmp19 = tmp18 >= tmp9
    tmp20 = tl.load(in_ptr2 + ((-768) + x0 + 768*tmp15), tmp19, other=0.0)
    tmp21 = tmp11 - tmp20
    tmp23 = tl.full([1], 1, tl.int64)
    tmp24 = triton_helpers.maximum(tmp22, tmp23)
    tmp25 = tmp24.to(tl.float32)
    tmp26 = (tmp21 / tmp25)
    tmp27 = 0.0
    tmp28 = tl.where(tmp0, tmp27, tmp26)
    tl.store(out_ptr0 + (x2), tmp28, None)
''', device_str='cuda')


# kernel path: /tmp/mf_prof_inductor_3841183/eo/ceomkv7x7fq7d3avekd2bnopncz4cofkau66dyi42cw326yxgfao.py
# Topologically Sorted Source Nodes: [cumsum_feats_1, cumsum_indices_2, sel_cumsum, getitem, getitem_1, summed, clamp, unsqueeze, avg, avg_1, linear_1, tokens], Original ATen: [aten.constant_pad_nd, aten.unsqueeze, aten.expand, aten.gather, aten.slice, aten.sub, aten.clamp, aten.div, aten.masked_fill, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   avg => div
#   avg_1 => full_default, where
#   clamp => clamp_min
#   cumsum_feats_1 => constant_pad_nd
#   cumsum_indices_2 => expand, unsqueeze
#   getitem => slice_1
#   getitem_1 => slice_2
#   linear_1 => view_3
#   sel_cumsum => gather
#   summed => sub
#   tokens => add_2
#   unsqueeze => unsqueeze_1
# Graph fragment:
#   %mm_default : Tensor "f32[1536, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %where : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0" = PlaceHolder[target=where]
#   %constant_pad_nd : Tensor "f32[4, 3482, 768][2674176, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%cumsum, [0, 0, 1, 0], 0.0), kwargs = {})
#   %unsqueeze : Tensor "i64[1, 385, 1][385, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%constant_pad_nd_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 385, 768][385, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 768]), kwargs = {})
#   %gather : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.gather.default](args = (%constant_pad_nd, -2, %expand), kwargs = {})
#   %slice_1 : Tensor "f32[1, 384, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%gather, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_2 : Tensor "f32[1, 384, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%gather, 1, 0, -1), kwargs = {})
#   %sub : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_1, %slice_2), kwargs = {})
#   %clamp_min : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%primals_3, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, -1), kwargs = {})
#   %div : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub, %unsqueeze_1), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %div), kwargs = {})
#   %view_3 : Tensor "f32[4, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_default, [4, 384, 768]), kwargs = {})
#   %add_2 : Tensor "f32[4, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_3, %where), kwargs = {})
#   return %add_2
triton_poi_fused__unsafe_view_add_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 15335424}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_7(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1179648
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 294912)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, None)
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
        assert_size_stride(primals_1, (768, 128), (128, 1))
        assert_size_stride(primals_2, (4, 3481, 128), (445568, 128, 1))
        assert_size_stride(primals_3, (1, 384), (384, 1))
        assert_size_stride(primals_4, (4, 384, 801), (307584, 801, 1))
        assert_size_stride(primals_5, (801, ), (1, ))
        assert_size_stride(primals_6, (801, ), (1, ))
        assert_size_stride(primals_7, (801, 768), (768, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((13924, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.t, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:1
            extern_kernels.mm(reinterpret_tensor(primals_2, (13924, 128), (128, 1), 0), reinterpret_tensor(primals_1, (128, 768), (1, 128), 0), out=buf0)
            buf5 = empty_strided_cuda((1, 384), (384, 1), torch.int64)
            buf7 = empty_strided_cuda((1, 384, 1), (384, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [mask, sum_1, le, all_1, _assert_async, cumsum_indices, unsqueeze_1, invert], Original ATen: [aten.gt, aten.sum, aten.le, aten.all, aten._assert_async, aten.cumsum, aten.unsqueeze, aten.bitwise_not]
            # [Provenance debug handles] triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_0:2
            stream0 = get_raw_stream(0)
            triton_per_fused__assert_async_all_bitwise_not_cumsum_gt_le_sum_unsqueeze_0.run(primals_3, buf5, buf7, 1, 384, stream=stream0)
            buf4 = empty_strided_cuda((4, 3481, 768), (2673408, 768, 1), torch.float32)
            buf18 = empty_strided_cuda((4, 3481, 768), (2673408, 768, 1), torch.bool)
            # Topologically Sorted Source Nodes: [input_1, input_2, cumsum_feats, le_1], Original ATen: [aten._unsafe_view, aten.relu, aten.cumsum, aten.threshold_backward]
            # [Provenance debug handles] triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_1:3
            workspace_0 = empty_strided_cuda((344064, ), (1, ), torch.uint8)
            workspace_0.zero_()
            stream0 = get_raw_stream(0)
            triton_spl_fused__unsafe_view_cumsum_relu_threshold_backward_1.run(buf0, buf4, buf18, workspace_0, 3072, 3481, stream=stream0)
            del workspace_0
            del buf0
            buf6 = empty_strided_cuda((1, 385), (385, 1), torch.int64)
            # Topologically Sorted Source Nodes: [cumsum_indices_1], Original ATen: [aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_constant_pad_nd_2:4
            stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_2.run(buf5, buf6, 385, stream=stream0)
            del buf5
            buf8 = empty_strided_cuda((4, 384, 1), (384, 1, 1), torch.float32)
            buf9 = empty_strided_cuda((4, 384, 1), (384, 1, 1536), torch.float32)
            buf11 = reinterpret_tensor(buf9, (4, 384, 1), (384, 1, 1), 0); del buf9  # reuse
            buf12 = empty_strided_cuda((4, 384, 801), (307584, 801, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm], Original ATen: [aten.native_layer_norm]
            # [Provenance debug handles] triton_per_fused_native_layer_norm_3:5
            stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_3.run(buf11, primals_4, primals_5, primals_6, buf8, buf12, 1536, 801, stream=stream0)
            del primals_6
            buf13 = empty_strided_cuda((1536, 804), (804, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm, linear_1, ], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_native_layer_norm_view_4:6
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_native_layer_norm_view_4.run(buf12, buf13, 1234944, stream=stream0)
            buf14 = empty_strided_cuda((804, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: [aten.mm]
            # [Provenance debug handles] triton_poi_fused_mm_5:7
            stream0 = get_raw_stream(0)
            triton_poi_fused_mm_5.run(primals_7, buf14, 617472, stream=stream0)
            buf15 = empty_strided_cuda((1536, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm, linear_1, ], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:8
            extern_kernels.mm(buf13, buf14, out=buf15)
            del buf13
            del buf14
            buf16 = empty_strided_cuda((1, 384, 768), (294912, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cumsum_feats_1, cumsum_indices_2, sel_cumsum, getitem, getitem_1, summed, clamp, unsqueeze, avg, avg_1], Original ATen: [aten.constant_pad_nd, aten.unsqueeze, aten.expand, aten.gather, aten.slice, aten.sub, aten.clamp, aten.div, aten.masked_fill]
            # [Provenance debug handles] triton_poi_fused_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_6:9
            stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_6.run(buf7, buf6, buf4, primals_3, buf16, 294912, stream=stream0)
            del buf4
            buf17 = reinterpret_tensor(buf15, (4, 384, 768), (294912, 768, 1), 0); del buf15  # reuse
            # Topologically Sorted Source Nodes: [cumsum_feats_1, cumsum_indices_2, sel_cumsum, getitem, getitem_1, summed, clamp, unsqueeze, avg, avg_1, linear_1, tokens], Original ATen: [aten.constant_pad_nd, aten.unsqueeze, aten.expand, aten.gather, aten.slice, aten.sub, aten.clamp, aten.div, aten.masked_fill, aten._unsafe_view, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_7:10
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clamp_constant_pad_nd_div_expand_gather_masked_fill_slice_sub_unsqueeze_7.run(buf17, buf16, 1179648, stream=stream0)
            del buf16
        return (buf17, primals_1, primals_3, primals_4, primals_5, primals_7, reinterpret_tensor(primals_2, (13924, 128), (128, 1), 0), buf6, buf7, buf8, buf11, reinterpret_tensor(buf12, (801, 1536), (1, 801), 0), buf18, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((768, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((4, 3481, 128), (445568, 128, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    primals_4 = rand_strided((4, 384, 801), (307584, 801, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((801, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((801, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
