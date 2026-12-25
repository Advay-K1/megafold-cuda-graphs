# AOT ID: ['83_backward']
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


# kernel path: /tmp/mf_real_inductor_3855572/dz/cdzka5ps4mcbmw5yocrdhafzagy2tw7nd4j7icm4ewomjckrfwve.py
# Topologically Sorted Source Nodes: [avg_1, where_1, clamp, unsqueeze, div_1, neg, full, _generalized_scatter, _generalized_scatter_1, add, full_2, cumsum_indices_2, scatter_add], Original ATen: [aten.masked_fill, aten.clamp, aten.unsqueeze, aten.div, aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add => add
#   avg_1 => full_default
#   clamp => clamp_min
#   cumsum_indices_2 => expand, unsqueeze
#   div_1 => div_1
#   full => full_default_2
#   full_2 => full_default_4
#   neg => neg
#   scatter_add => scatter_add
#   unsqueeze => unsqueeze_1
#   where_1 => where_1
# Graph fragment:
#   %full_default : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %tangents_1), kwargs = {})
#   %clamp_min : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%primals_3, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, -1), kwargs = {})
#   %div_1 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_1, %unsqueeze_1), kwargs = {})
#   %neg : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_1,), kwargs = {})
#   %full_default_2 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 385, 768], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %neg, 1, 0, -1), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %div_1, 1, 1, 9223372036854775807), kwargs = {})
#   %add : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %full_default_4 : Tensor "f32[4, 3025, 768][2323200, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 3025, 768], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze : Tensor "i64[1, 385, 1][385, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%constant_pad_nd_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 385, 768][385, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 768]), kwargs = {})
#   %scatter_add : Tensor "f32[4, 3025, 768][2323200, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_4, -2, %expand, %add), kwargs = {})
#   return %scatter_add
triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_0 = async_compile.triton('triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 74342400}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9292800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/6c/c6cnwcc3tk3dfekkkzsb4may27fogip3bncrjgbhpcotd43xixbe.py
# Topologically Sorted Source Nodes: [avg_1, where_1, clamp, unsqueeze, div_1, neg, full, _generalized_scatter, _generalized_scatter_1, add, full_2, cumsum_indices_2, scatter_add], Original ATen: [aten.masked_fill, aten.clamp, aten.unsqueeze, aten.div, aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add => add
#   avg_1 => full_default
#   clamp => clamp_min
#   cumsum_indices_2 => expand, unsqueeze
#   div_1 => div_1
#   full => full_default_2
#   full_2 => full_default_4
#   neg => neg
#   scatter_add => scatter_add
#   unsqueeze => unsqueeze_1
#   where_1 => where_1
# Graph fragment:
#   %constant_pad_nd_1 : Tensor "i64[1, 385][385, 1]cuda:0" = PlaceHolder[target=constant_pad_nd_1]
#   %bitwise_not : Tensor "b8[1, 384, 1][384, 1, 1]cuda:0" = PlaceHolder[target=bitwise_not]
#   %tangents_1 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %primals_3 : Tensor "i64[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %scatter_add : Tensor "f32[4, 3025, 768][2323200, 768, 1]cuda:0" = PlaceHolder[target=scatter_add]
#   %full_default : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %tangents_1), kwargs = {})
#   %clamp_min : Tensor "i64[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%primals_3, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 384, 1][384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clamp_min, -1), kwargs = {})
#   %div_1 : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_1, %unsqueeze_1), kwargs = {})
#   %neg : Tensor "f32[1, 384, 768][294912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_1,), kwargs = {})
#   %full_default_2 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 385, 768], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %neg, 1, 0, -1), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_2, %div_1, 1, 1, 9223372036854775807), kwargs = {})
#   %add : Tensor "f32[1, 385, 768][295680, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %full_default_4 : Tensor "f32[4, 3025, 768][2323200, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 3025, 768], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze : Tensor "i64[1, 385, 1][385, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%constant_pad_nd_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 385, 768][385, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 768]), kwargs = {})
#   %scatter_add : Tensor "f32[4, 3025, 768][2323200, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_4, -2, %expand, %add), kwargs = {})
#   return %buf1
triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_1 = async_compile.triton('triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i1', 'in_ptr2': '*fp32', 'in_ptr3': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_1', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 295680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 768
    x2 = xindex
    x0 = (xindex % 768)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 3025)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 3025")
    tmp2 = x1
    tmp3 = tl.full([1], 384, tl.int64)
    tmp4 = tmp2 < tmp3
    tmp5 = tl.load(in_ptr1 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tmp6 = tl.load(in_ptr2 + (x2), tmp4 & xmask, other=0.0)
    tmp7 = 0.0
    tmp8 = tl.where(tmp5, tmp7, tmp6)
    tmp9 = tl.load(in_ptr3 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.full([1], 1, tl.int64)
    tmp11 = triton_helpers.maximum(tmp9, tmp10)
    tmp12 = tmp11.to(tl.float32)
    tmp13 = (tmp8 / tmp12)
    tmp14 = -tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp4, tmp14, tmp15)
    tmp17 = 0.0
    tmp18 = tl.where(tmp4, tmp16, tmp17)
    tmp19 = tl.full([1], 1, tl.int64)
    tmp20 = tmp2 >= tmp19
    tmp21 = tl.load(in_ptr1 + ((-1) + x1), tmp20 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tmp22 = tl.load(in_ptr2 + ((-768) + x2), tmp20 & xmask, other=0.0)
    tmp23 = 0.0
    tmp24 = tl.where(tmp21, tmp23, tmp22)
    tmp25 = tl.load(in_ptr3 + ((-1) + x1), tmp20 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tl.full([1], 1, tl.int64)
    tmp27 = triton_helpers.maximum(tmp25, tmp26)
    tmp28 = tmp27.to(tl.float32)
    tmp29 = (tmp24 / tmp28)
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp20, tmp29, tmp30)
    tmp32 = tl.where(tmp20, tmp31, tmp17)
    tmp33 = tmp18 + tmp32
    tl.atomic_add(out_ptr0 + (x0 + 768*tmp0), tmp33, xmask, sem='relaxed')
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/gd/cgd6qqznxfby5alqbr2l5qxfpxa7zdqiaxt4xvtqefdgkh4nyhlr.py
# Topologically Sorted Source Nodes: [constant_pad_nd_2, rev, cumsum_2], Original ATen: [aten.constant_pad_nd, aten.flip, aten.cumsum]
# Source node to ATen node mapping:
#   constant_pad_nd_2 => constant_pad_nd_2
#   cumsum_2 => cumsum_2
#   rev => rev
# Graph fragment:
#   %buf1 : Tensor "f32[4, 3025, 768][2323200, 768, 1]cuda:0" = PlaceHolder[target=buf1]
#   %constant_pad_nd_2 : Tensor "f32[4, 3024, 768][2322432, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%scatter_add, [0, 0, -1, 0]), kwargs = {})
#   %rev : Tensor "f32[4, 3024, 768][2322432, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%constant_pad_nd_2, [1]), kwargs = {})
#   %cumsum_2 : Tensor "f32[4, 3024, 768][2322432, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cumsum.default](args = (%rev, 1), kwargs = {})
#   return %cumsum_2
triton_red_fused_constant_pad_nd_cumsum_flip_2 = async_compile.triton('triton_red_fused_constant_pad_nd_cumsum_flip_2', '''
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

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 4096},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_constant_pad_nd_cumsum_flip_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 74317824, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_constant_pad_nd_cumsum_flip_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3072
    r0_numel = 3024
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 768)
    x1 = xindex // 768
    tmp6 = tl.full([XBLOCK, 1], float('nan'), tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = 3024 + ((-1)*r0_2)
        tmp1 = tl.full([1, 1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = tl.load(in_ptr0 + (2322432 + x0 + ((-768)*r0_2) + 2323200*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp7, = tl.associative_scan((tmp5,), 1, _triton_helper_fn_add0)
        tmp8 = triton_helpers.select_one((tmp7), rbase == (RBLOCK - 1), dim=-1, keep_dims=True)
        tmp9 = tmp6 + tmp8
        tmp10 = tmp6 + tmp7
        tmp11 = tl.where(roffset > 0, tmp10, tmp7)
        tmp6 = tl.where(roffset > 0, tmp9, tmp8)
        tl.store(out_ptr0 + (x0 + 768*r0_2 + 2322432*x1), tmp11, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/gd/cgdarqu3cjnbljeafcu4ulwcbjo3dyu5pb7fmggsb6b7mtpozmxw.py
# Topologically Sorted Source Nodes: [avg_1, rev_1, where_2], Original ATen: [aten.masked_fill, aten.flip, aten.threshold_backward]
# Source node to ATen node mapping:
#   avg_1 => full_default
#   rev_1 => rev_1
#   where_2 => where_2
# Graph fragment:
#   %le_1 : Tensor "b8[4, 3024, 768][2322432, 768, 1]cuda:0" = PlaceHolder[target=le_1]
#   %cumsum_2 : Tensor "f32[4, 3024, 768][2322432, 768, 1]cuda:0" = PlaceHolder[target=cumsum_2]
#   %full_default : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %rev_1 : Tensor "f32[4, 3024, 768][2322432, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%cumsum_2, [1]), kwargs = {})
#   %where_2 : Tensor "f32[4, 3024, 768][2322432, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%le_1, %full_default, %rev_1), kwargs = {})
#   return %where_2
triton_poi_fused_flip_masked_fill_threshold_backward_3 = async_compile.triton('triton_poi_fused_flip_masked_fill_threshold_backward_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_flip_masked_fill_threshold_backward_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 120766464}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_flip_masked_fill_threshold_backward_3(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9289728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x3 = xindex
    x0 = (xindex % 768)
    x1 = ((xindex // 768) % 3024)
    x2 = xindex // 2322432
    tmp0 = tl.load(in_ptr0 + (x3), None).to(tl.int1)
    tmp1 = tl.load(in_ptr1 + (2321664 + x0 + ((-768)*x1) + 2322432*x2), None)
    tmp2 = 0.0
    tmp3 = tl.where(tmp0, tmp2, tmp1)
    tl.store(out_ptr0 + (x3), tmp3, None)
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
        primals_1, primals_3, view, constant_pad_nd_1, bitwise_not, le_1, tangents_1 = args
        args.clear()
        assert_size_stride(primals_1, (768, 128), (128, 1))
        assert_size_stride(primals_3, (1, 384), (384, 1))
        assert_size_stride(view, (12096, 128), (128, 1))
        assert_size_stride(constant_pad_nd_1, (1, 385), (385, 1))
        assert_size_stride(bitwise_not, (1, 384, 1), (384, 1, 1))
        assert_size_stride(le_1, (4, 3024, 768), (2322432, 768, 1))
        assert_size_stride(tangents_1, (1, 384, 768), (294912, 768, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((4, 3025, 768), (2323200, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [avg_1, where_1, clamp, unsqueeze, div_1, neg, full, _generalized_scatter, _generalized_scatter_1, add, full_2, cumsum_indices_2, scatter_add], Original ATen: [aten.masked_fill, aten.clamp, aten.unsqueeze, aten.div, aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_0:21
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_0.run(buf0, 9292800, stream=stream0)
            # Topologically Sorted Source Nodes: [avg_1, where_1, clamp, unsqueeze, div_1, neg, full, _generalized_scatter, _generalized_scatter_1, add, full_2, cumsum_indices_2, scatter_add], Original ATen: [aten.masked_fill, aten.clamp, aten.unsqueeze, aten.div, aten.neg, aten.slice_backward, aten.add, aten.new_zeros, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_1:22
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_div_expand_masked_fill_neg_new_zeros_scatter_add_slice_backward_unsqueeze_1.run(constant_pad_nd_1, bitwise_not, tangents_1, primals_3, buf0, 295680, stream=stream0)
            del bitwise_not
            del constant_pad_nd_1
            del primals_3
            del tangents_1
            buf2 = empty_strided_cuda((4, 3024, 768), (2322432, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [constant_pad_nd_2, rev, cumsum_2], Original ATen: [aten.constant_pad_nd, aten.flip, aten.cumsum]
            # [Provenance debug handles] triton_red_fused_constant_pad_nd_cumsum_flip_2:23
            stream0 = get_raw_stream(0)
            triton_red_fused_constant_pad_nd_cumsum_flip_2.run(buf0, buf2, 3072, 3024, stream=stream0)
            del buf0
            buf3 = empty_strided_cuda((4, 3024, 768), (2322432, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [avg_1, rev_1, where_2], Original ATen: [aten.masked_fill, aten.flip, aten.threshold_backward]
            # [Provenance debug handles] triton_poi_fused_flip_masked_fill_threshold_backward_3:24
            stream0 = get_raw_stream(0)
            triton_poi_fused_flip_masked_fill_threshold_backward_3.run(le_1, buf2, buf3, 9289728, stream=stream0)
            del buf2
            del le_1
            buf4 = empty_strided_cuda((768, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [avg_1, rev_1, where_2, view_2, permute_1, permute_4], Original ATen: [aten.masked_fill, aten.flip, aten.threshold_backward, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:25
            extern_kernels.mm(reinterpret_tensor(buf3, (768, 12096), (1, 768), 0), view, out=buf4)
            del view
            buf5 = empty_strided_cuda((12096, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [avg_1, rev_1, where_2, view_2, input_1, permute_3, mm_2], Original ATen: [aten.masked_fill, aten.flip, aten.threshold_backward, aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:26
            extern_kernels.mm(reinterpret_tensor(buf3, (12096, 768), (768, 1), 0), primals_1, out=buf5)
            del buf3
            del primals_1
        return (buf4, reinterpret_tensor(buf5, (4, 3024, 128), (387072, 128, 1), 0), None, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((768, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.int64)
    view = rand_strided((12096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    constant_pad_nd_1 = rand_strided((1, 385), (385, 1), device='cuda:0', dtype=torch.int64)
    bitwise_not = rand_strided((1, 384, 1), (384, 1, 1), device='cuda:0', dtype=torch.bool)
    le_1 = rand_strided((4, 3024, 768), (2322432, 768, 1), device='cuda:0', dtype=torch.bool)
    tangents_1 = rand_strided((1, 384, 768), (294912, 768, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_3, view, constant_pad_nd_1, bitwise_not, le_1, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
