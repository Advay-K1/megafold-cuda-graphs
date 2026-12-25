# AOT ID: ['53_inference']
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


# kernel path: /tmp/mf_real_inductor_3855572/7e/c7edld24n4iyjupgvbtv6whxwwmhhfg5psql2tbsfykonymcaxvi.py
# Topologically Sorted Source Nodes: [getitem, mul, num], Original ATen: [aten.unsqueeze, aten.mul, aten.permute, aten.sum]
# Source node to ATen node mapping:
#   getitem => unsqueeze
#   mul => mul
#   num => permute, sum_1
# Graph fragment:
#   %arg0_1 : Tensor "f32[48, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %unsqueeze : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul : Tensor "f32[48, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %unsqueeze), kwargs = {})
#   %permute : Tensor "f32[48, 3, 3136][9408, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul, [0, 2, 1]), kwargs = {})
#   %sum_1 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%permute, [2]), kwargs = {})
#   return %buf0
triton_red_fused_mul_permute_sum_unsqueeze_0 = async_compile.triton('triton_red_fused_mul_permute_sum_unsqueeze_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i1', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_mul_permute_sum_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1835136, 'r0_': 3136}}
)
@triton.jit
def triton_red_fused_mul_permute_sum_unsqueeze_0(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3600
    r0_numel = 126
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = ((xindex // 3) % 25)
    x0 = (xindex % 3)
    x2 = xindex // 75
    _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x4 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        tmp0 = r0_3 + 126*x1
        tmp1 = tl.full([1, 1], 3136, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 3*r0_3 + 378*x1 + 9408*x2), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr1 + (r0_3 + 126*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tmp3 * tmp5
        tmp7 = tl.full(tmp6.shape, 0, tmp6.dtype)
        tmp8 = tl.where(tmp2, tmp6, tmp7)
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    tl.store(out_ptr0 + (x4), tmp10, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/bu/cbujcvt7hcyvm2fph5rciihubyiw2g5wteoow4stf2dridxi4c2j.py
# Topologically Sorted Source Nodes: [getitem, mul, num], Original ATen: [aten.unsqueeze, aten.mul, aten.permute, aten.sum]
# Source node to ATen node mapping:
#   getitem => unsqueeze
#   mul => mul
#   num => permute, sum_1
# Graph fragment:
#   %buf0 : Tensor "f32[48, 3, 25][75, 1, 3]cuda:0" = PlaceHolder[target=buf0]
#   %unsqueeze : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul : Tensor "f32[48, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %unsqueeze), kwargs = {})
#   %permute : Tensor "f32[48, 3, 3136][9408, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul, [0, 2, 1]), kwargs = {})
#   %sum_1 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%permute, [2]), kwargs = {})
#   return %sum_1
triton_per_fused_mul_permute_sum_unsqueeze_1 = async_compile.triton('triton_per_fused_mul_permute_sum_unsqueeze_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_mul_permute_sum_unsqueeze_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 15552, 'r0_': 0}}
)
@triton.jit
def triton_per_fused_mul_permute_sum_unsqueeze_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 144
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
    r0_2 = r0_index
    x0 = (xindex % 3)
    x1 = xindex // 3
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 3*r0_2 + 75*x1), r0_mask & xmask, other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp4, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/kk/ckktda4byxm6pe22z2nmkbhgytjmkgytfja7z5hz5uswlpto7xoj.py
# Topologically Sorted Source Nodes: [float_1, den], Original ATen: [aten._to_copy, aten.sum]
# Source node to ATen node mapping:
#   den => sum_2
#   float_1 => convert_element_type
# Graph fragment:
#   %arg1_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convert_element_type : Tensor "f32[1, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float32), kwargs = {})
#   %sum_2 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type, [1]), kwargs = {})
#   return %sum_2
triton_red_fused__to_copy_sum_2 = async_compile.triton('triton_red_fused__to_copy_sum_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 4096},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'out_ptr0': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_sum_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 3136}}
)
@triton.jit
def triton_red_fused__to_copy_sum_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 3136
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0).to(tl.int1)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp3, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/jj/cjjctzvvy6yqvl3bjxptyitwzslkpxgliokjwfznjwar4f22hrmp.py
# Topologically Sorted Source Nodes: [, inductor_random], Original ATen: [aten.rand]
# Source node to ATen node mapping:
#    => inductor_lookup_seed_default
#   inductor_random => inductor_random_default_1
# Graph fragment:
#   %inductor_seeds_default : Tensor "i64[2][1]cuda:0" = PlaceHolder[target=inductor_seeds_default]
#   %inductor_lookup_seed_default : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 0), kwargs = {})
#   %inductor_random_default_1 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([48, 3], %inductor_lookup_seed_default, rand), kwargs = {})
#   return %inductor_random_default_1
triton_poi_fused_rand_3 = async_compile.triton('triton_poi_fused_rand_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_rand_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1152}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_rand_3(in_ptr0, out_ptr0, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = x0
    tmp2 = tl.rand(tmp0, (tmp1).to(tl.uint32))
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/yg/cygqu2agwlg2qgdjn43b56xr4dxo5fbdskwzyvzwx4ymoz76b2o5.py
# Topologically Sorted Source Nodes: [eye, repeat, rotation_matrix, setitem, mul_2, angles, cos_angles, getitem_4, getitem_5, mul_4, , _generalized_scatter_1, setitem_1, getitem_6, sin_angles, getitem_7, mul_5, getitem_8, mul_6, getitem_9, getitem_10, mul_7, sub_1, _generalized_scatter_3, setitem_2, getitem_11, getitem_12, mul_8, getitem_13, mul_9, getitem_14, getitem_15, mul_10, add, _generalized_scatter_5, setitem_3, getitem_16, getitem_17, mul_11], Original ATen: [aten.eye, aten.unsqueeze, aten.expand, aten.clone, aten.select, aten.mul, aten.cos, aten.copy, aten.sin, aten.sub, aten.add]
# Source node to ATen node mapping:
#    => select_int, select_int_1, select_int_2, select_int_3, select_scatter_default, select_scatter_default_2, select_scatter_default_4, select_scatter_default_6
#   _generalized_scatter_1 => select_scatter_default_1
#   _generalized_scatter_3 => select_scatter_default_3
#   _generalized_scatter_5 => select_scatter_default_5
#   add => add
#   angles => mul_3
#   cos_angles => cos
#   eye => convert_element_type_1, eq, iota, iota_1, unsqueeze_5
#   getitem_10 => select_11
#   getitem_11 => select_20
#   getitem_12 => select_21
#   getitem_13 => select_22
#   getitem_14 => select_23
#   getitem_15 => select_24
#   getitem_16 => select_33
#   getitem_17 => select_34
#   getitem_4 => select
#   getitem_5 => select_1
#   getitem_6 => select_7
#   getitem_7 => select_8
#   getitem_8 => select_9
#   getitem_9 => select_10
#   mul_10 => mul_10
#   mul_11 => mul_11
#   mul_2 => mul_2
#   mul_4 => mul_4
#   mul_5 => mul_5
#   mul_6 => mul_6
#   mul_7 => mul_7
#   mul_8 => mul_8
#   mul_9 => mul_9
#   repeat => expand, unsqueeze_6
#   rotation_matrix => clone
#   setitem => copy, select_2, select_3
#   setitem_1 => copy_1, select_15, select_16
#   setitem_2 => copy_2, select_28, select_29
#   setitem_3 => copy_3, select_38, select_39
#   sin_angles => sin
#   sub_1 => sub_1
# Graph fragment:
#   %inductor_random_default_1 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=inductor_random_default_1]
#   %select_scatter_default_2 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=select_scatter_default_2]
#   %select_scatter_default_4 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=select_scatter_default_4]
#   %iota : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_5 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, -1), kwargs = {})
#   %iota_1 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_5, %iota_1), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq, torch.float32), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[1, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%convert_element_type_1, 0), kwargs = {})
#   %expand : Tensor "f32[48, 3, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_6, [48, -1, -1]), kwargs = {})
#   %clone : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {})
#   %select_2 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%clone, 1, 0), kwargs = {})
#   %select_3 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_2, 1, 0), kwargs = {})
#   %mul_2 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%inductor_random_default_1, 2), kwargs = {})
#   %mul_3 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, 3.141592653589793), kwargs = {})
#   %cos : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.cos.default](args = (%mul_3,), kwargs = {})
#   %select : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 0), kwargs = {})
#   %select_1 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 1), kwargs = {})
#   %mul_4 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select, %select_1), kwargs = {})
#   %copy : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_3, %mul_4), kwargs = {})
#   %select_int : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%clone, 1, 0), kwargs = {})
#   %select_scatter_default : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int, %copy, 1, 0), kwargs = {})
#   %select_scatter_default_1 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%clone, %select_scatter_default, 1, 0), kwargs = {})
#   %select_15 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_1, 1, 0), kwargs = {})
#   %select_16 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_15, 1, 1), kwargs = {})
#   %select_7 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 0), kwargs = {})
#   %sin : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=15] = call_function[target=torch.ops.aten.sin.default](args = (%mul_3,), kwargs = {})
#   %select_8 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 1), kwargs = {})
#   %mul_5 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_7, %select_8), kwargs = {})
#   %select_9 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 2), kwargs = {})
#   %mul_6 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %select_9), kwargs = {})
#   %select_10 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 0), kwargs = {})
#   %select_11 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 2), kwargs = {})
#   %mul_7 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_10, %select_11), kwargs = {})
#   %sub_1 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_6, %mul_7), kwargs = {})
#   %copy_1 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_16, %sub_1), kwargs = {})
#   %select_int_1 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_1, 1, 0), kwargs = {})
#   %select_scatter_default_2 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int_1, %copy_1, 1, 1), kwargs = {})
#   %select_scatter_default_3 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_1, %select_scatter_default_2, 1, 0), kwargs = {})
#   %select_28 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_3, 1, 0), kwargs = {})
#   %select_29 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_28, 1, 2), kwargs = {})
#   %select_20 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 0), kwargs = {})
#   %select_21 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 1), kwargs = {})
#   %mul_8 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_20, %select_21), kwargs = {})
#   %select_22 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 2), kwargs = {})
#   %mul_9 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %select_22), kwargs = {})
#   %select_23 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 0), kwargs = {})
#   %select_24 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 2), kwargs = {})
#   %mul_10 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_23, %select_24), kwargs = {})
#   %add : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %mul_10), kwargs = {})
#   %copy_2 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_29, %add), kwargs = {})
#   %select_int_2 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_3, 1, 0), kwargs = {})
#   %select_scatter_default_4 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int_2, %copy_2, 1, 2), kwargs = {})
#   %select_scatter_default_5 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_3, %select_scatter_default_4, 1, 0), kwargs = {})
#   %select_38 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_5, 1, 1), kwargs = {})
#   %select_39 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_38, 1, 0), kwargs = {})
#   %select_33 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 0), kwargs = {})
#   %select_34 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 1), kwargs = {})
#   %mul_11 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_33, %select_34), kwargs = {})
#   %copy_3 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_39, %mul_11), kwargs = {})
#   %select_int_3 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_5, 1, 1), kwargs = {})
#   %select_scatter_default_6 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int_3, %copy_3, 1, 0), kwargs = {})
#   return %select_scatter_default_2,%select_scatter_default_4,%select_scatter_default_6
triton_poi_fused_add_clone_copy_cos_expand_eye_mul_select_sin_sub_unsqueeze_4 = async_compile.triton('triton_poi_fused_add_clone_copy_cos_expand_eye_mul_select_sin_sub_unsqueeze_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clone_copy_cos_expand_eye_mul_select_sin_sub_unsqueeze_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3456}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clone_copy_cos_expand_eye_mul_select_sin_sub_unsqueeze_4(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp3 = tl.load(in_ptr0 + (3*x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr0 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp0 = x0
    tmp1 = tl.full([1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp4 = 2.0
    tmp5 = tmp3 * tmp4
    tmp6 = 3.141592653589793
    tmp7 = tmp5 * tmp6
    tmp8 = tl_math.cos(tmp7)
    tmp10 = tmp9 * tmp4
    tmp11 = tmp10 * tmp6
    tmp12 = tl_math.sin(tmp11)
    tmp13 = tmp8 * tmp12
    tmp15 = tmp14 * tmp4
    tmp16 = tmp15 * tmp6
    tmp17 = tl_math.sin(tmp16)
    tmp18 = tmp13 * tmp17
    tmp19 = tl_math.sin(tmp7)
    tmp20 = tl_math.cos(tmp16)
    tmp21 = tmp19 * tmp20
    tmp22 = tmp18 - tmp21
    tmp23 = tl.full([1], 0, tl.int32)
    tmp24 = tmp23 == tmp23
    tmp25 = tmp0 == tmp23
    tmp26 = tl_math.cos(tmp11)
    tmp27 = tmp8 * tmp26
    tmp28 = tl.full([1], 0, tl.uint8)
    tmp29 = tmp0.to(tl.int16).to(tl.uint8)
    tmp30 = tmp28 == tmp29
    tmp31 = tmp30.to(tl.float32)
    tmp32 = tl.where(tmp25, tmp27, tmp31)
    tmp33 = tl.where(tmp24, tmp32, tmp31)
    tmp34 = tl.where(tmp2, tmp22, tmp33)
    tmp35 = tl.full([1], 2, tl.int32)
    tmp36 = tmp0 == tmp35
    tmp37 = tmp13 * tmp20
    tmp38 = tmp19 * tmp17
    tmp39 = tmp37 + tmp38
    tmp40 = tl.where(tmp24, tmp34, tmp33)
    tmp41 = tl.where(tmp36, tmp39, tmp40)
    tmp42 = tmp19 * tmp26
    tmp43 = tmp1 == tmp23
    tmp44 = tl.full([1], 1, tl.uint8)
    tmp45 = tmp44 == tmp29
    tmp46 = tmp45.to(tl.float32)
    tmp47 = tl.where(tmp43, tmp32, tmp46)
    tmp48 = tl.where(tmp43, tmp34, tmp47)
    tmp49 = tl.where(tmp43, tmp41, tmp48)
    tmp50 = tl.where(tmp25, tmp42, tmp49)
    tl.store(out_ptr0 + (x2), tmp34, xmask)
    tl.store(out_ptr1 + (x2), tmp41, xmask)
    tl.store(out_ptr2 + (x2), tmp50, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/3o/c3o5wj4dig55eg45trl2qmpvlc2y7acbukxi6qqzxcp3s6zgfaak.py
# Topologically Sorted Source Nodes: [eye, repeat, rotation_matrix, setitem, mul_2, angles, cos_angles, getitem_4, getitem_5, mul_4, , _generalized_scatter_1, _generalized_scatter_3, _generalized_scatter_5, _generalized_scatter_7], Original ATen: [aten.eye, aten.unsqueeze, aten.expand, aten.clone, aten.select, aten.mul, aten.cos, aten.copy]
# Source node to ATen node mapping:
#    => select_int, select_scatter_default
#   _generalized_scatter_1 => select_scatter_default_1
#   _generalized_scatter_3 => select_scatter_default_3
#   _generalized_scatter_5 => select_scatter_default_5
#   _generalized_scatter_7 => select_scatter_default_7
#   angles => mul_3
#   cos_angles => cos
#   eye => convert_element_type_1, eq, iota, iota_1, unsqueeze_5
#   getitem_4 => select
#   getitem_5 => select_1
#   mul_2 => mul_2
#   mul_4 => mul_4
#   repeat => expand, unsqueeze_6
#   rotation_matrix => clone
#   setitem => copy, select_2, select_3
# Graph fragment:
#   %select_scatter_default_6 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=select_scatter_default_6]
#   %select_scatter_default_4 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=select_scatter_default_4]
#   %select_scatter_default_2 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=select_scatter_default_2]
#   %inductor_random_default_1 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=inductor_random_default_1]
#   %iota : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_5 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, -1), kwargs = {})
#   %iota_1 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_5, %iota_1), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq, torch.float32), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[1, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%convert_element_type_1, 0), kwargs = {})
#   %expand : Tensor "f32[48, 3, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_6, [48, -1, -1]), kwargs = {})
#   %clone : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {})
#   %select_2 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%clone, 1, 0), kwargs = {})
#   %select_3 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_2, 1, 0), kwargs = {})
#   %mul_2 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%inductor_random_default_1, 2), kwargs = {})
#   %mul_3 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, 3.141592653589793), kwargs = {})
#   %cos : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.cos.default](args = (%mul_3,), kwargs = {})
#   %select : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 0), kwargs = {})
#   %select_1 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 1), kwargs = {})
#   %mul_4 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select, %select_1), kwargs = {})
#   %copy : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_3, %mul_4), kwargs = {})
#   %select_int : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%clone, 1, 0), kwargs = {})
#   %select_scatter_default : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int, %copy, 1, 0), kwargs = {})
#   %select_scatter_default_1 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%clone, %select_scatter_default, 1, 0), kwargs = {})
#   %select_scatter_default_3 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_1, %select_scatter_default_2, 1, 0), kwargs = {})
#   %select_scatter_default_5 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_3, %select_scatter_default_4, 1, 0), kwargs = {})
#   %select_scatter_default_7 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_5, %select_scatter_default_6, 1, 1), kwargs = {})
#   return %select_scatter_default_7
triton_poi_fused_clone_copy_cos_expand_eye_mul_select_unsqueeze_5 = async_compile.triton('triton_poi_fused_clone_copy_cos_expand_eye_mul_select_unsqueeze_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clone_copy_cos_expand_eye_mul_select_unsqueeze_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5184}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_copy_cos_expand_eye_mul_select_unsqueeze_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 432
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x2 = xindex // 9
    x4 = xindex
    tmp3 = tl.load(in_ptr0 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr1 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (3*x2), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr3 + (1 + 3*x2), xmask, eviction_policy='evict_last')
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp4 = tl.full([1], 0, tl.int32)
    tmp5 = tmp0 == tmp4
    tmp8 = x0
    tmp9 = tmp8 == tmp4
    tmp11 = 2.0
    tmp12 = tmp10 * tmp11
    tmp13 = 3.141592653589793
    tmp14 = tmp12 * tmp13
    tmp15 = tl_math.cos(tmp14)
    tmp17 = tmp16 * tmp11
    tmp18 = tmp17 * tmp13
    tmp19 = tl_math.cos(tmp18)
    tmp20 = tmp15 * tmp19
    tmp21 = tl.full([1], 0, tl.uint8)
    tmp22 = tmp8.to(tl.int16).to(tl.uint8)
    tmp23 = tmp21 == tmp22
    tmp24 = tmp23.to(tl.float32)
    tmp25 = tl.where(tmp9, tmp20, tmp24)
    tmp26 = tmp0.to(tl.int16).to(tl.uint8)
    tmp27 = tmp26 == tmp22
    tmp28 = tmp27.to(tl.float32)
    tmp29 = tl.where(tmp5, tmp25, tmp28)
    tmp30 = tl.where(tmp5, tmp7, tmp29)
    tmp31 = tl.where(tmp5, tmp6, tmp30)
    tmp32 = tl.where(tmp2, tmp3, tmp31)
    tl.store(out_ptr0 + (x4), tmp32, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/tt/cttzgoxiz2fnthjcsj4td6ignry7epg5upjpqylhkisyyuhcjvlm.py
# Topologically Sorted Source Nodes: [mul_2, angles, cos_angles, sin_angles, setitem_4, getitem_18, getitem_19, mul_12, getitem_20, mul_13, getitem_21, getitem_22, mul_14, add_1, , _generalized_scatter_9], Original ATen: [aten.mul, aten.cos, aten.sin, aten.select, aten.add, aten.copy]
# Source node to ATen node mapping:
#    => select_int_4, select_scatter_default_8
#   _generalized_scatter_9 => select_scatter_default_9
#   add_1 => add_1
#   angles => mul_3
#   cos_angles => cos
#   getitem_18 => select_43
#   getitem_19 => select_44
#   getitem_20 => select_45
#   getitem_21 => select_46
#   getitem_22 => select_47
#   mul_12 => mul_12
#   mul_13 => mul_13
#   mul_14 => mul_14
#   mul_2 => mul_2
#   setitem_4 => copy_4, select_51, select_52
#   sin_angles => sin
# Graph fragment:
#   %inductor_random_default_1 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=inductor_random_default_1]
#   %select_scatter_default_7 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=select_scatter_default_7]
#   %mul_2 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%inductor_random_default_1, 2), kwargs = {})
#   %mul_3 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, 3.141592653589793), kwargs = {})
#   %cos : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.cos.default](args = (%mul_3,), kwargs = {})
#   %sin : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=15] = call_function[target=torch.ops.aten.sin.default](args = (%mul_3,), kwargs = {})
#   %select_51 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_7, 1, 1), kwargs = {})
#   %select_52 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_51, 1, 1), kwargs = {})
#   %select_43 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 0), kwargs = {})
#   %select_44 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 1), kwargs = {})
#   %mul_12 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_43, %select_44), kwargs = {})
#   %select_45 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 2), kwargs = {})
#   %mul_13 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %select_45), kwargs = {})
#   %select_46 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 0), kwargs = {})
#   %select_47 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 2), kwargs = {})
#   %mul_14 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_46, %select_47), kwargs = {})
#   %add_1 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %mul_14), kwargs = {})
#   %copy_4 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_52, %add_1), kwargs = {})
#   %select_int_4 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_7, 1, 1), kwargs = {})
#   %select_scatter_default_8 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int_4, %copy_4, 1, 1), kwargs = {})
#   %select_scatter_default_9 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_7, %select_scatter_default_8, 1, 1), kwargs = {})
#   return %select_scatter_default_9
triton_poi_fused_add_copy_cos_mul_select_sin_6 = async_compile.triton('triton_poi_fused_add_copy_cos_mul_select_sin_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_copy_cos_mul_select_sin_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5760}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_copy_cos_mul_select_sin_6(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 432
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x2 = xindex // 9
    x4 = xindex
    tmp5 = tl.load(in_ptr0 + (3*x2), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (1 + 3*x2), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr0 + (2 + 3*x2), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (3 + x0 + 9*x2), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr1 + (x4), xmask)
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp3 = x0
    tmp4 = tmp3 == tmp1
    tmp6 = 2.0
    tmp7 = tmp5 * tmp6
    tmp8 = 3.141592653589793
    tmp9 = tmp7 * tmp8
    tmp10 = tl_math.sin(tmp9)
    tmp12 = tmp11 * tmp6
    tmp13 = tmp12 * tmp8
    tmp14 = tl_math.sin(tmp13)
    tmp15 = tmp10 * tmp14
    tmp17 = tmp16 * tmp6
    tmp18 = tmp17 * tmp8
    tmp19 = tl_math.sin(tmp18)
    tmp20 = tmp15 * tmp19
    tmp21 = tl_math.cos(tmp9)
    tmp22 = tl_math.cos(tmp18)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp26 = tl.where(tmp4, tmp24, tmp25)
    tmp28 = tl.where(tmp2, tmp26, tmp27)
    tl.store(out_ptr0 + (x4), tmp28, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/vd/cvdg7turtpvoxq5kgdsfzzfmpbyfz2px2ceoqcazevqbwcs6c2ok.py
# Topologically Sorted Source Nodes: [mul_2, angles, cos_angles, sin_angles, setitem_5, getitem_23, getitem_24, mul_15, getitem_25, mul_16, getitem_26, getitem_27, mul_17, sub_2, , _generalized_scatter_11], Original ATen: [aten.mul, aten.cos, aten.sin, aten.select, aten.sub, aten.copy]
# Source node to ATen node mapping:
#    => select_int_5, select_scatter_default_10
#   _generalized_scatter_11 => select_scatter_default_11
#   angles => mul_3
#   cos_angles => cos
#   getitem_23 => select_56
#   getitem_24 => select_57
#   getitem_25 => select_58
#   getitem_26 => select_59
#   getitem_27 => select_60
#   mul_15 => mul_15
#   mul_16 => mul_16
#   mul_17 => mul_17
#   mul_2 => mul_2
#   setitem_5 => copy_5, select_64, select_65
#   sin_angles => sin
#   sub_2 => sub_2
# Graph fragment:
#   %inductor_random_default_1 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=inductor_random_default_1]
#   %select_scatter_default_9 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=select_scatter_default_9]
#   %mul_2 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%inductor_random_default_1, 2), kwargs = {})
#   %mul_3 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, 3.141592653589793), kwargs = {})
#   %cos : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.cos.default](args = (%mul_3,), kwargs = {})
#   %sin : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=15] = call_function[target=torch.ops.aten.sin.default](args = (%mul_3,), kwargs = {})
#   %select_64 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_9, 1, 1), kwargs = {})
#   %select_65 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_64, 1, 2), kwargs = {})
#   %select_56 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 0), kwargs = {})
#   %select_57 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 1), kwargs = {})
#   %mul_15 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_56, %select_57), kwargs = {})
#   %select_58 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 2), kwargs = {})
#   %mul_16 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_15, %select_58), kwargs = {})
#   %select_59 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 0), kwargs = {})
#   %select_60 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 2), kwargs = {})
#   %mul_17 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_59, %select_60), kwargs = {})
#   %sub_2 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_16, %mul_17), kwargs = {})
#   %copy_5 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_65, %sub_2), kwargs = {})
#   %select_int_5 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_9, 1, 1), kwargs = {})
#   %select_scatter_default_10 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int_5, %copy_5, 1, 2), kwargs = {})
#   %select_scatter_default_11 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_9, %select_scatter_default_10, 1, 1), kwargs = {})
#   return %select_scatter_default_11
triton_poi_fused_copy_cos_mul_select_sin_sub_7 = async_compile.triton('triton_poi_fused_copy_cos_mul_select_sin_sub_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_copy_cos_mul_select_sin_sub_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5760}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_copy_cos_mul_select_sin_sub_7(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 432
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x2 = xindex // 9
    x4 = xindex
    tmp6 = tl.load(in_ptr0 + (3*x2), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr0 + (1 + 3*x2), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr0 + (2 + 3*x2), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr1 + (3 + x0 + 9*x2), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr1 + (x4), xmask)
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp3 = x0
    tmp4 = tl.full([1], 2, tl.int32)
    tmp5 = tmp3 == tmp4
    tmp7 = 2.0
    tmp8 = tmp6 * tmp7
    tmp9 = 3.141592653589793
    tmp10 = tmp8 * tmp9
    tmp11 = tl_math.sin(tmp10)
    tmp13 = tmp12 * tmp7
    tmp14 = tmp13 * tmp9
    tmp15 = tl_math.sin(tmp14)
    tmp16 = tmp11 * tmp15
    tmp18 = tmp17 * tmp7
    tmp19 = tmp18 * tmp9
    tmp20 = tl_math.cos(tmp19)
    tmp21 = tmp16 * tmp20
    tmp22 = tl_math.cos(tmp10)
    tmp23 = tl_math.sin(tmp19)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 - tmp24
    tmp27 = tl.where(tmp5, tmp25, tmp26)
    tmp29 = tl.where(tmp2, tmp27, tmp28)
    tl.store(out_ptr0 + (x4), tmp29, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/mi/cmiszvzhwkslk76ios4hpfu2wzdbzmfiuub57zuxzvjrwtpvyiho.py
# Topologically Sorted Source Nodes: [mul_2, angles, cos_angles, sin_angles, setitem_6, getitem_28, neg, , _generalized_scatter_13, setitem_7, getitem_29, getitem_30, mul_18, _generalized_scatter_15, setitem_8, getitem_31, getitem_32, mul_19, _generalized_scatter_17], Original ATen: [aten.mul, aten.cos, aten.sin, aten.select, aten.neg, aten.copy]
# Source node to ATen node mapping:
#    => select_int_6, select_int_7, select_int_8, select_scatter_default_12, select_scatter_default_14, select_scatter_default_16
#   _generalized_scatter_13 => select_scatter_default_13
#   _generalized_scatter_15 => select_scatter_default_15
#   _generalized_scatter_17 => select_scatter_default_17
#   angles => mul_3
#   cos_angles => cos
#   getitem_28 => select_69
#   getitem_29 => select_78
#   getitem_30 => select_79
#   getitem_31 => select_88
#   getitem_32 => select_89
#   mul_18 => mul_18
#   mul_19 => mul_19
#   mul_2 => mul_2
#   neg => neg
#   setitem_6 => copy_6, select_73, select_74
#   setitem_7 => copy_7, select_83, select_84
#   setitem_8 => copy_8, select_93, select_94
#   sin_angles => sin
# Graph fragment:
#   %inductor_random_default_1 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=inductor_random_default_1]
#   %select_scatter_default_11 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=select_scatter_default_11]
#   %mul_2 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%inductor_random_default_1, 2), kwargs = {})
#   %mul_3 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, 3.141592653589793), kwargs = {})
#   %cos : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=14] = call_function[target=torch.ops.aten.cos.default](args = (%mul_3,), kwargs = {})
#   %sin : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=15] = call_function[target=torch.ops.aten.sin.default](args = (%mul_3,), kwargs = {})
#   %select_73 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_11, 1, 2), kwargs = {})
#   %select_74 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_73, 1, 0), kwargs = {})
#   %select_69 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 1), kwargs = {})
#   %neg : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_69,), kwargs = {})
#   %copy_6 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_74, %neg), kwargs = {})
#   %select_int_6 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_11, 1, 2), kwargs = {})
#   %select_scatter_default_12 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int_6, %copy_6, 1, 0), kwargs = {})
#   %select_scatter_default_13 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_11, %select_scatter_default_12, 1, 2), kwargs = {})
#   %select_83 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_13, 1, 2), kwargs = {})
#   %select_84 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_83, 1, 1), kwargs = {})
#   %select_78 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 1), kwargs = {})
#   %select_79 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%sin, 1, 2), kwargs = {})
#   %mul_18 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_78, %select_79), kwargs = {})
#   %copy_7 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_84, %mul_18), kwargs = {})
#   %select_int_7 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_13, 1, 2), kwargs = {})
#   %select_scatter_default_14 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int_7, %copy_7, 1, 1), kwargs = {})
#   %select_scatter_default_15 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_13, %select_scatter_default_14, 1, 2), kwargs = {})
#   %select_93 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_15, 1, 2), kwargs = {})
#   %select_94 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_93, 1, 2), kwargs = {})
#   %select_88 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 1), kwargs = {})
#   %select_89 : Tensor "f32[48][3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%cos, 1, 2), kwargs = {})
#   %mul_19 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_88, %select_89), kwargs = {})
#   %copy_8 : Tensor "f32[48][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_94, %mul_19), kwargs = {})
#   %select_int_8 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_scatter_default_15, 1, 2), kwargs = {})
#   %select_scatter_default_16 : Tensor "f32[48, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int_8, %copy_8, 1, 2), kwargs = {})
#   %select_scatter_default_17 : Tensor "f32[48, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_scatter_default_15, %select_scatter_default_16, 1, 2), kwargs = {})
#   return %select_scatter_default_17
triton_poi_fused_copy_cos_mul_neg_select_sin_8 = async_compile.triton('triton_poi_fused_copy_cos_mul_neg_select_sin_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_copy_cos_mul_neg_select_sin_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5760}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_copy_cos_mul_neg_select_sin_8(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 432
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 3)
    x0 = (xindex % 3)
    x2 = xindex // 9
    x4 = xindex
    tmp5 = tl.load(in_ptr0 + (1 + 3*x2), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (2 + 3*x2), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (6 + x0 + 9*x2), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr1 + (x4), xmask)
    tmp0 = x1
    tmp1 = tl.full([1], 2, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp3 = x0
    tmp4 = tmp3 == tmp1
    tmp6 = 2.0
    tmp7 = tmp5 * tmp6
    tmp8 = 3.141592653589793
    tmp9 = tmp7 * tmp8
    tmp10 = tl_math.cos(tmp9)
    tmp12 = tmp11 * tmp6
    tmp13 = tmp12 * tmp8
    tmp14 = tl_math.cos(tmp13)
    tmp15 = tmp10 * tmp14
    tmp16 = tmp1 == tmp1
    tmp17 = tl.full([1], 1, tl.int32)
    tmp18 = tmp3 == tmp17
    tmp19 = tl_math.sin(tmp13)
    tmp20 = tmp10 * tmp19
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = tmp3 == tmp21
    tmp23 = tl_math.sin(tmp9)
    tmp24 = -tmp23
    tmp26 = tl.where(tmp22, tmp24, tmp25)
    tmp27 = tl.where(tmp16, tmp26, tmp25)
    tmp28 = tl.where(tmp18, tmp20, tmp27)
    tmp29 = tl.where(tmp16, tmp28, tmp27)
    tmp30 = tl.where(tmp4, tmp15, tmp29)
    tmp32 = tl.where(tmp2, tmp26, tmp31)
    tmp33 = tl.where(tmp2, tmp28, tmp32)
    tmp34 = tl.where(tmp2, tmp30, tmp33)
    tl.store(out_ptr0 + (x4), tmp34, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/ob/cobg3ygxbbtlvrsncz6t764cnuiqmtgrtly57uct6h2gm63amj5d.py
# Topologically Sorted Source Nodes: [getitem_1, getitem_2, clamp, coords_mean, sub, getitem_3, centered_coords], Original ATen: [aten.unsqueeze, aten.clamp, aten.div, aten.sub, aten.mul]
# Source node to ATen node mapping:
#   centered_coords => mul_1
#   clamp => clamp_min
#   coords_mean => div
#   getitem_1 => unsqueeze_1
#   getitem_2 => unsqueeze_2, unsqueeze_3
#   getitem_3 => unsqueeze_4
#   sub => sub
# Graph fragment:
#   %arg0_1 : Tensor "f32[48, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %sum_1 : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %sum_2 : Tensor "f32[1][1]cuda:0" = PlaceHolder[target=sum_2]
#   %arg1_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %unsqueeze_1 : Tensor "f32[48, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_1, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_2, 1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 2), kwargs = {})
#   %clamp_min : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_3, 1.0), kwargs = {})
#   %div : Tensor "f32[48, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_1, %clamp_min), kwargs = {})
#   %sub : Tensor "f32[48, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %div), kwargs = {})
#   %unsqueeze_4 : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul_1 : Tensor "f32[48, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_4), kwargs = {})
#   return %mul_1
triton_poi_fused_clamp_div_mul_sub_unsqueeze_9 = async_compile.triton('triton_poi_fused_clamp_div_mul_sub_unsqueeze_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*i1', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clamp_div_mul_sub_unsqueeze_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5419584}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_div_mul_sub_unsqueeze_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 451584
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 3)
    x2 = xindex // 9408
    x1 = ((xindex // 3) % 3136)
    tmp0 = tl.load(in_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr1 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp8 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp4 = 1.0
    tmp5 = triton_helpers.maximum(tmp3, tmp4)
    tmp6 = (tmp1 / tmp5)
    tmp7 = tmp0 - tmp6
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tmp7 * tmp9
    tl.store(out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/j4/cj4owggyqrb36dudxpu3ttbsom26fawk77ts35wmuqddw6zqp22f.py
# Topologically Sorted Source Nodes: [, inductor_random], Original ATen: [aten.randn]
# Source node to ATen node mapping:
#    => inductor_lookup_seed_default_1
#   inductor_random => inductor_random_default
# Graph fragment:
#   %inductor_seeds_default : Tensor "i64[2][1]cuda:0" = PlaceHolder[target=inductor_seeds_default]
#   %inductor_lookup_seed_default_1 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 1), kwargs = {})
#   %inductor_random_default : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([48, 3], %inductor_lookup_seed_default_1, randn), kwargs = {})
#   return %inductor_random_default
triton_poi_fused_randn_10 = async_compile.triton('triton_poi_fused_randn_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*fp32', 'load_seed_offset': 'constexpr', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'load_seed_offset': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_randn_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1152}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_randn_10(in_ptr0, out_ptr0, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = x0
    tmp2 = tl.randn(tmp0, (tmp1).to(tl.uint32))
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/ej/cejjaxthufdwfyo2jzbxhh3nlv2264yyy5cdybdo2gpv6l6y2qkc.py
# Topologically Sorted Source Nodes: [einsum, translation_vector, translation_vector_1, augmented_coords], Original ATen: [aten.view, aten.permute, aten.mul, aten.add]
# Source node to ATen node mapping:
#   augmented_coords => add_2
#   einsum => permute_10, view_4, view_5
#   translation_vector => mul_20
#   translation_vector_1 => view
# Graph fragment:
#   %bmm : Tensor "f32[48, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=bmm]
#   %inductor_random_default : Tensor "f32[48, 3][3, 1]cuda:0" = PlaceHolder[target=inductor_random_default]
#   %view_4 : Tensor "f32[48, 3136, 1, 3][9408, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [48, 3136, 1, 3]), kwargs = {})
#   %permute_10 : Tensor "f32[48, 3136, 3, 1][9408, 3, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_4, [0, 1, 3, 2]), kwargs = {})
#   %view_5 : Tensor "f32[48, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_10, [48, 3136, 3]), kwargs = {})
#   %mul_20 : Tensor "f32[48, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%inductor_random_default, 1.0), kwargs = {})
#   %view : Tensor "f32[48, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_20, [48, 1, 3]), kwargs = {})
#   %add_2 : Tensor "f32[48, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_5, %view), kwargs = {})
#   return %add_2
triton_poi_fused_add_mul_permute_view_11 = async_compile.triton('triton_poi_fused_add_mul_permute_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_permute_view_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5419584}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_permute_view_11(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 451584
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 3)
    x2 = xindex // 9408
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr0 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp2 = 1.0
    tmp3 = tmp1 * tmp2
    tmp4 = tmp0 + tmp3
    tl.store(in_out_ptr0 + (x3), tmp4, xmask)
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
        arg0_1, arg1_1 = args
        args.clear()
        assert_size_stride(arg0_1, (48, 3136, 3), (9408, 3, 1))
        assert_size_stride(arg1_1, (1, 3136), (3136, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((48, 3, 25), (75, 1, 3), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, mul, num], Original ATen: [aten.unsqueeze, aten.mul, aten.permute, aten.sum]
            # [Provenance debug handles] triton_red_fused_mul_permute_sum_unsqueeze_0:1
            stream0 = get_raw_stream(0)
            triton_red_fused_mul_permute_sum_unsqueeze_0.run(arg0_1, arg1_1, buf0, 3600, 126, stream=stream0)
            buf1 = empty_strided_cuda((48, 3), (3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, mul, num], Original ATen: [aten.unsqueeze, aten.mul, aten.permute, aten.sum]
            # [Provenance debug handles] triton_per_fused_mul_permute_sum_unsqueeze_1:2
            stream0 = get_raw_stream(0)
            triton_per_fused_mul_permute_sum_unsqueeze_1.run(buf0, buf1, 144, 25, stream=stream0)
            del buf0
            buf2 = empty_strided_cuda((1, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [float_1, den], Original ATen: [aten._to_copy, aten.sum]
            # [Provenance debug handles] triton_red_fused__to_copy_sum_2:3
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_sum_2.run(arg1_1, buf2, 1, 3136, stream=stream0)
            buf3 = empty_strided_cuda((2, ), (1, ), torch.int64)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] aten.randint.low_out:4
            aten.randint.low_out(-9223372036854775808, 9223372036854775807, [2], out=buf3)
            buf4 = empty_strided_cuda((48, 3), (3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [, inductor_random], Original ATen: [aten.rand]
            # [Provenance debug handles] triton_poi_fused_rand_3:5
            stream0 = get_raw_stream(0)
            triton_poi_fused_rand_3.run(buf3, buf4, 0, 144, stream=stream0)
            buf5 = empty_strided_cuda((48, 3), (3, 1), torch.float32)
            buf6 = empty_strided_cuda((48, 3), (3, 1), torch.float32)
            buf7 = empty_strided_cuda((48, 3), (3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [eye, repeat, rotation_matrix, setitem, mul_2, angles, cos_angles, getitem_4, getitem_5, mul_4, , _generalized_scatter_1, setitem_1, getitem_6, sin_angles, getitem_7, mul_5, getitem_8, mul_6, getitem_9, getitem_10, mul_7, sub_1, _generalized_scatter_3, setitem_2, getitem_11, getitem_12, mul_8, getitem_13, mul_9, getitem_14, getitem_15, mul_10, add, _generalized_scatter_5, setitem_3, getitem_16, getitem_17, mul_11], Original ATen: [aten.eye, aten.unsqueeze, aten.expand, aten.clone, aten.select, aten.mul, aten.cos, aten.copy, aten.sin, aten.sub, aten.add]
            # [Provenance debug handles] triton_poi_fused_add_clone_copy_cos_expand_eye_mul_select_sin_sub_unsqueeze_4:6
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_clone_copy_cos_expand_eye_mul_select_sin_sub_unsqueeze_4.run(buf4, buf5, buf6, buf7, 144, stream=stream0)
            buf8 = empty_strided_cuda((48, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [eye, repeat, rotation_matrix, setitem, mul_2, angles, cos_angles, getitem_4, getitem_5, mul_4, , _generalized_scatter_1, _generalized_scatter_3, _generalized_scatter_5, _generalized_scatter_7], Original ATen: [aten.eye, aten.unsqueeze, aten.expand, aten.clone, aten.select, aten.mul, aten.cos, aten.copy]
            # [Provenance debug handles] triton_poi_fused_clone_copy_cos_expand_eye_mul_select_unsqueeze_5:7
            stream0 = get_raw_stream(0)
            triton_poi_fused_clone_copy_cos_expand_eye_mul_select_unsqueeze_5.run(buf7, buf6, buf5, buf4, buf8, 432, stream=stream0)
            del buf5
            del buf6
            del buf7
            buf9 = empty_strided_cuda((48, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_2, angles, cos_angles, sin_angles, setitem_4, getitem_18, getitem_19, mul_12, getitem_20, mul_13, getitem_21, getitem_22, mul_14, add_1, , _generalized_scatter_9], Original ATen: [aten.mul, aten.cos, aten.sin, aten.select, aten.add, aten.copy]
            # [Provenance debug handles] triton_poi_fused_add_copy_cos_mul_select_sin_6:8
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy_cos_mul_select_sin_6.run(buf4, buf8, buf9, 432, stream=stream0)
            buf10 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [mul_2, angles, cos_angles, sin_angles, setitem_5, getitem_23, getitem_24, mul_15, getitem_25, mul_16, getitem_26, getitem_27, mul_17, sub_2, , _generalized_scatter_11], Original ATen: [aten.mul, aten.cos, aten.sin, aten.select, aten.sub, aten.copy]
            # [Provenance debug handles] triton_poi_fused_copy_cos_mul_select_sin_sub_7:9
            stream0 = get_raw_stream(0)
            triton_poi_fused_copy_cos_mul_select_sin_sub_7.run(buf4, buf9, buf10, 432, stream=stream0)
            buf11 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [mul_2, angles, cos_angles, sin_angles, setitem_6, getitem_28, neg, , _generalized_scatter_13, setitem_7, getitem_29, getitem_30, mul_18, _generalized_scatter_15, setitem_8, getitem_31, getitem_32, mul_19, _generalized_scatter_17], Original ATen: [aten.mul, aten.cos, aten.sin, aten.select, aten.neg, aten.copy]
            # [Provenance debug handles] triton_poi_fused_copy_cos_mul_neg_select_sin_8:10
            stream0 = get_raw_stream(0)
            triton_poi_fused_copy_cos_mul_neg_select_sin_8.run(buf4, buf10, buf11, 432, stream=stream0)
            del buf10
            del buf4
            buf12 = empty_strided_cuda((48, 3136, 3), (9408, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_1, getitem_2, clamp, coords_mean, sub, getitem_3, centered_coords], Original ATen: [aten.unsqueeze, aten.clamp, aten.div, aten.sub, aten.mul]
            # [Provenance debug handles] triton_poi_fused_clamp_div_mul_sub_unsqueeze_9:11
            stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_div_mul_sub_unsqueeze_9.run(arg0_1, buf1, buf2, arg1_1, buf12, 451584, stream=stream0)
            del arg0_1
            del arg1_1
            del buf1
            del buf2
            buf13 = empty_strided_cuda((48, 3136, 3), (9408, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_1, getitem_2, clamp, coords_mean, sub, getitem_3, centered_coords, einsum], Original ATen: [aten.unsqueeze, aten.clamp, aten.div, aten.sub, aten.mul, aten.view, aten.permute, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:12
            extern_kernels.bmm(buf12, reinterpret_tensor(buf11, (48, 3, 3), (9, 1, 3), 0), out=buf13)
            del buf11
            del buf12
            buf14 = empty_strided_cuda((48, 3), (3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [, inductor_random], Original ATen: [aten.randn]
            # [Provenance debug handles] triton_poi_fused_randn_10:13
            stream0 = get_raw_stream(0)
            triton_poi_fused_randn_10.run(buf3, buf14, 1, 144, stream=stream0)
            del buf3
            buf15 = buf13; del buf13  # reuse
            # Topologically Sorted Source Nodes: [einsum, translation_vector, translation_vector_1, augmented_coords], Original ATen: [aten.view, aten.permute, aten.mul, aten.add]
            # [Provenance debug handles] triton_poi_fused_add_mul_permute_view_11:14
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_permute_view_11.run(buf15, buf14, 451584, stream=stream0)
            del buf14
        return (buf15, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((48, 3136, 3), (9408, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 3136), (3136, 1), device='cuda:0', dtype=torch.bool)
    fn = lambda: call([arg0_1, arg1_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
