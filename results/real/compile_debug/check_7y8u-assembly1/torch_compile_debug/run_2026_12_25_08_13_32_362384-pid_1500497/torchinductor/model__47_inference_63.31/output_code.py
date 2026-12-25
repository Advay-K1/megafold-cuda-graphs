# AOT ID: ['47_inference']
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


# kernel path: /tmp/mf_real_inductor_3855572/67/c674d7jropa4x7ejykmitg3godv6e7ylnj6xodgi2xn3rjnw25dj.py
# Topologically Sorted Source Nodes: [aug_atom_pos, getitem, mul, num], Original ATen: [aten.unsqueeze, aten.expand, aten.view, aten.mul, aten.permute, aten.sum]
# Source node to ATen node mapping:
#   aug_atom_pos => expand, unsqueeze, view
#   getitem => unsqueeze_1
#   mul => mul
#   num => permute, sum_1
# Graph fragment:
#   %arg0_1 : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %unsqueeze : Tensor "f32[1, 1, 3136, 3][9408, 9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg0_1, 1), kwargs = {})
#   %expand : Tensor "f32[1, 49, 3136, 3][9408, 0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, 49, -1, -1]), kwargs = {})
#   %view : Tensor "f32[49, 3136, 3][0, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%expand, [49, 3136, 3]), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view, %unsqueeze_1), kwargs = {})
#   %permute : Tensor "f32[49, 3, 3136][9408, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul, [0, 2, 1]), kwargs = {})
#   %sum_1 : Tensor "f32[49, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%permute, [2]), kwargs = {})
#   return %sum_1
triton_red_fused_expand_mul_permute_sum_unsqueeze_view_0 = async_compile.triton('triton_red_fused_expand_mul_permute_sum_unsqueeze_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 256, 'r0_': 4096},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i1', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_expand_mul_permute_sum_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 38808, 'r0_': 3136}}
)
@triton.jit
def triton_red_fused_expand_mul_permute_sum_unsqueeze_view_0(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 147
    r0_numel = 3136
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 3)
    _tmp5 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 3*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.int1)
        tmp2 = tmp1.to(tl.float32)
        tmp3 = tmp0 * tmp2
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp6 = _tmp5 + tmp4
        _tmp5 = tl.where(r0_mask & xmask, tmp6, _tmp5)
    tmp5 = tl.sum(_tmp5, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp5, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/yq/cyq54m5hufbmzbgxbfhvknnhsdywfugbmrdtlr4rtsuomj472mnd.py
# Topologically Sorted Source Nodes: [float_1, den], Original ATen: [aten._to_copy, aten.sum]
# Source node to ATen node mapping:
#   den => sum_2
#   float_1 => convert_element_type
# Graph fragment:
#   %arg1_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convert_element_type : Tensor "f32[1, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float32), kwargs = {})
#   %sum_2 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type, [1]), kwargs = {})
#   return %sum_2
triton_red_fused__to_copy_sum_1 = async_compile.triton('triton_red_fused__to_copy_sum_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_sum_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 3136}}
)
@triton.jit
def triton_red_fused__to_copy_sum_1(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /tmp/mf_real_inductor_3855572/wc/cwcy46tsykbqod3sbe3wcgpdtlfmcv2qub3vxuepedz5p2whggzh.py
# Topologically Sorted Source Nodes: [aug_atom_pos, getitem_1, getitem_2, clamp, aug_atom_pos_mean, sub, getitem_3, aug_atom_pos_1], Original ATen: [aten.unsqueeze, aten.expand, aten.view, aten.clamp, aten.div, aten.sub, aten.mul]
# Source node to ATen node mapping:
#   aug_atom_pos => expand, unsqueeze, view
#   aug_atom_pos_1 => mul_1
#   aug_atom_pos_mean => div
#   clamp => clamp_min
#   getitem_1 => unsqueeze_2
#   getitem_2 => unsqueeze_3, unsqueeze_4
#   getitem_3 => unsqueeze_5
#   sub => sub
# Graph fragment:
#   %arg0_1 : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %sum_1 : Tensor "f32[49, 3][3, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %sum_2 : Tensor "f32[1][1]cuda:0" = PlaceHolder[target=sum_2]
#   %arg1_1 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %unsqueeze : Tensor "f32[1, 1, 3136, 3][9408, 9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg0_1, 1), kwargs = {})
#   %expand : Tensor "f32[1, 49, 3136, 3][9408, 0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, 49, -1, -1]), kwargs = {})
#   %view : Tensor "f32[49, 3136, 3][0, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%expand, [49, 3136, 3]), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_1, 1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[1, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 2), kwargs = {})
#   %clamp_min : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_4, 1.0), kwargs = {})
#   %div : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_2, %clamp_min), kwargs = {})
#   %sub : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view, %div), kwargs = {})
#   %unsqueeze_5 : Tensor "b8[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 2), kwargs = {})
#   %mul_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_5), kwargs = {})
#   return %mul_1
triton_poi_fused_clamp_div_expand_mul_sub_unsqueeze_view_2 = async_compile.triton('triton_poi_fused_clamp_div_expand_mul_sub_unsqueeze_view_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clamp_div_expand_mul_sub_unsqueeze_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3726156}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clamp_div_expand_mul_sub_unsqueeze_view_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 460992
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = (xindex % 9408)
    x0 = (xindex % 3)
    x2 = xindex // 9408
    x1 = ((xindex // 3) % 3136)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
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
    tl.store(out_ptr0 + (x4), tmp10, xmask)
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
        assert_size_stride(arg0_1, (1, 3136, 3), (9408, 3, 1))
        assert_size_stride(arg1_1, (1, 3136), (3136, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((49, 3), (3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [aug_atom_pos, getitem, mul, num], Original ATen: [aten.unsqueeze, aten.expand, aten.view, aten.mul, aten.permute, aten.sum]
            # [Provenance debug handles] triton_red_fused_expand_mul_permute_sum_unsqueeze_view_0:1
            stream0 = get_raw_stream(0)
            triton_red_fused_expand_mul_permute_sum_unsqueeze_view_0.run(arg0_1, arg1_1, buf0, 147, 3136, stream=stream0)
            buf1 = empty_strided_cuda((1, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [float_1, den], Original ATen: [aten._to_copy, aten.sum]
            # [Provenance debug handles] triton_red_fused__to_copy_sum_1:2
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_sum_1.run(arg1_1, buf1, 1, 3136, stream=stream0)
            buf2 = empty_strided_cuda((49, 3136, 3), (9408, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [aug_atom_pos, getitem_1, getitem_2, clamp, aug_atom_pos_mean, sub, getitem_3, aug_atom_pos_1], Original ATen: [aten.unsqueeze, aten.expand, aten.view, aten.clamp, aten.div, aten.sub, aten.mul]
            # [Provenance debug handles] triton_poi_fused_clamp_div_expand_mul_sub_unsqueeze_view_2:3
            stream0 = get_raw_stream(0)
            triton_poi_fused_clamp_div_expand_mul_sub_unsqueeze_view_2.run(arg0_1, buf0, buf1, arg1_1, buf2, 460992, stream=stream0)
            del arg0_1
            del arg1_1
            del buf0
            del buf1
        return (reinterpret_tensor(buf2, (1, 3136, 3), (9408, 3, 1), 0), reinterpret_tensor(buf2, (48, 3136, 3), (9408, 3, 1), 9408), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((1, 3136, 3), (9408, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 3136), (3136, 1), device='cuda:0', dtype=torch.bool)
    fn = lambda: call([arg0_1, arg1_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
