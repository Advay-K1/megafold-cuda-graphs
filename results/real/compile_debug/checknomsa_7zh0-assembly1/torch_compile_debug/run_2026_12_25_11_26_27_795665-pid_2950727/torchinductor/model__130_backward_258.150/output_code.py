# AOT ID: ['130_backward']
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


# kernel path: /tmp/mf_real_inductor_3857048/pj/cpjdbr4xlytl3jfaxqnnjtk36a5jarfpcu3uppk2nit7b4vit7sq.py
# Topologically Sorted Source Nodes: [full_2], Original ATen: [aten.embedding_dense_backward]
# Source node to ATen node mapping:
#   full_2 => full_default_3
# Graph fragment:
#   %full_default_3 : Tensor "f32[16, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %index_put
triton_poi_fused_embedding_dense_backward_0 = async_compile.triton('triton_poi_fused_embedding_dense_backward_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_embedding_dense_backward_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 16384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_embedding_dense_backward_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/cy/ccyroicm2xiho77xxekbjxo65r6ag7tob2gxitbhuo5ddwu4nccn.py
# Topologically Sorted Source Nodes: [eq, unsqueeze_5, scalar_tensor, where, full_2, index_put, sum_4, squeeze, squeeze_1, cat_2], Original ATen: [aten.embedding_dense_backward, aten.sum, aten.squeeze, aten.cat]
# Source node to ATen node mapping:
#   cat_2 => cat_2
#   eq => eq
#   full_2 => full_default_3
#   index_put => index_put
#   scalar_tensor => full_default_2
#   squeeze => squeeze
#   squeeze_1 => squeeze_1
#   sum_4 => sum_4
#   unsqueeze_5 => unsqueeze_5
#   where => where
# Graph fragment:
#   %argmax : Tensor "i64[1, 384, 384][147456, 384, 1]cuda:0" = PlaceHolder[target=argmax]
#   %tangents_1 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %index_put : Tensor "f32[16, 128][128, 1]cuda:0" = PlaceHolder[target=index_put]
#   %sum_4 : Tensor "f32[1, 1, 384, 128][49152, 49152, 128, 1]cuda:0" = PlaceHolder[target=sum_4]
#   %eq : Tensor "b8[1, 384, 384][147456, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%argmax, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "b8[1, 384, 384, 1][147456, 384, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%eq, -1), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%unsqueeze_5, %full_default_2, %tangents_1), kwargs = {})
#   %full_default_3 : Tensor "f32[16, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %index_put : Tensor "f32[16, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index_put_.default](args = (%full_default_3, [%argmax], %where, True), kwargs = {})
#   %sum_4 : Tensor "f32[1, 1, 384, 128][49152, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [1], True), kwargs = {})
#   %squeeze : Tensor "f32[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_4, 1), kwargs = {})
#   %squeeze_1 : Tensor "f32[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_3, 2), kwargs = {})
#   %cat_2 : Tensor "f32[1, 384, 256][98304, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%squeeze_1, %squeeze], 2), kwargs = {})
#   return %buf1,%sum_4,%buf5
triton_red_fused_cat_embedding_dense_backward_squeeze_sum_1 = async_compile.triton('triton_red_fused_cat_embedding_dense_backward_squeeze_sum_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 65536, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_cat_embedding_dense_backward_squeeze_sum_1', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 2, 'num_store': 2, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_cat_embedding_dense_backward_squeeze_sum_1(in_ptr0, in_ptr1, out_ptr0, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 49152
    r0_numel = 384
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 128
    x3 = xindex
    x0 = (xindex % 128)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x1 + 384*r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp8 = tl.load(in_ptr1 + (x3 + 49152*r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 16, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 16)) | ~(r0_mask), "index out of bounds: 0 <= tmp4 < 16")
        tmp6 = tl.full([1, 1], -1, tl.int64)
        tmp7 = tmp0 == tmp6
        tmp9 = 0.0
        tmp10 = tl.where(tmp7, tmp9, tmp8)
        tmp11 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask, tmp13, _tmp12)
        tl.atomic_add(out_ptr0 + (tl.broadcast_to(x0 + 128*tmp4, [XBLOCK, R0_BLOCK])), tmp10, r0_mask, sem='relaxed')
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr2 + (x0 + 256*x1), tmp12, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/2r/c2rzhvoijryct5m5pkx32kuxjs2dqc7ahf6inkwhpz3nayn2abrl.py
# Topologically Sorted Source Nodes: [sum_3, squeeze, squeeze_1, cat_2], Original ATen: [aten.sum, aten.squeeze, aten.cat]
# Source node to ATen node mapping:
#   cat_2 => cat_2
#   squeeze => squeeze
#   squeeze_1 => squeeze_1
#   sum_3 => sum_3
# Graph fragment:
#   %tangents_1 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %sum_3 : Tensor "f32[1, 384, 1, 128][49152, 128, 128, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %sum_3 : Tensor "f32[1, 384, 1, 128][49152, 128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%tangents_1, [2], True), kwargs = {})
#   %squeeze : Tensor "f32[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_4, 1), kwargs = {})
#   %squeeze_1 : Tensor "f32[1, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%sum_3, 2), kwargs = {})
#   %cat_2 : Tensor "f32[1, 384, 256][98304, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%squeeze_1, %squeeze], 2), kwargs = {})
#   return %sum_3,%buf4
triton_red_fused_cat_squeeze_sum_2 = async_compile.triton('triton_red_fused_cat_squeeze_sum_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 65536, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused_cat_squeeze_sum_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 75890688, 'r0_': 0}}
)
@triton.jit
def triton_red_fused_cat_squeeze_sum_2(in_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 49152
    r0_numel = 384
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 128)
    x1 = xindex // 128
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 128*r0_2 + 49152*x1), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tl.store(out_ptr1 + (x0 + 256*x1), tmp2, None)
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
        view, argmax, tangents_1 = args
        args.clear()
        assert_size_stride(view, (384, 417), (417, 1))
        assert_size_stride(argmax, (1, 384, 384), (147456, 384, 1))
        assert_size_stride(tangents_1, (1, 384, 384, 128), (18874368, 49152, 128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((16, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [full_2], Original ATen: [aten.embedding_dense_backward]
            # [Provenance debug handles] triton_poi_fused_embedding_dense_backward_0:30
            stream0 = get_raw_stream(0)
            triton_poi_fused_embedding_dense_backward_0.run(buf0, 2048, stream=stream0)
            buf6 = empty_strided_cuda((1, 384, 256), (98304, 256, 1), torch.float32)
            buf5 = reinterpret_tensor(buf6, (1, 384, 128), (98304, 256, 1), 128)  # alias
            # Topologically Sorted Source Nodes: [eq, unsqueeze_5, scalar_tensor, where, full_2, index_put, sum_4, squeeze, squeeze_1, cat_2], Original ATen: [aten.embedding_dense_backward, aten.sum, aten.squeeze, aten.cat]
            # [Provenance debug handles] triton_red_fused_cat_embedding_dense_backward_squeeze_sum_1:31
            stream0 = get_raw_stream(0)
            triton_red_fused_cat_embedding_dense_backward_squeeze_sum_1.run(argmax, tangents_1, buf0, buf5, 49152, 384, stream=stream0)
            del argmax
            buf4 = reinterpret_tensor(buf6, (1, 384, 128), (98304, 256, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [sum_3, squeeze, squeeze_1, cat_2], Original ATen: [aten.sum, aten.squeeze, aten.cat]
            # [Provenance debug handles] triton_red_fused_cat_squeeze_sum_2:32
            stream0 = get_raw_stream(0)
            triton_red_fused_cat_squeeze_sum_2.run(tangents_1, buf4, 49152, 384, stream=stream0)
            del buf4
            del buf5
            buf7 = empty_strided_cuda((256, 417), (417, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_8, permute_2, permute_4], Original ATen: [aten.view, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:33
            extern_kernels.mm(reinterpret_tensor(buf6, (256, 384), (1, 256), 0), view, out=buf7)
            del buf6
            del view
        return (buf7, None, tangents_1, None, None, None, buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    view = rand_strided((384, 417), (417, 1), device='cuda:0', dtype=torch.float32)
    argmax = rand_strided((1, 384, 384), (147456, 384, 1), device='cuda:0', dtype=torch.int64)
    tangents_1 = rand_strided((1, 384, 384, 128), (18874368, 49152, 128, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([view, argmax, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
