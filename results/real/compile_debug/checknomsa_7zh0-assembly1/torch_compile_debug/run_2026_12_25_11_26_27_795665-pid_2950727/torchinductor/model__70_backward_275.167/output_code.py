# AOT ID: ['70_backward']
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


# kernel path: /tmp/mf_real_inductor_3857048/7x/c7x2y2juxyhiv52ur5gxp4ladqks7rfevyudk5cabizyow67gbp2.py
# Topologically Sorted Source Nodes: [getitem_5, invert_1, output_1, view_4, full, output_indices_1, output_indices_2, slice_2], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill, aten.new_zeros, aten.slice, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   full => full_default_2
#   getitem_5 => unsqueeze_3
#   invert_1 => bitwise_not_1
#   output_1 => full_default
#   output_indices_1 => slice_1
#   output_indices_2 => expand_1, unsqueeze_2
#   slice_2 => scatter_add
#   view_4 => where_2
# Graph fragment:
#   %unsqueeze_3 : Tensor "b8[1, 3024, 1][3024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_6, 2), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[1, 3024, 1][3024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_3,), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not_1, %full_default, %tangents_1), kwargs = {})
#   %full_default_2 : Tensor "f32[4, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 384, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_1 : Tensor "i64[4, 3024][3040, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%scatter, 1, 0, -1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[4, 3024, 1][3040, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%slice_1, 2), kwargs = {})
#   %expand_1 : Tensor "i64[4, 3024, 128][3040, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_2, [-1, -1, 128]), kwargs = {})
#   %scatter_add : Tensor "f32[4, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_2, 1, %expand_1, %where_2), kwargs = {})
#   return %scatter_add
triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_0 = async_compile.triton('triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1572864}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ed/cedi7ww27bpjbe6hxwnvgagpdbox5v7yittsaxk5iu7fpbbc4o54.py
# Topologically Sorted Source Nodes: [getitem_5, invert_1, output_1, view_4, full, output_indices_1, output_indices_2, slice_2], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill, aten.new_zeros, aten.slice, aten.expand, aten.scatter_add]
# Source node to ATen node mapping:
#   full => full_default_2
#   getitem_5 => unsqueeze_3
#   invert_1 => bitwise_not_1
#   output_1 => full_default
#   output_indices_1 => slice_1
#   output_indices_2 => expand_1, unsqueeze_2
#   slice_2 => scatter_add
#   view_4 => where_2
# Graph fragment:
#   %scatter : Tensor "i64[4, 3025][3040, 1]cuda:0" = PlaceHolder[target=scatter]
#   %primals_6 : Tensor "b8[1, 3024][3024, 1]cuda:0" = PlaceHolder[target=primals_6]
#   %tangents_1 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %scatter_add : Tensor "f32[4, 384, 128][49152, 128, 1]cuda:0" = PlaceHolder[target=scatter_add]
#   %unsqueeze_3 : Tensor "b8[1, 3024, 1][3024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_6, 2), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[1, 3024, 1][3024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_3,), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "f32[4, 3024, 128][387072, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not_1, %full_default, %tangents_1), kwargs = {})
#   %full_default_2 : Tensor "f32[4, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 384, 128], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_1 : Tensor "i64[4, 3024][3040, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%scatter, 1, 0, -1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[4, 3024, 1][3040, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%slice_1, 2), kwargs = {})
#   %expand_1 : Tensor "i64[4, 3024, 128][3040, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_2, [-1, -1, 128]), kwargs = {})
#   %scatter_add : Tensor "f32[4, 384, 128][49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.scatter_add.default](args = (%full_default_2, 1, %expand_1, %where_2), kwargs = {})
#   return %buf1
triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_1 = async_compile.triton('triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i1', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_1', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1548288
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 128) % 3024)
    x2 = xindex // 387072
    x3 = xindex
    x0 = (xindex % 128)
    tmp0 = tl.load(in_ptr0 + (x1 + 3040*x2), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.int1)
    tmp4 = tl.load(in_ptr2 + (x3), None)
    tl.device_assert((0 <= tmp0) & (tmp0 < 384), "index out of bounds: 0 <= tmp0 < 384")
    tmp3 = tmp2 == 0
    tmp5 = 0.0
    tmp6 = tl.where(tmp3, tmp5, tmp4)
    tl.atomic_add(out_ptr0 + (x0 + 128*tmp0 + 49152*x2), tmp6, None, sem='relaxed')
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
        primals_6, scatter, tangents_1 = args
        args.clear()
        assert_size_stride(primals_6, (1, 3024), (3024, 1))
        assert_size_stride(scatter, (4, 3025), (3040, 1))
        assert_size_stride(tangents_1, (4, 3024, 128), (387072, 128, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((4, 384, 128), (49152, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_5, invert_1, output_1, view_4, full, output_indices_1, output_indices_2, slice_2], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill, aten.new_zeros, aten.slice, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_0:135
            stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_0.run(buf0, 196608, stream=stream0)
            # Topologically Sorted Source Nodes: [getitem_5, invert_1, output_1, view_4, full, output_indices_1, output_indices_2, slice_2], Original ATen: [aten.unsqueeze, aten.bitwise_not, aten.masked_fill, aten.new_zeros, aten.slice, aten.expand, aten.scatter_add]
            # [Provenance debug handles] triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_1:136
            stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_not_expand_masked_fill_new_zeros_scatter_add_slice_unsqueeze_1.run(scatter, primals_6, tangents_1, buf0, 1548288, stream=stream0)
            del primals_6
            del scatter
            del tangents_1
        return (None, None, None, None, buf0, None, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_6 = rand_strided((1, 3024), (3024, 1), device='cuda:0', dtype=torch.bool)
    scatter = rand_strided((4, 3025), (3040, 1), device='cuda:0', dtype=torch.int64)
    tangents_1 = rand_strided((4, 3024, 128), (387072, 128, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_6, scatter, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
