# AOT ID: ['45_backward']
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


# kernel path: /tmp/mf_real_inductor_3857048/ps/cps7tzkhezcyx4h36lcnysnilgalc5lickm4snkhnmflux32ho5o.py
# Topologically Sorted Source Nodes: [permute_3, view_2, permute_4, convert_element_type, convert_element_type_4], Original ATen: [aten.permute, aten.view, aten.t, aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type => convert_element_type
#   convert_element_type_4 => convert_element_type_4
#   permute_3 => permute_3
#   permute_4 => permute_4
#   view_2 => view_2
# Graph fragment:
#   %tangents_1 : Tensor "f32[1, 64, 384, 384][9437184, 1, 24576, 64]cuda:0" = PlaceHolder[target=tangents_1]
#   %permute_3 : Tensor "f32[1, 384, 384, 64][9437184, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%tangents_1, [0, 2, 3, 1]), kwargs = {})
#   %view_2 : Tensor "f32[147456, 64][64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_3, [147456, 64]), kwargs = {})
#   %permute_4 : Tensor "f32[64, 147456][1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_2, [1, 0]), kwargs = {})
#   %convert_element_type : Tensor "bf16[64, 147456][1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%permute_4, torch.bfloat16), kwargs = {})
#   %convert_element_type_4 : Tensor "bf16[147456, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_2, torch.bfloat16), kwargs = {})
#   return %convert_element_type,%convert_element_type_4
triton_poi_fused__to_copy_permute_t_view_0 = async_compile.triton('triton_poi_fused__to_copy_permute_t_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_permute_t_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 113246208}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_permute_t_view_0(in_ptr0, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9437184
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, None)
    tl.store(out_ptr1 + (x0), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/vj/cvjz5cbhzurou4nzpx3rm7yw5yrmozqd6wssexe3wqmy7qflgsbw.py
# Topologically Sorted Source Nodes: [input_1, permute_6, convert_element_type_5], Original ATen: [aten.t, aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_5 => convert_element_type_5
#   input_1 => permute_1
#   permute_6 => permute_6
# Graph fragment:
#   %primals_3 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %permute_1 : Tensor "f32[128, 64][1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%primals_3, [1, 0]), kwargs = {})
#   %permute_6 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%permute_1, [1, 0]), kwargs = {})
#   %convert_element_type_5 : Tensor "bf16[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%permute_6, torch.bfloat16), kwargs = {})
#   return %convert_element_type_5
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_t_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 65536}},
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


# kernel path: /tmp/mf_real_inductor_3857048/ia/ciaq63itmz3urkkqhantf5s6xek356svt6xhqfgi43q5i7lvj3fu.py
# Topologically Sorted Source Nodes: [permute_5, convert_element_type_9, permute_7], Original ATen: [aten.t, aten._to_copy]
# Source node to ATen node mapping:
#   convert_element_type_9 => convert_element_type_9
#   permute_5 => permute_5
#   permute_7 => permute_7
# Graph fragment:
#   %mm_1 : Tensor "bf16[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %convert_element_type_9 : Tensor "f32[128, 64][64, 1]cuda:0" = PlaceHolder[target=convert_element_type_9]
#   %permute_5 : Tensor "bf16[128, 64][1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mm_1, [1, 0]), kwargs = {})
#   %convert_element_type_9 : Tensor "f32[128, 64][1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%permute_5, torch.float32), kwargs = {})
#   %permute_7 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convert_element_type_9, [1, 0]), kwargs = {})
#   return %convert_element_type_9,%permute_7
triton_poi_fused__to_copy_t_2 = async_compile.triton('triton_poi_fused__to_copy_t_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_t_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 81920}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_t_2(in_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 128)
    x1 = xindex // 128
    tmp0 = tl.load(in_ptr0 + (x2), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr1 + (x2), tmp1, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/4n/c4nite2pjsskyzdo34pwamt76jkjh5zruc3lq2l2b6jqszfxj4px.py
# Topologically Sorted Source Nodes: [convert_element_type_8, view_3, permute_8, add_1], Original ATen: [aten._to_copy, aten.view, aten.permute, aten.add]
# Source node to ATen node mapping:
#   add_1 => add_1
#   convert_element_type_8 => convert_element_type_8
#   permute_8 => permute_8
#   view_3 => view_3
# Graph fragment:
#   %mm_2 : Tensor "bf16[147456, 128][128, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %convert_element_type_8 : Tensor "f32[147456, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm_2, torch.float32), kwargs = {})
#   %view_3 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%convert_element_type_8, [1, 384, 384, 128]), kwargs = {})
#   %permute_8 : Tensor "f32[1, 384, 384, 128][18874368, 128, 49152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 2, 1, 3]), kwargs = {})
#   %add_1 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_3, %permute_8), kwargs = {})
#   return %add_1
triton_poi_fused__to_copy_add_permute_view_3 = async_compile.triton('triton_poi_fused__to_copy_add_permute_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_add_permute_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 226492416}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_permute_view_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18874368
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x3 = xindex
    x0 = (xindex % 128)
    x1 = ((xindex // 128) % 384)
    x2 = xindex // 49152
    tmp0 = tl.load(in_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x0 + 128*x2 + 49152*x1), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 + tmp3
    tl.store(out_ptr0 + (x3), tmp4, None)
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
        primals_3, convert_element_type_1, tangents_1 = args
        args.clear()
        assert_size_stride(primals_3, (64, 128), (128, 1))
        assert_size_stride(convert_element_type_1, (147456, 128), (128, 1))
        assert_size_stride(tangents_1, (1, 64, 384, 384), (9437184, 1, 24576, 64))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((64, 147456), (1, 64), torch.bfloat16)
            buf2 = empty_strided_cuda((147456, 64), (64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_3, view_2, permute_4, convert_element_type, convert_element_type_4], Original ATen: [aten.permute, aten.view, aten.t, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_permute_t_view_0:223
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_permute_t_view_0.run(tangents_1, buf0, buf2, 9437184, stream=stream0)
            del tangents_1
            buf1 = empty_strided_cuda((64, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_3, view_2, permute_4, convert_element_type, mm_1], Original ATen: [aten.permute, aten.view, aten.t, aten._to_copy, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:224
            extern_kernels.mm(buf0, convert_element_type_1, out=buf1)
            del buf0
            del convert_element_type_1
            buf3 = empty_strided_cuda((64, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [input_1, permute_6, convert_element_type_5], Original ATen: [aten.t, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_1:225
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_1.run(primals_3, buf3, 8192, stream=stream0)
            del primals_3
            buf4 = empty_strided_cuda((147456, 128), (128, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [permute_3, view_2, input_1, permute_6, convert_element_type_4, convert_element_type_5, mm_2], Original ATen: [aten.permute, aten.view, aten.t, aten._to_copy, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:226
            extern_kernels.mm(buf2, buf3, out=buf4)
            del buf2
            del buf3
            buf6 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_5, convert_element_type_9, permute_7], Original ATen: [aten.t, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_2:227
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_2.run(buf1, buf6, 8192, stream=stream0)
            del buf1
            buf7 = empty_strided_cuda((1, 384, 384, 128), (18874368, 49152, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [convert_element_type_8, view_3, permute_8, add_1], Original ATen: [aten._to_copy, aten.view, aten.permute, aten.add]
            # [Provenance debug handles] triton_poi_fused__to_copy_add_permute_view_3:228
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_permute_view_3.run(buf4, buf7, 18874368, stream=stream0)
            del buf4
        return (None, buf7, buf6, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_3 = rand_strided((64, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    convert_element_type_1 = rand_strided((147456, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    tangents_1 = rand_strided((1, 64, 384, 384), (9437184, 1, 24576, 64), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_3, convert_element_type_1, tangents_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
