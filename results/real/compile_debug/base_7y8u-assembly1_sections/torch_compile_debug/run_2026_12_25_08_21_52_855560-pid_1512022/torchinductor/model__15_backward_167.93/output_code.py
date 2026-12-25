# AOT ID: ['15_backward']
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


# kernel path: /tmp/mf_real_inductor_3855572/fn/cfn6rod6vhy6i4dgmitx5ncwraxeyaomlg2he2xcxoazyb5lzh26.py
# Topologically Sorted Source Nodes: [full], Original ATen: [aten.new_zeros]
# Source node to ATen node mapping:
#   full => full_default
# Graph fragment:
#   %full_default : Tensor "f32[1, 117, 117, 27, 54, 16][319336992, 2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 117, 117, 27, 54, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %index_put
triton_poi_fused_new_zeros_0 = async_compile.triton('triton_poi_fused_new_zeros_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 536870912}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_new_zeros_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2554695936}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_new_zeros_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 319336992
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = 0.0
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/jg/cjgkyij54icvpwfre76ukipgz5kw74ul5fnvc4voa76fy4vgniy5.py
# Topologically Sorted Source Nodes: [convert_element_type, full, index_put], Original ATen: [aten._to_copy, aten.new_zeros, aten.index_put]
# Source node to ATen node mapping:
#   convert_element_type => convert_element_type
#   full => full_default
#   index_put => index_put
# Graph fragment:
#   %tangents_2 : Tensor "f32[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=tangents_2]
#   %iota : Tensor "i64[117][1]cuda:0" = PlaceHolder[target=iota]
#   %index_put : Tensor "f32[1, 117, 117, 27, 54, 16][319336992, 2729376, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=index_put]
#   %convert_element_type : Tensor "bf16[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%tangents_2, torch.bfloat16), kwargs = {})
#   %full_default : Tensor "f32[1, 117, 117, 27, 54, 16][319336992, 2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 117, 117, 27, 54, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %index_put : Tensor "f32[1, 117, 117, 27, 54, 16][319336992, 2729376, 23328, 864, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index_put_.default](args = (%full_default, [None, %iota, %iota], %tangents_2, True), kwargs = {})
#   return %convert_element_type,%buf2
triton_poi_fused__to_copy_index_put_new_zeros_1 = async_compile.triton('triton_poi_fused__to_copy_index_put_new_zeros_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'out_ptr0': '*bf16', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_index_put_new_zeros_1', 'mutated_arg_names': ['out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': True, 'num_load': 2, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_index_put_new_zeros_1(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2729376
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    x2 = xindex // 23328
    x1 = (xindex % 23328)
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tl.load(in_ptr1 + (x2), xmask, eviction_policy='evict_last')
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tl.full([XBLOCK], 117, tl.int32)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp2 < 0
    tmp6 = tl.where(tmp5, tmp4, tmp2)
    tl.device_assert(((0 <= tmp6) & (tmp6 < 117)) | ~(xmask), "index out of bounds: 0 <= tmp6 < 117")
    tl.store(out_ptr0 + (x0), tmp1, xmask)
    tl.atomic_add(out_ptr1 + (x1 + 2752704*tmp6), tmp0, xmask, sem='relaxed')
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/d7/cd75iudju3qbqzhwcxhx5t3swnch2wy4iilmy7fmmqtrembxfamt.py
# Topologically Sorted Source Nodes: [slice_4, slice_5, full_1, _generalized_scatter, _generalized_scatter_1, add_1, constant_pad_nd_2, permute_1, clone_2, view_4, constant_pad_nd_3], Original ATen: [aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.permute, aten.clone, aten._unsafe_view]
# Source node to ATen node mapping:
#   _generalized_scatter => slice_scatter_default
#   _generalized_scatter_1 => slice_scatter_default_1
#   add_1 => add_1
#   clone_2 => clone_2
#   constant_pad_nd_2 => constant_pad_nd_2
#   constant_pad_nd_3 => constant_pad_nd_3
#   full_1 => full_default_1
#   permute_1 => permute_1
#   slice_4 => slice_4
#   slice_5 => slice_5
#   view_4 => view_4
# Graph fragment:
#   %buf2 : Tensor "f32[1, 117, 117, 27, 54, 16][319336992, 2729376, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=buf2]
#   %slice_4 : Tensor "f32[1, 117, 117, 27, 27, 16][319336992, 2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%index_put, 4, 0, 27), kwargs = {})
#   %slice_5 : Tensor "f32[1, 117, 117, 27, 27, 16][319336992, 2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%index_put, 4, 27, 54), kwargs = {})
#   %full_default_1 : Tensor "f32[1, 117, 118, 27, 27, 16][161033184, 1376352, 11664, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 117, 118, 27, 27, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[1, 117, 118, 27, 27, 16][161033184, 1376352, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_1, %slice_5, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[1, 117, 118, 27, 27, 16][161033184, 1376352, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_1, %slice_4, 2, 0, -1), kwargs = {})
#   %add_1 : Tensor "f32[1, 117, 118, 27, 27, 16][161033184, 1376352, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_1), kwargs = {})
#   %constant_pad_nd_2 : Tensor "f32[1, 117, 117, 27, 27, 16][159668496, 1364688, 11664, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%add_1, [0, 0, 0, 0, 0, 0, -1, 0]), kwargs = {})
#   %permute_1 : Tensor "f32[1, 117, 27, 117, 27, 16][159668496, 1364688, 432, 11664, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%constant_pad_nd_2, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 117, 27, 117, 27, 16][159668496, 1364688, 50544, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_1,), kwargs = {memory_format: torch.contiguous_format})
#   %view_4 : Tensor "f32[1, 3159, 3159, 16][159668496, 50544, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 3159, 3159, 16]), kwargs = {})
#   %constant_pad_nd_3 : Tensor "f32[1, 3136, 3136, 16][157351936, 50176, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_4, [0, 0, 0, -23, 0, -23]), kwargs = {})
#   return %constant_pad_nd_3
triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_permute_slice_slice_backward_2 = async_compile.triton('triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_permute_slice_slice_backward_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 268435456}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_permute_slice_slice_backward_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1258815488}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_permute_slice_slice_backward_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 157351936
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 50176
    x1 = ((xindex // 16) % 3136)
    x0 = (xindex % 16)
    x3 = xindex
    tmp0 = x2
    tmp1 = tl.full([1], 3159, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = x1
    tmp4 = tmp3 < tmp1
    tmp5 = tmp2 & tmp4
    tmp6 = 1 + (x1 // 27)
    tmp7 = tl.full([1], 0, tl.int64)
    tmp8 = tmp6 >= tmp7
    tmp9 = tmp8 & tmp5
    tmp10 = 1 + (x1 // 27)
    tmp11 = tl.full([1], 1, tl.int64)
    tmp12 = tmp10 >= tmp11
    tmp13 = tmp12 & tmp9
    tmp14 = tl.load(in_ptr0 + (432 + x0 + 16*((x1 % 27)) + 864*((x2 % 27)) + 23328*(x1 // 27) + 2729376*(x2 // 27)), tmp13, other=0.0)
    tmp15 = 0.0
    tmp16 = tl.where(tmp12, tmp14, tmp15)
    tmp17 = tl.full([1], 117, tl.int64)
    tmp18 = tmp10 < tmp17
    tmp19 = tmp18 & tmp9
    tmp20 = tl.load(in_ptr0 + (23328 + x0 + 16*((x1 % 27)) + 864*((x2 % 27)) + 23328*(x1 // 27) + 2729376*(x2 // 27)), tmp19, other=0.0)
    tmp21 = tl.where(tmp18, tmp20, tmp15)
    tmp22 = tmp16 + tmp21
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp9, tmp22, tmp23)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp5, tmp24, tmp25)
    tl.store(out_ptr0 + (x3), tmp26, None)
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
        iota, tangents_1, tangents_2 = args
        args.clear()
        assert_size_stride(iota, (117, ), (1, ))
        assert_size_stride(tangents_1, (384, 384), (384, 1))
        assert_size_stride(tangents_2, (1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf1 = empty_strided_cuda((1, 117, 117, 27, 54, 16), (319336992, 2729376, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [full], Original ATen: [aten.new_zeros]
            # [Provenance debug handles] triton_poi_fused_new_zeros_0:41
            stream0 = get_raw_stream(0)
            triton_poi_fused_new_zeros_0.run(buf1, 319336992, stream=stream0)
            buf0 = empty_strided_cuda((1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [convert_element_type, full, index_put], Original ATen: [aten._to_copy, aten.new_zeros, aten.index_put]
            # [Provenance debug handles] triton_poi_fused__to_copy_index_put_new_zeros_1:42
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_index_put_new_zeros_1.run(tangents_2, iota, buf0, buf1, 2729376, stream=stream0)
            del iota
            del tangents_2
            buf3 = empty_strided_cuda((1, 3136, 3136, 16), (157351936, 50176, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [slice_4, slice_5, full_1, _generalized_scatter, _generalized_scatter_1, add_1, constant_pad_nd_2, permute_1, clone_2, view_4, constant_pad_nd_3], Original ATen: [aten.slice, aten.slice_backward, aten.add, aten.constant_pad_nd, aten.permute, aten.clone, aten._unsafe_view]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_permute_slice_slice_backward_2:43
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_constant_pad_nd_permute_slice_slice_backward_2.run(buf1, buf3, 157351936, stream=stream0)
            del buf1
        return (None, buf3, buf0, None, reinterpret_tensor(tangents_1, (1, 384, 384), (147456, 384, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    iota = rand_strided((117, ), (1, ), device='cuda:0', dtype=torch.int64)
    tangents_1 = rand_strided((384, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    tangents_2 = rand_strided((1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([iota, tangents_1, tangents_2])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
