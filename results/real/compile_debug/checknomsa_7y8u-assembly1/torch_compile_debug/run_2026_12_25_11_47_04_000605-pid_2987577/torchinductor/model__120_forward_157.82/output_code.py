# AOT ID: ['120_forward']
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


# kernel path: /tmp/mf_real_inductor_3857048/3y/c3y5wqfk5vewyficztqndjcjwylvxqmxx36e6wkyiv2ojyebyc7v.py
# Topologically Sorted Source Nodes: [getitem, indices_permutation_expanded, pred_coord_permuted], Original ATen: [aten.unsqueeze, aten.expand, aten.gather]
# Source node to ATen node mapping:
#   getitem => unsqueeze
#   indices_permutation_expanded => expand
#   pred_coord_permuted => gather
# Graph fragment:
#   %getitem_1 : Tensor "i64[49, 3136][3136, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %primals_2 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %unsqueeze : Tensor "i64[49, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 2), kwargs = {})
#   %expand : Tensor "i64[49, 3136, 3][3136, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 3]), kwargs = {})
#   %gather : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%primals_2, 1, %expand), kwargs = {})
#   return %gather
triton_poi_fused_expand_gather_unsqueeze_0 = async_compile.triton('triton_poi_fused_expand_gather_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_expand_gather_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_expand_gather_unsqueeze_0(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 460992
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex // 9408
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([XBLOCK], 3136, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 3136)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 3136")
    tmp6 = tl.load(in_ptr1 + (x0 + 3*tmp4 + 9408*x2), xmask)
    tl.store(out_ptr0 + (x4), tmp6, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/kc/ckc5knl6ioq6lbv4suvufjtztezfbmectuu4zbsvr3yszntsd2g5.py
# Topologically Sorted Source Nodes: [getitem_1], Original ATen: [aten.index]
# Source node to ATen node mapping:
#   getitem_1 => index
# Graph fragment:
#   %getitem_1 : Tensor "i64[49, 3136][3136, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %primals_3 : Tensor "b8[3136][1]cuda:0" = PlaceHolder[target=primals_3]
#   %index : Tensor "b8[49, 3136][3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%primals_3, [%getitem_1]), kwargs = {})
#   return %index
triton_poi_fused_index_1 = async_compile.triton('triton_poi_fused_index_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i1', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_index_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_index_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 153664
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.full([XBLOCK], 3136, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 3136)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 3136")
    tmp6 = tl.load(in_ptr1 + (tmp4), xmask, eviction_policy='evict_last').to(tl.int1)
    tl.store(out_ptr0 + (x0), tmp6, xmask)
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
        primals_1, primals_2, primals_3 = args
        args.clear()
        assert_size_stride(primals_1, (49, 3136), (3136, 1))
        assert_size_stride(primals_2, (49, 3136, 3), (9408, 3, 1))
        assert_size_stride(primals_3, (3136, ), (1, ))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            # Topologically Sorted Source Nodes: [indices_permutation], Original ATen: [aten.sort]
            # [Provenance debug handles] torch.ops.aten.sort.stable:1
            buf0 = torch.ops.aten.sort.stable(primals_1, stable=False, dim=1, descending=False)
            del primals_1
            buf2 = buf0[1]
            assert_size_stride(buf2, (49, 3136), (3136, 1), 'torch.ops.aten.sort.default')
            assert_alignment(buf2, 16, 'torch.ops.aten.sort.default')
            del buf0
            buf3 = empty_strided_cuda((49, 3136, 3), (9408, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, indices_permutation_expanded, pred_coord_permuted], Original ATen: [aten.unsqueeze, aten.expand, aten.gather]
            # [Provenance debug handles] triton_poi_fused_expand_gather_unsqueeze_0:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_expand_gather_unsqueeze_0.run(buf2, primals_2, buf3, 460992, stream=stream0)
            del primals_2
            buf4 = empty_strided_cuda((49, 3136), (3136, 1), torch.bool)
            # Topologically Sorted Source Nodes: [getitem_1], Original ATen: [aten.index]
            # [Provenance debug handles] triton_poi_fused_index_1:3
            stream0 = get_raw_stream(0)
            triton_poi_fused_index_1.run(buf2, primals_3, buf4, 153664, stream=stream0)
            del primals_3
        return (buf3, buf4, buf2, buf2, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((49, 3136), (3136, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((49, 3136, 3), (9408, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((3136, ), (1, ), device='cuda:0', dtype=torch.bool)
    fn = lambda: call([primals_1, primals_2, primals_3])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
