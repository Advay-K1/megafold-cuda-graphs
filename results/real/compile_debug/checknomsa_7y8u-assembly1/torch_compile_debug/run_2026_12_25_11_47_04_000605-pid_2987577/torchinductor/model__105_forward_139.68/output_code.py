# AOT ID: ['105_forward']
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


# kernel path: /tmp/mf_real_inductor_3857048/o7/co7s2azshpdafr5maiyalmxmsm2rao45dp26ovolvsw62mudceam.py
# Topologically Sorted Source Nodes: [true_pos, mask, getitem, invert, true_coords, getitem_1, invert_1, pred_coords], Original ATen: [aten.unsqueeze, aten.expand, aten.view, aten.bitwise_not, aten.masked_fill]
# Source node to ATen node mapping:
#   getitem => unsqueeze_2
#   getitem_1 => unsqueeze_3
#   invert => bitwise_not
#   invert_1 => bitwise_not_1
#   mask => expand_1, unsqueeze_1, view_1
#   pred_coords => where_1
#   true_coords => full_default, where
#   true_pos => expand, unsqueeze, view
# Graph fragment:
#   %primals_3 : Tensor "b8[1, 3136][3136, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_2 : Tensor "f32[1, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %unsqueeze : Tensor "f32[1, 1, 3136, 3][9408, 9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_2, 0), kwargs = {})
#   %expand : Tensor "f32[49, 1, 3136, 3][0, 9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [49, -1, -1, -1]), kwargs = {})
#   %view : Tensor "f32[49, 3136, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%expand, [49, 3136, 3]), kwargs = {})
#   %unsqueeze_1 : Tensor "b8[1, 1, 3136][3136, 3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_3, 0), kwargs = {})
#   %expand_1 : Tensor "b8[49, 1, 3136][0, 3136, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_1, [49, -1, -1]), kwargs = {})
#   %view_1 : Tensor "b8[49, 3136][0, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%expand_1, [49, 3136]), kwargs = {})
#   %unsqueeze_2 : Tensor "b8[49, 3136, 1][0, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_1, 2), kwargs = {})
#   %bitwise_not : Tensor "b8[49, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_2,), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %view), kwargs = {})
#   %unsqueeze_3 : Tensor "b8[49, 3136, 1][0, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_1, 2), kwargs = {})
#   %bitwise_not_1 : Tensor "b8[49, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%unsqueeze_3,), kwargs = {})
#   %where_1 : Tensor "f32[49, 3136, 3][9408, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not_1, %full_default, %primals_1), kwargs = {})
#   return %where,%where_1
triton_poi_fused_bitwise_not_expand_masked_fill_unsqueeze_view_0 = async_compile.triton('triton_poi_fused_bitwise_not_expand_masked_fill_unsqueeze_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_bitwise_not_expand_masked_fill_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 9257472}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_not_expand_masked_fill_unsqueeze_view_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 460992
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 3136)
    x3 = (xindex % 9408)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp2 = tl.load(in_ptr1 + (x3), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x4), xmask)
    tmp1 = tmp0 == 0
    tmp3 = 0.0
    tmp4 = tl.where(tmp1, tmp3, tmp2)
    tmp6 = tl.where(tmp1, tmp3, tmp5)
    tl.store(out_ptr0 + (x4), tmp4, xmask)
    tl.store(out_ptr1 + (x4), tmp6, xmask)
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
        assert_size_stride(primals_1, (49, 3136, 3), (9408, 3, 1))
        assert_size_stride(primals_2, (1, 3136, 3), (9408, 3, 1))
        assert_size_stride(primals_3, (1, 3136), (3136, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((49, 3136, 3), (9408, 3, 1), torch.float32)
            buf1 = empty_strided_cuda((49, 3136, 3), (9408, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [true_pos, mask, getitem, invert, true_coords, getitem_1, invert_1, pred_coords], Original ATen: [aten.unsqueeze, aten.expand, aten.view, aten.bitwise_not, aten.masked_fill]
            # [Provenance debug handles] triton_poi_fused_bitwise_not_expand_masked_fill_unsqueeze_view_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_not_expand_masked_fill_unsqueeze_view_0.run(primals_3, primals_2, primals_1, buf0, buf1, 460992, stream=stream0)
            del primals_1
            del primals_2
        return (buf0, buf1, reinterpret_tensor(primals_3, (49, 3136), (0, 1), 0), buf0, primals_3, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((49, 3136, 3), (9408, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((1, 3136, 3), (9408, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 3136), (3136, 1), device='cuda:0', dtype=torch.bool)
    fn = lambda: call([primals_1, primals_2, primals_3])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
