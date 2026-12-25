# AOT ID: ['81_forward']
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


# kernel path: /tmp/mf_real_inductor_3855572/uf/cuftaq3hkzc5yttgkgjxajlkhar7vg7dgnjphizpok3wlwyqlser.py
# Topologically Sorted Source Nodes: [t, t_1, chunk, t_2, getitem_2, getitem_3, t_3, getitem_4, atompair_feats, getitem_5, atompair_feats_1], Original ATen: [aten.constant_pad_nd, aten.view, aten.split, aten.slice, aten.cat, aten.unsqueeze, aten.add]
# Source node to ATen node mapping:
#   atompair_feats => add
#   atompair_feats_1 => add_1
#   chunk => split
#   getitem_2 => slice_1
#   getitem_3 => slice_2
#   getitem_4 => unsqueeze
#   getitem_5 => unsqueeze_1
#   t => constant_pad_nd
#   t_1 => view
#   t_2 => constant_pad_nd_1
#   t_3 => cat
# Graph fragment:
#   %primals_2 : Tensor "f32[1, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_1 : Tensor "f32[4, 3136, 32][100352, 32, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %constant_pad_nd : Tensor "f32[4, 3159, 32][101088, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_1, [0, 0, 0, 23], 0.0), kwargs = {})
#   %view : Tensor "f32[4, 117, 27, 32][101088, 864, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd, [4, 117, 27, 32]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view, 16, -1), kwargs = {})
#   %constant_pad_nd_1 : Tensor "f32[4, 118, 27, 16][50976, 432, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%getitem_1, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "f32[4, 117, 27, 16][50976, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "f32[4, 117, 27, 16][50976, 432, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "f32[4, 117, 54, 16][101088, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], 2), kwargs = {})
#   %unsqueeze : Tensor "f32[4, 117, 27, 1, 16][101088, 864, 32, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 3), kwargs = {})
#   %add : Tensor "f32[4, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %unsqueeze), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[4, 117, 1, 54, 16][101088, 864, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat, 2), kwargs = {})
#   %add_1 : Tensor "f32[4, 117, 27, 54, 16][2729376, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %unsqueeze_1), kwargs = {})
#   return %add_1
triton_poi_fused_add_cat_constant_pad_nd_slice_split_unsqueeze_view_0 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_slice_split_unsqueeze_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_slice_split_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 100671872}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_slice_split_unsqueeze_view_0(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10917504
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x5 = (xindex % 2729376)
    x7 = ((xindex // 864) % 3159)
    x0 = (xindex % 16)
    x4 = xindex // 2729376
    x1 = ((xindex // 16) % 54)
    x3 = ((xindex // 23328) % 117)
    x9 = xindex
    tmp0 = tl.load(in_ptr0 + (x5), xmask, eviction_policy='evict_last')
    tmp1 = x7
    tmp2 = tl.full([1], 3136, tl.int64)
    tmp3 = tmp1 < tmp2
    tmp4 = tl.load(in_ptr1 + (x0 + 32*x7 + 100352*x4), tmp3 & xmask, eviction_policy='evict_last', other=0.0)
    tmp5 = tmp0 + tmp4
    tmp6 = x1
    tmp7 = tl.full([1], 0, tl.int64)
    tmp8 = tmp6 >= tmp7
    tmp9 = tl.full([1], 27, tl.int64)
    tmp10 = tmp6 < tmp9
    tmp11 = (-1) + x3
    tmp12 = tl.full([1], 0, tl.int64)
    tmp13 = tmp11 >= tmp12
    tmp14 = tmp13 & tmp10
    tmp15 = (-27) + 27*x3 + (x1)
    tmp16 = tl.full([1], 3136, tl.int64)
    tmp17 = tmp15 < tmp16
    tmp18 = tmp17 & tmp14
    tmp19 = tl.load(in_ptr1 + ((-848) + x0 + 32*(x1) + 864*x3 + 100352*x4), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp14, tmp19, tmp20)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp10, tmp21, tmp22)
    tmp24 = tmp6 >= tmp9
    tmp25 = tl.full([1], 54, tl.int64)
    tmp26 = tmp6 < tmp25
    tmp27 = x3
    tmp28 = tl.full([1], 0, tl.int64)
    tmp29 = tmp27 >= tmp28
    tmp30 = tmp29 & tmp24
    tmp31 = 27*x3 + ((-27) + x1)
    tmp32 = tl.full([1], 3136, tl.int64)
    tmp33 = tmp31 < tmp32
    tmp34 = tmp33 & tmp30
    tmp35 = tl.load(in_ptr1 + (16 + x0 + 32*((-27) + x1) + 864*x3 + 100352*x4), tmp34 & xmask, eviction_policy='evict_last', other=0.0)
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp30, tmp35, tmp36)
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp24, tmp37, tmp38)
    tmp40 = tl.where(tmp10, tmp23, tmp39)
    tmp41 = tmp5 + tmp40
    tl.store(out_ptr0 + (x9), tmp41, xmask)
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
        primals_1, primals_2 = args
        args.clear()
        assert_size_stride(primals_1, (4, 3136, 32), (100352, 32, 1))
        assert_size_stride(primals_2, (1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((4, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [t, t_1, chunk, t_2, getitem_2, getitem_3, t_3, getitem_4, atompair_feats, getitem_5, atompair_feats_1], Original ATen: [aten.constant_pad_nd, aten.view, aten.split, aten.slice, aten.cat, aten.unsqueeze, aten.add]
            # [Provenance debug handles] triton_poi_fused_add_cat_constant_pad_nd_slice_split_unsqueeze_view_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_slice_split_unsqueeze_view_0.run(primals_2, primals_1, buf0, 10917504, stream=stream0)
            del primals_1
            del primals_2
        return (buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((4, 3136, 32), (100352, 32, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((1, 117, 27, 54, 16), (2729376, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
