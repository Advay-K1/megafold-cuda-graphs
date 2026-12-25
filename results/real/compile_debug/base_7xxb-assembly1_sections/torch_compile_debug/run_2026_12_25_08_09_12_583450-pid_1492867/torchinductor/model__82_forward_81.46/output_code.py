# AOT ID: ['82_forward']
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


# kernel path: /tmp/mf_real_inductor_3855572/q6/cq6544gp2o7w4qpevpg7owe4vke2evgvirdh3stbv4bhzdegklza.py
# Topologically Sorted Source Nodes: [atompair_feats], Original ATen: [aten.add]
# Source node to ATen node mapping:
#   atompair_feats => add
# Graph fragment:
#   %primals_1 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %add : Tensor "f32[4, 108, 27, 54, 16][2519424, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   return %add
triton_poi_fused_add_0 = async_compile.triton('triton_poi_fused_add_0', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 161243136}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_0(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10077696
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3855572/uh/cuhoquuoqload76tkr4op2we32mbw2ae2t4k2b5tw6m4lfdgugcj.py
# Topologically Sorted Source Nodes: [t, t_1, t_2, getitem, getitem_1, t_3, getitem_2, getitem_3, windowed_mask], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat, aten.unsqueeze, aten.eq]
# Source node to ATen node mapping:
#   getitem => slice_1
#   getitem_1 => slice_2
#   getitem_2 => unsqueeze
#   getitem_3 => unsqueeze_1
#   t => constant_pad_nd
#   t_1 => view
#   t_2 => constant_pad_nd_1
#   t_3 => cat
#   windowed_mask => eq
# Graph fragment:
#   %primals_3 : Tensor "i64[1, 2891][2891, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %constant_pad_nd : Tensor "i64[1, 2916][2916, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_3, [0, 25], 0.0), kwargs = {})
#   %view : Tensor "i64[1, 108, 27][2916, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%constant_pad_nd, [1, 108, 27]), kwargs = {})
#   %constant_pad_nd_1 : Tensor "i64[1, 109, 27][2943, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view, [0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "i64[1, 108, 27][2943, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "i64[1, 108, 27][2943, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_1, 1, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "i64[1, 108, 54][5832, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], 2), kwargs = {})
#   %unsqueeze : Tensor "i64[1, 108, 27, 1][2916, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view, 3), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[1, 108, 1, 54][5832, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat, 2), kwargs = {})
#   %eq : Tensor "b8[1, 108, 27, 54][157464, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze, %unsqueeze_1), kwargs = {})
#   return %eq
triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_1 = async_compile.triton('triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4096, 'x': 64}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i1', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 23128, 'x': 338056}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 2916
    xnumel = 54
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y3 = yindex
    x2 = xindex
    y1 = yindex // 27
    tmp0 = y3
    tmp1 = tl.full([1, 1], 2891, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (tl.broadcast_to(y3, [YBLOCK, XBLOCK])), tmp2 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp4 = x2
    tmp5 = tl.full([1, 1], 0, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tl.full([1, 1], 27, tl.int64)
    tmp8 = tmp4 < tmp7
    tmp9 = tl.broadcast_to((-1) + y1, [YBLOCK, XBLOCK])
    tmp10 = tl.full([1, 1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tmp11 & tmp8
    tmp13 = (-27) + 27*y1 + (x2)
    tmp14 = tl.full([1, 1], 2891, tl.int64)
    tmp15 = tmp13 < tmp14
    tmp16 = tmp15 & tmp12
    tmp17 = tl.load(in_ptr0 + ((-27) + 27*y1 + (x2)), tmp16 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.full(tmp17.shape, 0, tmp17.dtype)
    tmp19 = tl.where(tmp12, tmp17, tmp18)
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp8, tmp19, tmp20)
    tmp22 = tmp4 >= tmp7
    tmp23 = tl.full([1, 1], 54, tl.int64)
    tmp24 = tmp4 < tmp23
    tmp25 = tl.broadcast_to(y1, [YBLOCK, XBLOCK])
    tmp26 = tl.full([1, 1], 0, tl.int64)
    tmp27 = tmp25 >= tmp26
    tmp28 = tmp27 & tmp22
    tmp29 = 27*y1 + ((-27) + x2)
    tmp30 = tl.full([1, 1], 2891, tl.int64)
    tmp31 = tmp29 < tmp30
    tmp32 = tmp31 & tmp28
    tmp33 = tl.load(in_ptr0 + (27*y1 + ((-27) + x2)), tmp32 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp34 = tl.full(tmp33.shape, 0, tmp33.dtype)
    tmp35 = tl.where(tmp28, tmp33, tmp34)
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp22, tmp35, tmp36)
    tmp38 = tl.where(tmp8, tmp21, tmp37)
    tmp39 = tmp3 == tmp38
    tl.store(out_ptr0 + (x2 + 54*y3), tmp39, xmask & ymask)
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
        assert_size_stride(primals_1, (4, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1))
        assert_size_stride(primals_2, (4, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1))
        assert_size_stride(primals_3, (1, 2891), (2891, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((4, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [atompair_feats], Original ATen: [aten.add]
            # [Provenance debug handles] triton_poi_fused_add_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_0.run(primals_1, primals_2, buf0, 10077696, stream=stream0)
            del primals_1
            del primals_2
            buf1 = empty_strided_cuda((1, 108, 27, 54), (157464, 1458, 54, 1), torch.bool)
            # Topologically Sorted Source Nodes: [t, t_1, t_2, getitem, getitem_1, t_3, getitem_2, getitem_3, windowed_mask], Original ATen: [aten.constant_pad_nd, aten.view, aten.slice, aten.cat, aten.unsqueeze, aten.eq]
            # [Provenance debug handles] triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_cat_constant_pad_nd_eq_slice_unsqueeze_view_1.run(primals_3, buf1, 2916, 54, stream=stream0)
            del primals_3
        return (buf1, buf0, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((4, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((4, 108, 27, 54, 16), (2519424, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 2891), (2891, 1), device='cuda:0', dtype=torch.int64)
    fn = lambda: call([primals_1, primals_2, primals_3])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
