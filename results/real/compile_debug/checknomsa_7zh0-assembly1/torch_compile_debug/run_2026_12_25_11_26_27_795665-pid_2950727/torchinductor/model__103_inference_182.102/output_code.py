# AOT ID: ['103_inference']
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


# kernel path: /tmp/mf_real_inductor_3857048/xo/cxoz2mxfnwutgbakmz2nzxabklkpvui5bhjpxqd6qtwbzkkcfzxf.py
# Topologically Sorted Source Nodes: [diag, repeat, diag_1, setitem, , _generalized_scatter_1], Original ATen: [aten.eye, aten.unsqueeze, aten.expand, aten.clone, aten.select, aten.copy]
# Source node to ATen node mapping:
#    => select_int, select_scatter_default
#   _generalized_scatter_1 => select_scatter_default_1
#   diag => convert_element_type, eq, iota, iota_1, unsqueeze_2
#   diag_1 => clone
#   repeat => expand, unsqueeze_3
#   setitem => copy, select, select_1
# Graph fragment:
#   %getitem : Tensor "f32[49][1]cuda:0" = PlaceHolder[target=getitem]
#   %iota : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_2 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, -1), kwargs = {})
#   %iota_1 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_2, %iota_1), kwargs = {})
#   %convert_element_type : Tensor "f32[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq, torch.float32), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[1, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%convert_element_type, 0), kwargs = {})
#   %expand : Tensor "f32[49, 3, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_3, [49, -1, -1]), kwargs = {})
#   %clone : Tensor "f32[49, 3, 3][9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {})
#   %select : Tensor "f32[49, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%clone, 1, -1), kwargs = {})
#   %select_1 : Tensor "f32[49][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select, 1, -1), kwargs = {})
#   %copy : Tensor "f32[49][9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.copy.default](args = (%select_1, %getitem), kwargs = {})
#   %select_int : Tensor "f32[49, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%clone, 1, -1), kwargs = {})
#   %select_scatter_default : Tensor "f32[49, 3][9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%select_int, %copy, 1, -1), kwargs = {})
#   %select_scatter_default_1 : Tensor "f32[49, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%clone, %select_scatter_default, 1, -1), kwargs = {})
#   return %select_scatter_default_1
triton_poi_fused_clone_copy_expand_eye_select_unsqueeze_0 = async_compile.triton('triton_poi_fused_clone_copy_expand_eye_select_unsqueeze_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clone_copy_expand_eye_select_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 196, 'x': 3528}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_copy_expand_eye_select_unsqueeze_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 49
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex // 3
    x1 = (xindex % 3)
    y0 = yindex
    x3 = xindex
    tmp5 = tl.load(in_ptr0 + (y0), ymask, eviction_policy='evict_last')
    tmp0 = x2
    tmp1 = tl.full([1, 1], 2, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp3 = x1
    tmp4 = tmp3 == tmp1
    tmp6 = tl.full([1, 1], 2, tl.uint8)
    tmp7 = tmp3.to(tl.int16).to(tl.uint8)
    tmp8 = tmp6 == tmp7
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tmp11 = tmp0.to(tl.int16).to(tl.uint8)
    tmp12 = tmp11 == tmp7
    tmp13 = tmp12.to(tl.float32)
    tmp14 = tl.where(tmp2, tmp10, tmp13)
    tl.store(out_ptr0 + (x3 + 9*y0), tmp14, xmask & ymask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/eu/ceuhikalvq7dr4xxjpiv3en6ay7yrf3dzdgez7wlqut7uvha5wuw.py
# Topologically Sorted Source Nodes: [einsum_2, true_aligned_coords], Original ATen: [aten.view, aten.permute, aten.add]
# Source node to ATen node mapping:
#   einsum_2 => permute_23, view_14, view_15
#   true_aligned_coords => add
# Graph fragment:
#   %bmm_3 : Tensor "f32[49, 3024, 3][9072, 3, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %arg3_1 : Tensor "f32[49, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %view_14 : Tensor "f32[49, 3024, 1, 3][9072, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [49, 3024, 1, 3]), kwargs = {})
#   %permute_23 : Tensor "f32[49, 3024, 3, 1][9072, 3, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 3, 2]), kwargs = {})
#   %view_15 : Tensor "f32[49, 3024, 3][9072, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_23, [49, 3024, 3]), kwargs = {})
#   %add : Tensor "f32[49, 3024, 3][9072, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_15, %arg3_1), kwargs = {})
#   return %add
triton_poi_fused_add_permute_view_1 = async_compile.triton('triton_poi_fused_add_permute_view_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_permute_view_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5334924}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_permute_view_1(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 444528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 3)
    x2 = xindex // 9072
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr0 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x3), tmp2, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1 = args
        args.clear()
        assert_size_stride(arg0_1, (49, 3, 3), (9, 1, 3))
        assert_size_stride(arg1_1, (49, 3, 3), (9, 3, 1))
        assert_size_stride(arg2_1, (49, 3024, 3), (9072, 3, 1))
        assert_size_stride(arg3_1, (49, 1, 3), (3, 3, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((49, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [einsum], Original ATen: [aten.unsqueeze, aten.view, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:1
            extern_kernels.bmm(arg0_1, arg1_1, out=buf0)
            # Topologically Sorted Source Nodes: [einsum, det], Original ATen: [aten.view, aten.permute, aten._linalg_det]
            # [Provenance debug handles] torch.ops.aten._linalg_det.default:2
            buf1 = torch.ops.aten._linalg_det.default(buf0)
            buf2 = buf1[0]
            assert_size_stride(buf2, (49, ), (1, ), 'torch.ops.aten._linalg_det.default')
            assert_alignment(buf2, 16, 'torch.ops.aten._linalg_det.default')
            del buf1
            buf5 = buf0; del buf0  # reuse
            # Topologically Sorted Source Nodes: [diag, repeat, diag_1, setitem, , _generalized_scatter_1], Original ATen: [aten.eye, aten.unsqueeze, aten.expand, aten.clone, aten.select, aten.copy]
            # [Provenance debug handles] triton_poi_fused_clone_copy_expand_eye_select_unsqueeze_0:3
            stream0 = get_raw_stream(0)
            triton_poi_fused_clone_copy_expand_eye_select_unsqueeze_0.run(buf2, buf5, 49, 9, stream=stream0)
            del buf2
            buf6 = empty_strided_cuda((49, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [rot_matrix, diag, repeat, diag_1, setitem, , _generalized_scatter_1], Original ATen: [aten.unsqueeze, aten.view, aten.eye, aten.expand, aten.clone, aten.select, aten.copy, aten.permute, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:4
            extern_kernels.bmm(arg0_1, buf5, out=buf6)
            del arg0_1
            buf7 = buf5; del buf5  # reuse
            # Topologically Sorted Source Nodes: [rot_matrix], Original ATen: [aten.view, aten.permute, aten.unsqueeze, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:5
            extern_kernels.bmm(buf6, arg1_1, out=buf7)
            del arg1_1
            del buf6
            buf8 = empty_strided_cuda((49, 3024, 3), (9072, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [einsum_2, rot_matrix], Original ATen: [aten.unsqueeze, aten.view, aten.permute, aten.bmm]
            # [Provenance debug handles] extern_kernels.bmm:6
            extern_kernels.bmm(arg2_1, reinterpret_tensor(buf7, (49, 3, 3), (9, 1, 3), 0), out=buf8)
            del arg2_1
            del buf7
            buf9 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [einsum_2, true_aligned_coords], Original ATen: [aten.view, aten.permute, aten.add]
            # [Provenance debug handles] triton_poi_fused_add_permute_view_1:7
            stream0 = get_raw_stream(0)
            triton_poi_fused_add_permute_view_1.run(buf9, arg3_1, 444528, stream=stream0)
            del arg3_1
        return (buf9, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((49, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((49, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((49, 3024, 3), (9072, 3, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((49, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
