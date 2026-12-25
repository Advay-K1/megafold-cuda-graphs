# AOT ID: ['79_forward']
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


# kernel path: /tmp/mf_real_inductor_3857048/lg/clglscb2akslxmn7tltaxalwljgnm3kff3wbojch5pkj5b7trozx.py
# Topologically Sorted Source Nodes: [t, row_indices, col_indices, t_1, getitem, getitem_1, t_2, broadcast_tensors, pack, pack_1, mul, rowcol_indices], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   broadcast_tensors => expand, expand_1
#   col_indices => view_2
#   getitem => slice_1
#   getitem_1 => slice_2
#   mul => mul
#   pack => clone, view_3
#   pack_1 => clone_2, view_4
#   row_indices => view_1
#   rowcol_indices => add
#   t => view
#   t_1 => constant_pad_nd
#   t_2 => cat
# Graph fragment:
#   %primals_1 : Tensor "i64[1, 3024][3024, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %view : Tensor "i64[1, 112, 27][3024, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_1, [1, 112, 27]), kwargs = {})
#   %view_1 : Tensor "i64[1, 112, 27, 1][3024, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 112, 27, 1]), kwargs = {})
#   %view_2 : Tensor "i64[1, 112, 1, 27][3024, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 112, 1, 27]), kwargs = {})
#   %constant_pad_nd : Tensor "i64[1, 113, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_2, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "i64[1, 112, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "i64[1, 112, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 1, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "i64[1, 112, 1, 54][6048, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], -1), kwargs = {})
#   %expand : Tensor "i64[1, 112, 27, 54][3024, 27, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_1, [1, 112, 27, 54]), kwargs = {})
#   %expand_1 : Tensor "i64[1, 112, 27, 54][6048, 54, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%cat, [1, 112, 27, 54]), kwargs = {})
#   %clone : Tensor "i64[1, 112, 27, 54][163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_3 : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 163296]), kwargs = {})
#   %clone_2 : Tensor "i64[1, 112, 27, 54][163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {memory_format: torch.contiguous_format})
#   %view_4 : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 163296]), kwargs = {})
#   %mul : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, 384), kwargs = {})
#   %add : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_4, %mul), kwargs = {})
#   return %add
triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_0 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2661120}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 163296
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp23 = tl.load(in_ptr0 + (x0 // 54), xmask, eviction_policy='evict_last')
    tmp0 = (x0 % 54)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 27, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = (-1) + (x0 // 1458)
    tmp6 = tl.full([1], 0, tl.int64)
    tmp7 = tmp5 >= tmp6
    tmp8 = tmp7 & tmp4
    tmp9 = tl.load(in_ptr0 + ((-27) + 27*(x0 // 1458) + ((x0 % 54))), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp4, tmp9, tmp10)
    tmp12 = tmp0 >= tmp3
    tmp13 = tl.full([1], 54, tl.int64)
    tmp14 = tmp0 < tmp13
    tmp15 = x0 // 1458
    tmp16 = tl.full([1], 0, tl.int64)
    tmp17 = tmp15 >= tmp16
    tmp18 = tmp17 & tmp12
    tmp19 = tl.load(in_ptr0 + (27*(x0 // 1458) + ((-27) + ((x0 % 54)))), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp12, tmp19, tmp20)
    tmp22 = tl.where(tmp4, tmp11, tmp21)
    tmp24 = tl.full([1], 384, tl.int64)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tl.store(out_ptr0 + (x0), tmp26, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/fh/cfhoita4llzicmtqboiwc3rulija6nmxwmjzlrverfdaeikm3xls.py
# Topologically Sorted Source Nodes: [t, row_indices, col_indices, t_1, getitem, getitem_1, t_2, broadcast_tensors, pack, pack_1, mul, rowcol_indices, rowcol_indices_1, pack_2, pairwise_repr_cond, unpack, atompair_feats], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add, aten.unsqueeze, aten.gather]
# Source node to ATen node mapping:
#   atompair_feats => add_1
#   broadcast_tensors => expand, expand_1
#   col_indices => view_2
#   getitem => slice_1
#   getitem_1 => slice_2
#   mul => mul
#   pack => clone, view_3
#   pack_1 => clone_2, view_4
#   pack_2 => view_5
#   pairwise_repr_cond => gather
#   row_indices => view_1
#   rowcol_indices => add
#   rowcol_indices_1 => expand_2, unsqueeze
#   t => view
#   t_1 => constant_pad_nd
#   t_2 => cat
#   unpack => view_6
# Graph fragment:
#   %add : Tensor "i64[1, 163296][163296, 1]cuda:0" = PlaceHolder[target=add]
#   %primals_2 : Tensor "f32[1, 384, 384, 16][2359296, 6144, 16, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %view : Tensor "i64[1, 112, 27][3024, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_1, [1, 112, 27]), kwargs = {})
#   %view_1 : Tensor "i64[1, 112, 27, 1][3024, 27, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 112, 27, 1]), kwargs = {})
#   %view_2 : Tensor "i64[1, 112, 1, 27][3024, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 112, 1, 27]), kwargs = {})
#   %constant_pad_nd : Tensor "i64[1, 113, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%view_2, [0, 0, 0, 0, 1, 0], 0.0), kwargs = {})
#   %slice_1 : Tensor "i64[1, 112, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "i64[1, 112, 1, 27][3051, 27, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, 1, 1, 9223372036854775807), kwargs = {})
#   %cat : Tensor "i64[1, 112, 1, 54][6048, 54, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_1, %slice_2], -1), kwargs = {})
#   %expand : Tensor "i64[1, 112, 27, 54][3024, 27, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_1, [1, 112, 27, 54]), kwargs = {})
#   %expand_1 : Tensor "i64[1, 112, 27, 54][6048, 54, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%cat, [1, 112, 27, 54]), kwargs = {})
#   %clone : Tensor "i64[1, 112, 27, 54][163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_3 : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 163296]), kwargs = {})
#   %clone_2 : Tensor "i64[1, 112, 27, 54][163296, 1458, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {memory_format: torch.contiguous_format})
#   %view_4 : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 163296]), kwargs = {})
#   %mul : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, 384), kwargs = {})
#   %add : Tensor "i64[1, 163296][163296, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_4, %mul), kwargs = {})
#   %unsqueeze : Tensor "i64[1, 163296, 1][163296, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add, 2), kwargs = {})
#   %expand_2 : Tensor "i64[1, 163296, 16][163296, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 16]), kwargs = {})
#   %view_5 : Tensor "f32[1, 147456, 16][2359296, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_2, [1, -1, 16]), kwargs = {})
#   %gather : Tensor "f32[1, 163296, 16][2612736, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%view_5, 1, %expand_2), kwargs = {})
#   %view_6 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%gather, [1, 112, 27, 54, 16]), kwargs = {})
#   %add_1 : Tensor "f32[1, 112, 27, 54, 16][2612736, 23328, 864, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_6, %primals_3), kwargs = {})
#   return %add_1
triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_slice_unsqueeze_view_1 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_slice_unsqueeze_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_slice_unsqueeze_view_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_slice_unsqueeze_view_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2612736
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 16
    x0 = (xindex % 16)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x2), xmask)
    tmp1 = tl.full([XBLOCK], 147456, tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 147456)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 147456")
    tmp6 = tl.load(in_ptr1 + (x0 + 16*tmp4), xmask)
    tmp8 = tmp6 + tmp7
    tl.store(out_ptr0 + (x2), tmp8, xmask)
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
        assert_size_stride(primals_1, (1, 3024), (3024, 1))
        assert_size_stride(primals_2, (1, 384, 384, 16), (2359296, 6144, 16, 1))
        assert_size_stride(primals_3, (1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 163296), (163296, 1), torch.int64)
            # Topologically Sorted Source Nodes: [t, row_indices, col_indices, t_1, getitem, getitem_1, t_2, broadcast_tensors, pack, pack_1, mul, rowcol_indices], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_0:1
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_mul_slice_view_0.run(primals_1, buf0, 163296, stream=stream0)
            del primals_1
            buf1 = empty_strided_cuda((1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [t, row_indices, col_indices, t_1, getitem, getitem_1, t_2, broadcast_tensors, pack, pack_1, mul, rowcol_indices, rowcol_indices_1, pack_2, pairwise_repr_cond, unpack, atompair_feats], Original ATen: [aten.view, aten.constant_pad_nd, aten.slice, aten.cat, aten.expand, aten.clone, aten._unsafe_view, aten.mul, aten.add, aten.unsqueeze, aten.gather]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_slice_unsqueeze_view_1:2
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_constant_pad_nd_expand_gather_mul_slice_unsqueeze_view_1.run(buf0, primals_2, primals_3, buf1, 2612736, stream=stream0)
            del primals_2
            del primals_3
        return (buf1, reinterpret_tensor(buf0, (1, 163296, 1), (163296, 1, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 3024), (3024, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((1, 384, 384, 16), (2359296, 6144, 16, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((1, 112, 27, 54, 16), (2612736, 23328, 864, 16, 1), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([primals_1, primals_2, primals_3])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
