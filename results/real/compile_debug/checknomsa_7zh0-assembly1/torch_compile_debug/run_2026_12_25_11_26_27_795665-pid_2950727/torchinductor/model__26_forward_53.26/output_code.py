# AOT ID: ['26_forward']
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


# kernel path: /tmp/mf_real_inductor_3857048/gv/cgvis4shia6vynkaxsheljd2hjd5c7ocrqfj2b7mwyzqunk7w4r6.py
# Topologically Sorted Source Nodes: [, inductor_random, invert, masked_fill_], Original ATen: [aten.randn, aten.bitwise_not, aten.masked_fill]
# Source node to ATen node mapping:
#    => inductor_lookup_seed_default
#   inductor_random => inductor_random_default
#   invert => bitwise_not
#   masked_fill_ => full_default, where
# Graph fragment:
#   %inductor_seeds_default : Tensor "i64[1][1]cuda:0" = PlaceHolder[target=inductor_seeds_default]
#   %primals_2 : Tensor "b8[1, 16384][16384, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %inductor_random_default : Tensor "f32[1, 16384][16384, 1]cuda:0" = PlaceHolder[target=inductor_random_default]
#   %inductor_lookup_seed_default : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 0), kwargs = {})
#   %inductor_random_default : Tensor "f32[1, 16384][16384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([1, 16384], %inductor_lookup_seed_default, randn), kwargs = {})
#   %bitwise_not : Tensor "b8[1, 16384][16384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%primals_2,), kwargs = {})
#   %full_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[1, 16384][16384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_not, %full_default, %inductor_random_default), kwargs = {})
#   return %inductor_random_default,%where
triton_poi_fused_bitwise_not_masked_fill_randn_0 = async_compile.triton('triton_poi_fused_bitwise_not_masked_fill_randn_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*i1', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_bitwise_not_masked_fill_randn_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 147456}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_bitwise_not_masked_fill_randn_0(in_out_ptr0, in_ptr0, in_ptr1, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp3 = tl.load(in_ptr1 + (x0), None).to(tl.int1)
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = x0
    tmp2 = tl.randn(tmp0, (tmp1).to(tl.uint32))
    tmp4 = tmp3 == 0
    tmp5 = -3.4028234663852886e+38
    tmp6 = tl.where(tmp4, tmp5, tmp2)
    tl.store(in_out_ptr0 + (x0), tmp6, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/uv/cuvcosum6wb6catxbdckvj64p6bxlwklody5gud4oknwzkwbcmpp.py
# Topologically Sorted Source Nodes: [msa_mask, has_msa, type_1, num_true_in_msa_mask], Original ATen: [aten.gather, aten.any, aten._to_copy, aten.sum]
# Source node to ATen node mapping:
#   has_msa => any_1
#   msa_mask => gather_1
#   num_true_in_msa_mask => sum_1
#   type_1 => convert_element_type_8
# Graph fragment:
#   %getitem_1 : Tensor "i64[1, 16000][16000, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %primals_2 : Tensor "b8[1, 16384][16384, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %gather_1 : Tensor "b8[1, 16000][16000, 1]cuda:0" = PlaceHolder[target=gather_1]
#   %gather_1 : Tensor "b8[1, 16000][16000, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.gather.default](args = (%primals_2, 1, %getitem_1), kwargs = {})
#   %any_1 : Tensor "b8[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%gather_1, 1), kwargs = {})
#   %convert_element_type_8 : Tensor "bf16[1, 16000][16000, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gather_1, torch.bfloat16), kwargs = {})
#   %sum_1 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type_8, [1]), kwargs = {dtype: torch.float32})
#   return %gather_1,%buf8,%buf20
triton_red_fused__to_copy_any_gather_sum_1 = async_compile.triton('triton_red_fused__to_copy_any_gather_sum_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i1', 'out_ptr0': '*i1', 'out_ptr1': '*i1', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_any_gather_sum_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 2, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__to_copy_any_gather_sum_1(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 2
    r0_numel = 8000
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp10 = tl.full([XBLOCK, R0_BLOCK], False, tl.int1)
    _tmp16 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 8000*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 16384, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 16384)) | ~(r0_mask & xmask), "index out of bounds: 0 <= tmp4 < 16384")
        tmp6 = tl.load(in_ptr1 + (tmp4), r0_mask & xmask, eviction_policy='evict_last').to(tl.int1)
        tmp7 = tmp6.to(tl.int64)
        tmp8 = (tmp7 != 0)
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp11 = _tmp10 | tmp9
        _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
        tmp13 = tmp6.to(tl.float32)
        tmp14 = tmp13.to(tl.float32)
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
        tl.store(out_ptr0 + (r0_1 + 8000*x0), tmp6, r0_mask & xmask)
    tmp12 = _tmp10.to(tl.int8)
    tmp10 = triton_helpers.any(tmp12, 1)[:, None]
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    tl.store(out_ptr1 + (x0), tmp10, xmask)
    tl.store(out_ptr2 + (x0), tmp16, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/tf/ctfx2rdulrwg7m6yn3ufnfd6sulv5dnfavemtfyszvdcmkjrplxw.py
# Topologically Sorted Source Nodes: [has_msa], Original ATen: [aten.any]
# Source node to ATen node mapping:
#   has_msa => any_1
# Graph fragment:
#   %buf8 : Tensor "b8[1, 2][2, 1]cuda:0" = PlaceHolder[target=buf8]
#   %any_1 : Tensor "b8[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%gather_1, 1), kwargs = {})
#   return %any_1
triton_per_fused_any_2 = async_compile.triton('triton_per_fused_any_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 2},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'out_ptr0': '*i1', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_any_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 0}}
)
@triton.jit
def triton_per_fused_any_2(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), None).to(tl.int1)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = triton_helpers.any(tmp1, 1)[:, None].to(tl.int1)
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp3, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/4a/c4anqbiui7zmao2tvebkud43egwn3xc2bb5s5xvtkokpwm64bzds.py
# Topologically Sorted Source Nodes: [pack, msa_indices, msa, unpack, pack_1, additional_msa_indices, additional_msa_feats, unpack_1, msa_1, msa_2], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.gather, aten.cat, aten._to_copy]
# Source node to ATen node mapping:
#   additional_msa_feats => gather_2
#   additional_msa_indices => expand_1
#   msa => gather
#   msa_1 => cat
#   msa_2 => convert_element_type
#   msa_indices => expand, unsqueeze
#   pack => view
#   pack_1 => view_2
#   unpack => view_1
#   unpack_1 => view_3
# Graph fragment:
#   %getitem_1 : Tensor "i64[1, 16000][16000, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %primals_1 : Tensor "f32[1, 16384, 384, 32][201326592, 12288, 32, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_3 : Tensor "f32[1, 16384, 384, 2][12582912, 768, 2, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %view : Tensor "f32[1, 16384, 12288][201326592, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_1, [1, 16384, -1]), kwargs = {})
#   %unsqueeze : Tensor "i64[1, 16000, 1][16000, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 2), kwargs = {})
#   %expand : Tensor "i64[1, 16000, 12288][16000, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 12288]), kwargs = {})
#   %gather : Tensor "f32[1, 16000, 12288][196608000, 12288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%view, 1, %expand), kwargs = {})
#   %view_1 : Tensor "f32[1, 16000, 384, 32][196608000, 12288, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%gather, [1, 16000, 384, 32]), kwargs = {})
#   %view_2 : Tensor "f32[1, 16384, 768][12582912, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_3, [1, 16384, -1]), kwargs = {})
#   %expand_1 : Tensor "i64[1, 16000, 768][16000, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [-1, -1, 768]), kwargs = {})
#   %gather_2 : Tensor "f32[1, 16000, 768][12288000, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%view_2, 1, %expand_1), kwargs = {})
#   %view_3 : Tensor "f32[1, 16000, 384, 2][12288000, 768, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%gather_2, [1, 16000, 384, 2]), kwargs = {})
#   %cat : Tensor "f32[1, 16000, 384, 34][208896000, 13056, 34, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_1, %view_3], -1), kwargs = {})
#   %convert_element_type : Tensor "bf16[1, 16000, 384, 34][208896000, 13056, 34, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%cat, torch.bfloat16), kwargs = {})
#   return %convert_element_type
triton_poi_fused__to_copy_cat_expand_gather_unsqueeze_view_3 = async_compile.triton('triton_poi_fused__to_copy_cat_expand_gather_unsqueeze_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 268435456}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_cat_expand_gather_unsqueeze_view_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_cat_expand_gather_unsqueeze_view_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 208896000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 34)
    x2 = xindex // 13056
    x1 = ((xindex // 34) % 384)
    x3 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 32, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x2), tmp4, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.full([XBLOCK], 16384, tl.int32)
    tmp7 = tmp5 + tmp6
    tmp8 = tmp5 < 0
    tmp9 = tl.where(tmp8, tmp7, tmp5)
    tl.device_assert(((0 <= tl.broadcast_to(tmp9, [XBLOCK])) & (tl.broadcast_to(tmp9, [XBLOCK]) < 16384)) | ~(tmp4), "index out of bounds: 0 <= tl.broadcast_to(tmp9, [XBLOCK]) < 16384")
    tmp11 = tl.load(in_ptr1 + (32*x1 + 12288*tmp9 + (x0)), tmp4, eviction_policy='evict_last', other=0.0)
    tmp12 = tmp0 >= tmp3
    tmp13 = tl.full([1], 34, tl.int64)
    tmp14 = tmp0 < tmp13
    tmp15 = tl.load(in_ptr0 + (x2), tmp12, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.full([XBLOCK], 16384, tl.int32)
    tmp17 = tmp15 + tmp16
    tmp18 = tmp15 < 0
    tmp19 = tl.where(tmp18, tmp17, tmp15)
    tl.device_assert(((0 <= tl.broadcast_to(tmp19, [XBLOCK])) & (tl.broadcast_to(tmp19, [XBLOCK]) < 16384)) | ~(tmp12), "index out of bounds: 0 <= tl.broadcast_to(tmp19, [XBLOCK]) < 16384")
    tmp21 = tl.load(in_ptr2 + (2*x1 + 768*tmp19 + ((-32) + x0)), tmp12, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp4, tmp11, tmp21)
    tmp23 = tmp22.to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp23, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/4p/c4piq3aksklxs464d44gwon43uincl63dqi55tkybibyfgqegy4q.py
# Topologically Sorted Source Nodes: [msa_2], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   msa_2 => convert_element_type_1
# Graph fragment:
#   %primals_4 : Tensor "f32[64, 34][34, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %convert_element_type_1 : Tensor "bf16[64, 34][34, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_4, torch.bfloat16), kwargs = {})
#   return %convert_element_type_1
triton_poi_fused__to_copy_4 = async_compile.triton('triton_poi_fused__to_copy_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 17408}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/bd/cbdahdduhmabvhadsz7pr63t2udjhhjzpya4jk3npqtms7pzbzpy.py
# Topologically Sorted Source Nodes: [single_msa_feats], Original ATen: [aten._to_copy, aten.t]
# Source node to ATen node mapping:
#   single_msa_feats => convert_element_type_5, permute_1
# Graph fragment:
#   %primals_5 : Tensor "f32[64, 417][417, 1]cuda:0" = PlaceHolder[target=primals_5]
#   %convert_element_type_5 : Tensor "bf16[64, 417][417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_5, torch.bfloat16), kwargs = {})
#   %permute_1 : Tensor "bf16[417, 64][1, 417]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convert_element_type_5, [1, 0]), kwargs = {})
#   return %permute_1
triton_poi_fused__to_copy_t_5 = async_compile.triton('triton_poi_fused__to_copy_t_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_t_5', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 213504}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_t_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 26688
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/mm/cmmuih5dthenzfqirfbqojpvocbwc5tpkgqfaeq3b6g5n5pogbs2.py
# Topologically Sorted Source Nodes: [single_msa_feats], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   single_msa_feats => convert_element_type_4
# Graph fragment:
#   %primals_6 : Tensor "f32[1, 384, 417][160128, 417, 1]cuda:0" = PlaceHolder[target=primals_6]
#   %convert_element_type_4 : Tensor "bf16[1, 384, 417][160128, 417, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%primals_6, torch.bfloat16), kwargs = {})
#   return %convert_element_type_4
triton_poi_fused__to_copy_6 = async_compile.triton('triton_poi_fused__to_copy_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1281024}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 160128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ma/cmarinofrosbqtv4skagjwtdulpf6igj5pkuvuw2xkm7wkyxmdee.py
# Topologically Sorted Source Nodes: [msa_2, single_msa_feats, rearrange, msa_3], Original ATen: [aten._unsafe_view, aten.view, aten.add]
# Source node to ATen node mapping:
#   msa_2 => view_5
#   msa_3 => add
#   rearrange => view_8
#   single_msa_feats => view_7
# Graph fragment:
#   %mm_1 : Tensor "bf16[384, 64][64, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %mm : Tensor "bf16[6144000, 64][64, 1]cuda:0" = PlaceHolder[target=mm]
#   %view_5 : Tensor "bf16[1, 16000, 384, 64][393216000, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 16000, 384, 64]), kwargs = {})
#   %view_7 : Tensor "bf16[1, 384, 64][24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1, 384, 64]), kwargs = {})
#   %view_8 : Tensor "bf16[1, 1, 384, 64][24576, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_7, [1, 1, 384, 64]), kwargs = {})
#   %add : Tensor "bf16[1, 16000, 384, 64][393216000, 24576, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_8, %view_5), kwargs = {})
#   return %add
triton_poi_fused__unsafe_view_add_view_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_view_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 536870912}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*bf16', 'in_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_view_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2359345152}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_view_7(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 24576)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tl.load(in_out_ptr0 + (x2), None).to(tl.float32)
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/54/c54fygw7f5deitestnhlnl27qcfwfscpgkd34rrd5j2dkwhbud5v.py
# Topologically Sorted Source Nodes: [pairwise_repr], Original ATen: [aten.constant_pad_nd]
# Source node to ATen node mapping:
#   pairwise_repr => constant_pad_nd
# Graph fragment:
#   %primals_7 : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %constant_pad_nd : Tensor "f32[1, 384, 384, 128][18874368, 49152, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_7, [0, 0, 0, 0, 0, 0], 0.0), kwargs = {})
#   return %constant_pad_nd
triton_poi_fused_constant_pad_nd_8 = async_compile.triton('triton_poi_fused_constant_pad_nd_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_8', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 226492416}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18874368
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tl.store(out_ptr0 + (x0), tmp0, None)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/oj/cojn7lb67twjgbzrthwzbqq7lm6pwfrwsjx7fdcxltgfz22ks3gi.py
# Topologically Sorted Source Nodes: [mask], Original ATen: [aten.constant_pad_nd]
# Source node to ATen node mapping:
#   mask => constant_pad_nd_2
# Graph fragment:
#   %primals_8 : Tensor "b8[1, 384][384, 1]cuda:0" = PlaceHolder[target=primals_8]
#   %constant_pad_nd_2 : Tensor "b8[1, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%primals_8, [0, 0], 0.0), kwargs = {})
#   return %constant_pad_nd_2
triton_poi_fused_constant_pad_nd_9 = async_compile.triton('triton_poi_fused_constant_pad_nd_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 512}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_9', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1152}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_9(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /tmp/mf_real_inductor_3857048/ds/cdsmladk5bgbfcbdoasocvnap5hwjhigwa4jw3dkdbbuhzhrx3kn.py
# Topologically Sorted Source Nodes: [type_1, num_true_in_msa_mask], Original ATen: [aten._to_copy, aten.sum]
# Source node to ATen node mapping:
#   num_true_in_msa_mask => sum_1
#   type_1 => convert_element_type_8
# Graph fragment:
#   %buf20 : Tensor "f32[1, 2][2, 1]cuda:0" = PlaceHolder[target=buf20]
#   %convert_element_type_8 : Tensor "bf16[1, 16000][16000, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gather_1, torch.bfloat16), kwargs = {})
#   %sum_1 : Tensor "f32[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%convert_element_type_8, [1]), kwargs = {dtype: torch.float32})
#   return %sum_1
triton_per_fused__to_copy_sum_10 = async_compile.triton('triton_per_fused__to_copy_sum_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 2},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused__to_copy_sum_10', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'backend_hash': '180CC7DB595AA6A14894FCBC9892D2FDF6855A8F40CB06BADF3903486A3A6533', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'r0_': 2}}
)
@triton.jit
def triton_per_fused__to_copy_sum_10(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), None)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.sum(tmp1, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp3, None)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8 = args
        args.clear()
        assert_size_stride(primals_1, (1, 16384, 384, 32), (201326592, 12288, 32, 1))
        assert_size_stride(primals_2, (1, 16384), (16384, 1))
        assert_size_stride(primals_3, (1, 16384, 384, 2), (12582912, 768, 2, 1))
        assert_size_stride(primals_4, (64, 34), (34, 1))
        assert_size_stride(primals_5, (64, 417), (417, 1))
        assert_size_stride(primals_6, (1, 384, 417), (160128, 417, 1))
        assert_size_stride(primals_7, (1, 384, 384, 128), (18874368, 49152, 128, 1))
        assert_size_stride(primals_8, (1, 384), (384, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, ), (1, ), torch.int64)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            # [Provenance debug handles] aten.randint.low_out:1
            aten.randint.low_out(-9223372036854775808, 9223372036854775807, [1], out=buf0)
            buf1 = empty_strided_cuda((1, 16384), (16384, 1), torch.float32)
            buf2 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [, inductor_random, invert, masked_fill_], Original ATen: [aten.randn, aten.bitwise_not, aten.masked_fill]
            # [Provenance debug handles] triton_poi_fused_bitwise_not_masked_fill_randn_0:2
            stream0 = get_raw_stream(0)
            triton_poi_fused_bitwise_not_masked_fill_randn_0.run(buf2, buf0, primals_2, 0, 16384, stream=stream0)
            del buf0
            # Topologically Sorted Source Nodes: [invert, masked_fill_, topk], Original ATen: [aten.bitwise_not, aten.masked_fill, aten.topk]
            # [Provenance debug handles] torch.ops.aten.topk.default:3
            buf3 = torch.ops.aten.topk.default(buf2, 16000)
            del buf2
            buf5 = buf3[1]
            assert_size_stride(buf5, (1, 16000), (16000, 1), 'torch.ops.aten.topk.default')
            assert_alignment(buf5, 16, 'torch.ops.aten.topk.default')
            del buf3
            buf6 = empty_strided_cuda((1, 16000), (16000, 1), torch.bool)
            buf8 = empty_strided_cuda((1, 2), (2, 1), torch.bool)
            buf20 = empty_strided_cuda((1, 2), (2, 1), torch.float32)
            # Topologically Sorted Source Nodes: [msa_mask, has_msa, type_1, num_true_in_msa_mask], Original ATen: [aten.gather, aten.any, aten._to_copy, aten.sum]
            # [Provenance debug handles] triton_red_fused__to_copy_any_gather_sum_1:4
            stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_any_gather_sum_1.run(buf5, primals_2, buf6, buf8, buf20, 2, 8000, stream=stream0)
            del primals_2
            buf9 = empty_strided_cuda((1, ), (1, ), torch.bool)
            # Topologically Sorted Source Nodes: [has_msa], Original ATen: [aten.any]
            # [Provenance debug handles] triton_per_fused_any_2:5
            stream0 = get_raw_stream(0)
            triton_per_fused_any_2.run(buf8, buf9, 1, 2, stream=stream0)
            del buf8
            buf10 = empty_strided_cuda((1, 16000, 384, 34), (208896000, 13056, 34, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [pack, msa_indices, msa, unpack, pack_1, additional_msa_indices, additional_msa_feats, unpack_1, msa_1, msa_2], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.gather, aten.cat, aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_cat_expand_gather_unsqueeze_view_3:6
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_cat_expand_gather_unsqueeze_view_3.run(buf5, primals_1, primals_3, buf10, 208896000, stream=stream0)
            del buf5
            del primals_1
            del primals_3
            buf11 = empty_strided_cuda((64, 34), (34, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [msa_2], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_4:7
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_4.run(primals_4, buf11, 2176, stream=stream0)
            del primals_4
            buf12 = empty_strided_cuda((6144000, 64), (64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [pack, msa_indices, msa, unpack, pack_1, additional_msa_indices, additional_msa_feats, unpack_1, msa_1, msa_2], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.gather, aten.cat, aten._to_copy, aten.t, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:8
            extern_kernels.mm(reinterpret_tensor(buf10, (6144000, 34), (34, 1), 0), reinterpret_tensor(buf11, (34, 64), (1, 34), 0), out=buf12)
            del buf11
            buf13 = empty_strided_cuda((417, 64), (1, 417), torch.bfloat16)
            # Topologically Sorted Source Nodes: [single_msa_feats], Original ATen: [aten._to_copy, aten.t]
            # [Provenance debug handles] triton_poi_fused__to_copy_t_5:9
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_t_5.run(primals_5, buf13, 26688, stream=stream0)
            del primals_5
            buf14 = empty_strided_cuda((1, 384, 417), (160128, 417, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [single_msa_feats], Original ATen: [aten._to_copy]
            # [Provenance debug handles] triton_poi_fused__to_copy_6:10
            stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_6.run(primals_6, buf14, 160128, stream=stream0)
            del primals_6
            buf15 = empty_strided_cuda((384, 64), (64, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [single_msa_feats], Original ATen: [aten._to_copy, aten.view, aten.mm]
            # [Provenance debug handles] extern_kernels.mm:11
            extern_kernels.mm(reinterpret_tensor(buf14, (384, 417), (417, 1), 0), buf13, out=buf15)
            buf16 = reinterpret_tensor(buf12, (1, 16000, 384, 64), (393216000, 24576, 64, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [msa_2, single_msa_feats, rearrange, msa_3], Original ATen: [aten._unsafe_view, aten.view, aten.add]
            # [Provenance debug handles] triton_poi_fused__unsafe_view_add_view_7:12
            stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_view_7.run(buf16, buf15, 393216000, stream=stream0)
            del buf15
            buf17 = empty_strided_cuda((1, 384, 384, 128), (18874368, 49152, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [pairwise_repr], Original ATen: [aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_constant_pad_nd_8:13
            stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_8.run(primals_7, buf17, 18874368, stream=stream0)
            del primals_7
            buf18 = empty_strided_cuda((1, 384), (384, 1), torch.bool)
            # Topologically Sorted Source Nodes: [mask], Original ATen: [aten.constant_pad_nd]
            # [Provenance debug handles] triton_poi_fused_constant_pad_nd_9:14
            stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_9.run(primals_8, buf18, 384, stream=stream0)
            del primals_8
            buf21 = empty_strided_cuda((1, ), (1, ), torch.float32)
            # Topologically Sorted Source Nodes: [type_1, num_true_in_msa_mask], Original ATen: [aten._to_copy, aten.sum]
            # [Provenance debug handles] triton_per_fused__to_copy_sum_10:15
            stream0 = get_raw_stream(0)
            triton_per_fused__to_copy_sum_10.run(buf20, buf21, 1, 2, stream=stream0)
            del buf20
        return (buf16, buf18, buf17, buf6, buf21, buf9, reinterpret_tensor(buf10, (6144000, 34), (34, 1), 0), reinterpret_tensor(buf14, (384, 417), (417, 1), 0), reinterpret_tensor(buf13, (64, 417), (417, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    primals_1 = rand_strided((1, 16384, 384, 32), (201326592, 12288, 32, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((1, 16384), (16384, 1), device='cuda:0', dtype=torch.bool)
    primals_3 = rand_strided((1, 16384, 384, 2), (12582912, 768, 2, 1), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((64, 34), (34, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((64, 417), (417, 1), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((1, 384, 417), (160128, 417, 1), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((1, 384, 384, 128), (18874368, 49152, 128, 1), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((1, 384), (384, 1), device='cuda:0', dtype=torch.bool)
    fn = lambda: call([primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
