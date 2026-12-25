class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[768, 128]", primals_2: "f32[4, 3136, 128]", primals_3: "i64[1, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2243 in forward, code: atom_feats = self.proj(atom_feats)
        permute: "f32[128, 768]" = torch.ops.aten.permute.default(primals_1, [1, 0])
        view: "f32[12544, 128]" = torch.ops.aten.reshape.default(primals_2, [12544, 128]);  primals_2 = None
        mm: "f32[12544, 768]" = torch.ops.aten.mm.default(view, permute);  permute = None
        view_1: "f32[4, 3136, 768]" = torch.ops.aten.reshape.default(mm, [4, 3136, 768]);  mm = None
        relu: "f32[4, 3136, 768]" = torch.ops.aten.relu.default(view_1);  view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:496 in sum_pool_with_lens, code: mask = lens > 0
        gt: "b8[1, 384]" = torch.ops.aten.gt.Scalar(primals_3, 0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:498 in sum_pool_with_lens, code: lens.sum(dim=-1) <= seq_len
        sum_1: "i64[1]" = torch.ops.aten.sum.dim_IntList(primals_3, [-1])
        le: "b8[1]" = torch.ops.aten.le.Scalar(sum_1, 3136);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:499 in sum_pool_with_lens, code: ).all(), (
        logical_not: "b8[1]" = torch.ops.aten.logical_not.default(le);  le = None
        any_1: "b8[]" = torch.ops.aten.any.dims(logical_not);  logical_not = None
        logical_not_1: "b8[]" = torch.ops.aten.logical_not.default(any_1);  any_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:497 in sum_pool_with_lens, code: assert (
        _assert_async = torch.ops.aten._assert_async.msg(logical_not_1, 'One of the lengths given exceeds the total sequence length of the features passed in.');  logical_not_1 = _assert_async = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:503 in sum_pool_with_lens, code: cumsum_feats = feats.cumsum(dim=1)
        cumsum: "f32[4, 3136, 768]" = torch.ops.aten.cumsum.default(relu, 1)
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[4, 3137, 768]" = torch.ops.aten.constant_pad_nd.default(cumsum, [0, 0, 1, 0], 0.0);  cumsum = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:506 in sum_pool_with_lens, code: cumsum_indices = lens.cumsum(dim=1)
        cumsum_1: "i64[1, 384]" = torch.ops.aten.cumsum.default(primals_3, 1)
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_1: "i64[1, 385]" = torch.ops.aten.constant_pad_nd.default(cumsum_1, [1, 0], 0.0);  cumsum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:511 in sum_pool_with_lens, code: cumsum_indices = repeat(cumsum_indices, "b n -> b n d", d=cumsum_feats.shape[-1])
        unsqueeze: "i64[1, 385, 1]" = torch.ops.aten.unsqueeze.default(constant_pad_nd_1, 2)
        expand: "i64[1, 385, 768]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 768]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:512 in sum_pool_with_lens, code: sel_cumsum = cumsum_feats.gather(-2, cumsum_indices)
        gather: "f32[1, 385, 768]" = torch.ops.aten.gather.default(constant_pad_nd, -2, expand);  constant_pad_nd = expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:515 in sum_pool_with_lens, code: summed = sel_cumsum[:, 1:] - sel_cumsum[:, :-1]
        slice_1: "f32[1, 384, 768]" = torch.ops.aten.slice.Tensor(gather, 1, 1, 9223372036854775807)
        slice_2: "f32[1, 384, 768]" = torch.ops.aten.slice.Tensor(gather, 1, 0, -1);  gather = None
        sub: "f32[1, 384, 768]" = torch.ops.aten.sub.Tensor(slice_1, slice_2);  slice_1 = slice_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:478 in mean_pool_with_lens, code: avg = summed / lens.clamp(min=1).unsqueeze(-1)
        clamp_min: "i64[1, 384]" = torch.ops.aten.clamp_min.default(primals_3, 1)
        unsqueeze_1: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(clamp_min, -1);  clamp_min = None
        div: "f32[1, 384, 768]" = torch.ops.aten.div.Tensor(sub, unsqueeze_1);  sub = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:479 in mean_pool_with_lens, code: avg = avg.masked_fill(~mask.unsqueeze(-1), 0.0)
        unsqueeze_2: "b8[1, 384, 1]" = torch.ops.aten.unsqueeze.default(gt, -1);  gt = None
        bitwise_not: "b8[1, 384, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_2);  unsqueeze_2 = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[1, 384, 768]" = torch.ops.aten.where.self(bitwise_not, full_default, div);  full_default = div = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2243 in forward, code: atom_feats = self.proj(atom_feats)
        le_1: "b8[4, 3136, 768]" = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        return (where, primals_1, primals_3, view, constant_pad_nd_1, bitwise_not, le_1)
        