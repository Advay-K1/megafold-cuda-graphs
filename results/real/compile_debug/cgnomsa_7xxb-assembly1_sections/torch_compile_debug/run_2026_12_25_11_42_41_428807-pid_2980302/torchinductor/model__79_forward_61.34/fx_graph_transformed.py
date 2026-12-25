class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[1, 2891]", primals_2: "f32[1, 384, 384, 16]", primals_3: "f32[1, 108, 27, 54, 16]"):
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "i64[1, 2916]" = torch.ops.aten.constant_pad_nd.default(primals_1, [0, 25], 0.0);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view: "i64[1, 108, 27]" = torch.ops.aten.reshape.default(constant_pad_nd, [1, 108, 27]);  constant_pad_nd = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2515 in torch_dynamo_resume_in_forward_at_2510, code: row_indices = rearrange(row_indices, "b n w -> b n w 1", w=w)
        view_1: "i64[1, 108, 27, 1]" = torch.ops.aten.reshape.default(view, [1, 108, 27, 1])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2516 in torch_dynamo_resume_in_forward_at_2510, code: col_indices = rearrange(col_indices, "b n w -> b n 1 w", w=w)
        view_2: "i64[1, 108, 1, 27]" = torch.ops.aten.reshape.default(view, [1, 108, 1, 27]);  view = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_1: "i64[1, 109, 1, 27]" = torch.ops.aten.constant_pad_nd.default(view_2, [0, 0, 0, 0, 1, 0], 0.0);  view_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        slice_1: "i64[1, 108, 1, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 0, -1)
        slice_2: "i64[1, 108, 1, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 1, 9223372036854775807);  constant_pad_nd_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        cat: "i64[1, 108, 1, 54]" = torch.ops.aten.cat.default([slice_1, slice_2], -1);  slice_1 = slice_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2519 in torch_dynamo_resume_in_forward_at_2510, code: row_indices, col_indices = torch.broadcast_tensors(row_indices, col_indices)
        expand: "i64[1, 108, 27, 54]" = torch.ops.aten.expand.default(view_1, [1, 108, 27, 54]);  view_1 = None
        expand_1: "i64[1, 108, 27, 54]" = torch.ops.aten.expand.default(cat, [1, 108, 27, 54]);  cat = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        clone: "i64[1, 108, 27, 54]" = torch.ops.aten.clone.default(expand, memory_format = torch.contiguous_format);  expand = None
        view_3: "i64[1, 157464]" = torch.ops.aten.reshape.default(clone, [1, 157464]);  clone = None
        clone_2: "i64[1, 108, 27, 54]" = torch.ops.aten.clone.default(expand_1, memory_format = torch.contiguous_format);  expand_1 = None
        view_4: "i64[1, 157464]" = torch.ops.aten.reshape.default(clone_2, [1, 157464]);  clone_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2526 in torch_dynamo_resume_in_forward_at_2510, code: rowcol_indices = col_indices + row_indices * pairwise_repr_cond.shape[2]
        mul: "i64[1, 157464]" = torch.ops.aten.mul.Tensor(view_3, 384);  view_3 = None
        add: "i64[1, 157464]" = torch.ops.aten.add.Tensor(view_4, mul);  view_4 = mul = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2527 in torch_dynamo_resume_in_forward_at_2510, code: rowcol_indices = repeat(
        unsqueeze: "i64[1, 157464, 1]" = torch.ops.aten.unsqueeze.default(add, 2);  add = None
        expand_2: "i64[1, 157464, 16]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 16])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_5: "f32[1, 147456, 16]" = torch.ops.aten.reshape.default(primals_2, [1, -1, 16]);  primals_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2532 in torch_dynamo_resume_in_forward_at_2510, code: pairwise_repr_cond = pairwise_repr_cond.gather(1, rowcol_indices)
        gather: "f32[1, 157464, 16]" = torch.ops.aten.gather.default(view_5, 1, expand_2);  view_5 = expand_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view_6: "f32[1, 108, 27, 54, 16]" = torch.ops.aten.reshape.default(gather, [1, 108, 27, 54, 16]);  gather = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2535 in torch_dynamo_resume_in_forward_at_2510, code: atompair_feats = pairwise_repr_cond + atompair_feats
        add_1: "f32[1, 108, 27, 54, 16]" = torch.ops.aten.add.Tensor(view_6, primals_3);  view_6 = primals_3 = None
        return (add_1, unsqueeze)
        