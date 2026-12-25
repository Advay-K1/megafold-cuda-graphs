class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 117, 27, 54, 16]", primals_2: "f32[1, 117, 27, 54, 16]", primals_3: "i64[1, 3136]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2556 in torch_dynamo_resume_in_forward_at_2556, code: atompair_feats = self.atompair_feats_mlp(atompair_feats) + atompair_feats
        add: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.add.Tensor(primals_1, primals_2);  primals_1 = primals_2 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "i64[1, 3159]" = torch.ops.aten.constant_pad_nd.default(primals_3, [0, 23], 0.0);  primals_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view: "i64[1, 117, 27]" = torch.ops.aten.reshape.default(constant_pad_nd, [1, 117, 27]);  constant_pad_nd = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_1: "i64[1, 118, 27]" = torch.ops.aten.constant_pad_nd.default(view, [0, 0, 1, 0], 0.0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        slice_1: "i64[1, 117, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 0, -1)
        slice_2: "i64[1, 117, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 1, 9223372036854775807);  constant_pad_nd_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        cat: "i64[1, 117, 54]" = torch.ops.aten.cat.default([slice_1, slice_2], 2);  slice_1 = slice_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2572 in torch_dynamo_resume_in_forward_at_2556, code: atom_parent_ids_rows[..., None], atom_parent_ids_columns[..., None, :]
        unsqueeze: "i64[1, 117, 27, 1]" = torch.ops.aten.unsqueeze.default(view, 3);  view = None
        unsqueeze_1: "i64[1, 117, 1, 54]" = torch.ops.aten.unsqueeze.default(cat, 2);  cat = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2571 in torch_dynamo_resume_in_forward_at_2556, code: windowed_mask = torch.eq(
        eq: "b8[1, 117, 27, 54]" = torch.ops.aten.eq.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        return (eq, add)
        