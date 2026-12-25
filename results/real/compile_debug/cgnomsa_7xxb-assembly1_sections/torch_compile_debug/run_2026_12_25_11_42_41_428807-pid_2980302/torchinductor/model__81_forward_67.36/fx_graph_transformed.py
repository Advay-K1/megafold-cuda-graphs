class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[4, 2891, 32]", primals_2: "f32[1, 108, 27, 54, 16]"):
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[4, 2916, 32]" = torch.ops.aten.constant_pad_nd.default(primals_1, [0, 0, 0, 25], 0.0);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view: "f32[4, 108, 27, 32]" = torch.ops.aten.reshape.default(constant_pad_nd, [4, 108, 27, 32]);  constant_pad_nd = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2541 in torch_dynamo_resume_in_forward_at_2538, code: atom_repr_cond_row, atom_repr_cond_col = atom_repr_cond.chunk(2, dim=-1)
        split = torch.ops.aten.split.Tensor(view, 16, -1);  view = None
        getitem: "f32[4, 108, 27, 16]" = split[0]
        getitem_1: "f32[4, 108, 27, 16]" = split[1];  split = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_1: "f32[4, 109, 27, 16]" = torch.ops.aten.constant_pad_nd.default(getitem_1, [0, 0, 0, 0, 1, 0], 0.0);  getitem_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        slice_1: "f32[4, 108, 27, 16]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 0, -1)
        slice_2: "f32[4, 108, 27, 16]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 1, 9223372036854775807);  constant_pad_nd_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        cat: "f32[4, 108, 54, 16]" = torch.ops.aten.cat.default([slice_1, slice_2], 2);  slice_1 = slice_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2551 in torch_dynamo_resume_in_forward_at_2538, code: atompair_feats = atompair_feats + atom_repr_cond_row[..., None, :]
        unsqueeze: "f32[4, 108, 27, 1, 16]" = torch.ops.aten.unsqueeze.default(getitem, 3);  getitem = None
        add: "f32[4, 108, 27, 54, 16]" = torch.ops.aten.add.Tensor(primals_2, unsqueeze);  primals_2 = unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2552 in torch_dynamo_resume_in_forward_at_2538, code: atompair_feats = atompair_feats + atom_repr_cond_col[..., None, :, :]
        unsqueeze_1: "f32[4, 108, 1, 54, 16]" = torch.ops.aten.unsqueeze.default(cat, 2);  cat = None
        add_1: "f32[4, 108, 27, 54, 16]" = torch.ops.aten.add.Tensor(add, unsqueeze_1);  add = unsqueeze_1 = None
        return (add_1,)
        