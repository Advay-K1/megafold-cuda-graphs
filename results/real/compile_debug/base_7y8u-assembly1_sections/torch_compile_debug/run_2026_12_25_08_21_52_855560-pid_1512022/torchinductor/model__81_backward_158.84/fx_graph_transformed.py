class GraphModule(torch.nn.Module):
    def forward(self, tangents_1: "f32[4, 117, 27, 54, 16]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2552 in torch_dynamo_resume_in_forward_at_2538, code: atompair_feats = atompair_feats + atom_repr_cond_col[..., None, :, :]
        sum_1: "f32[4, 117, 1, 54, 16]" = torch.ops.aten.sum.dim_IntList(tangents_1, [2], True)
        squeeze: "f32[4, 117, 54, 16]" = torch.ops.aten.squeeze.dim(sum_1, 2);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2551 in torch_dynamo_resume_in_forward_at_2538, code: atompair_feats = atompair_feats + atom_repr_cond_row[..., None, :]
        sum_2: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.sum.dim_IntList(tangents_1, [0], True)
        sum_3: "f32[4, 117, 27, 1, 16]" = torch.ops.aten.sum.dim_IntList(tangents_1, [3], True);  tangents_1 = None
        squeeze_1: "f32[4, 117, 27, 16]" = torch.ops.aten.squeeze.dim(sum_3, 3);  sum_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        slice_3: "f32[4, 117, 27, 16]" = torch.ops.aten.slice.Tensor(squeeze, 2, 0, 27)
        slice_4: "f32[4, 117, 27, 16]" = torch.ops.aten.slice.Tensor(squeeze, 2, 27, 54);  squeeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        full_default: "f32[4, 118, 27, 16]" = torch.ops.aten.full.default([4, 118, 27, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # No stacktrace found for following nodes
        slice_scatter_default: "f32[4, 118, 27, 16]" = torch.ops.aten.slice_scatter.default(full_default, slice_4, 1, 1, 9223372036854775807);  slice_4 = None
        slice_scatter_default_1: "f32[4, 118, 27, 16]" = torch.ops.aten.slice_scatter.default(full_default, slice_3, 1, 0, -1);  full_default = slice_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        add_2: "f32[4, 118, 27, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default, slice_scatter_default_1);  slice_scatter_default = slice_scatter_default_1 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_2: "f32[4, 117, 27, 16]" = torch.ops.aten.constant_pad_nd.default(add_2, [0, 0, 0, 0, -1, 0]);  add_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2541 in torch_dynamo_resume_in_forward_at_2538, code: atom_repr_cond_row, atom_repr_cond_col = atom_repr_cond.chunk(2, dim=-1)
        cat_1: "f32[4, 117, 27, 32]" = torch.ops.aten.cat.default([squeeze_1, constant_pad_nd_2], 3);  squeeze_1 = constant_pad_nd_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view_1: "f32[4, 3159, 32]" = torch.ops.aten.reshape.default(cat_1, [4, 3159, 32]);  cat_1 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_3: "f32[4, 3136, 32]" = torch.ops.aten.constant_pad_nd.default(view_1, [0, 0, 0, -23]);  view_1 = None
        return (constant_pad_nd_3, sum_2)
        