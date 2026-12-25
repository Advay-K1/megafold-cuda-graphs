class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[1, 2891]", primals_2: "i64[1, 2891, 2891]", iota: "i64[108]", tangents_1: "f32[384, 384]", tangents_2: "f32[1, 2891, 128]", tangents_3: "f32[1, 108, 27, 54, 16]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_3: "f32[1, 384, 384]" = torch.ops.aten.reshape.default(tangents_1, [1, 384, 384]);  tangents_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8948 in torch_dynamo_resume_in_run_trunk_at_8905, code: atompair_feats = atompair_feats + atompair_embeds
        convert_element_type: "bf16[1, 108, 27, 54, 16]" = torch.ops.prims.convert_element_type.default(tangents_3, torch.bfloat16)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:94 in full_pairwise_repr_to_windowed, code: pairwise_repr = pairwise_repr[..., n, n, :, :, :]
        full_default: "f32[1, 108, 108, 27, 54, 16]" = torch.ops.aten.full.default([1, 108, 108, 27, 54, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index_put: "f32[1, 108, 108, 27, 54, 16]" = torch.ops.aten.index_put_.default(full_default, [None, iota, iota], tangents_3, True);  full_default = iota = tangents_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        slice_4: "f32[1, 108, 108, 27, 27, 16]" = torch.ops.aten.slice.Tensor(index_put, 4, 0, 27)
        slice_5: "f32[1, 108, 108, 27, 27, 16]" = torch.ops.aten.slice.Tensor(index_put, 4, 27, 54);  index_put = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        full_default_1: "f32[1, 108, 109, 27, 27, 16]" = torch.ops.aten.full.default([1, 108, 109, 27, 27, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # No stacktrace found for following nodes
        slice_scatter_default: "f32[1, 108, 109, 27, 27, 16]" = torch.ops.aten.slice_scatter.default(full_default_1, slice_5, 2, 1, 9223372036854775807);  slice_5 = None
        slice_scatter_default_1: "f32[1, 108, 109, 27, 27, 16]" = torch.ops.aten.slice_scatter.default(full_default_1, slice_4, 2, 0, -1);  full_default_1 = slice_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        add_2: "f32[1, 108, 109, 27, 27, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default, slice_scatter_default_1);  slice_scatter_default = slice_scatter_default_1 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_2: "f32[1, 108, 108, 27, 27, 16]" = torch.ops.aten.constant_pad_nd.default(add_2, [0, 0, 0, 0, 0, 0, -1, 0]);  add_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:83 in full_pairwise_repr_to_windowed, code: pairwise_repr = rearrange(
        permute_1: "f32[1, 108, 27, 108, 27, 16]" = torch.ops.aten.permute.default(constant_pad_nd_2, [0, 1, 3, 2, 4, 5]);  constant_pad_nd_2 = None
        clone_2: "f32[1, 108, 27, 108, 27, 16]" = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
        view_4: "f32[1, 2916, 2916, 16]" = torch.ops.aten.reshape.default(clone_2, [1, 2916, 2916, 16]);  clone_2 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_3: "f32[1, 2891, 2891, 16]" = torch.ops.aten.constant_pad_nd.default(view_4, [0, 0, 0, -25, 0, -25]);  view_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8939 in torch_dynamo_resume_in_run_trunk_at_8905, code: atompair_embeds = self.atompair_embeds(atompair_ids)
        eq_1: "b8[1, 2891, 2891]" = torch.ops.aten.eq.Scalar(primals_2, -1)
        unsqueeze: "b8[1, 2891, 2891, 1]" = torch.ops.aten.unsqueeze.default(eq_1, -1);  eq_1 = None
        full_default_3: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[1, 2891, 2891, 16]" = torch.ops.aten.where.self(unsqueeze, full_default_3, constant_pad_nd_3);  unsqueeze = constant_pad_nd_3 = None
        full_default_4: "f32[11, 16]" = torch.ops.aten.full.default([11, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index_put_1: "f32[11, 16]" = torch.ops.aten.index_put_.default(full_default_4, [primals_2], where, True);  full_default_4 = primals_2 = where = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8934 in torch_dynamo_resume_in_run_trunk_at_8905, code: atom_feats = atom_feats + atom_embeds
        convert_element_type_1: "bf16[1, 2891, 128]" = torch.ops.prims.convert_element_type.default(tangents_2, torch.bfloat16)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8933 in torch_dynamo_resume_in_run_trunk_at_8905, code: atom_embeds = self.atom_embeds(atom_ids)
        eq_2: "b8[1, 2891]" = torch.ops.aten.eq.Scalar(primals_1, -1)
        unsqueeze_1: "b8[1, 2891, 1]" = torch.ops.aten.unsqueeze.default(eq_2, -1);  eq_2 = None
        where_1: "f32[1, 2891, 128]" = torch.ops.aten.where.self(unsqueeze_1, full_default_3, tangents_2);  unsqueeze_1 = full_default_3 = tangents_2 = None
        full_default_6: "f32[47, 128]" = torch.ops.aten.full.default([47, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index_put_2: "f32[47, 128]" = torch.ops.aten.index_put_.default(full_default_6, [primals_1], where_1, True);  full_default_6 = primals_1 = where_1 = None
        return (None, None, index_put_2, convert_element_type_1, index_put_1, convert_element_type, None, view_3)
        