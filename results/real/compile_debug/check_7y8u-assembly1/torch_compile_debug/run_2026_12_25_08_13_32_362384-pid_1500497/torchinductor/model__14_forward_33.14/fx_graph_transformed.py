class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[1, 3136]", primals_2: "i64[1, 3136, 3136]", primals_3: "f32[47, 128]", primals_4: "bf16[1, 3136, 128]", primals_5: "f32[11, 16]", primals_6: "bf16[1, 117, 27, 54, 16]", primals_7: "b8[1, 384, 4]", primals_8: "f32[1, 384, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8933 in torch_dynamo_resume_in_run_trunk_at_8905, code: atom_embeds = self.atom_embeds(atom_ids)
        embedding: "f32[1, 3136, 128]" = torch.ops.aten.embedding.default(primals_3, primals_1);  primals_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8934 in torch_dynamo_resume_in_run_trunk_at_8905, code: atom_feats = atom_feats + atom_embeds
        add: "f32[1, 3136, 128]" = torch.ops.aten.add.Tensor(primals_4, embedding);  primals_4 = embedding = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8939 in torch_dynamo_resume_in_run_trunk_at_8905, code: atompair_embeds = self.atompair_embeds(atompair_ids)
        embedding_1: "f32[1, 3136, 3136, 16]" = torch.ops.aten.embedding.default(primals_5, primals_2);  primals_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8941 in torch_dynamo_resume_in_run_trunk_at_8905, code: bond_mask = atompair_ids == 1
        eq: "b8[1, 3136, 3136]" = torch.ops.aten.eq.Scalar(primals_2, 1)
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[1, 3159, 3159, 16]" = torch.ops.aten.constant_pad_nd.default(embedding_1, [0, 0, 0, 23, 0, 23], 0.0);  embedding_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:83 in full_pairwise_repr_to_windowed, code: pairwise_repr = rearrange(
        view: "f32[1, 117, 27, 117, 27, 16]" = torch.ops.aten.reshape.default(constant_pad_nd, [1, 117, 27, 117, 27, 16]);  constant_pad_nd = None
        permute: "f32[1, 117, 117, 27, 27, 16]" = torch.ops.aten.permute.default(view, [0, 1, 3, 2, 4, 5]);  view = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_1: "f32[1, 117, 118, 27, 27, 16]" = torch.ops.aten.constant_pad_nd.default(permute, [0, 0, 0, 0, 0, 0, 1, 0], 0.0);  permute = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        slice_1: "f32[1, 117, 117, 27, 27, 16]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 2, 0, -1)
        slice_2: "f32[1, 117, 117, 27, 27, 16]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 2, 1, 9223372036854775807);  constant_pad_nd_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        cat: "f32[1, 117, 117, 27, 54, 16]" = torch.ops.aten.cat.default([slice_1, slice_2], -2);  slice_1 = slice_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:90 in full_pairwise_repr_to_windowed, code: n = torch.arange(pairwise_repr.shape[-4], device=device)
        iota: "i64[117]" = torch.ops.prims.iota.default(117, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:94 in full_pairwise_repr_to_windowed, code: pairwise_repr = pairwise_repr[..., n, n, :, :, :]
        index: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.index.Tensor(cat, [None, iota, iota]);  cat = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8948 in torch_dynamo_resume_in_run_trunk_at_8905, code: atompair_feats = atompair_feats + atompair_embeds
        add_1: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.add.Tensor(primals_6, index);  primals_6 = index = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_1: "f32[384, 384]" = torch.ops.aten.reshape.default(primals_8, [-1, 384]);  primals_8 = None
        clone: "f32[384, 384]" = torch.ops.aten.clone.default(view_1);  view_1 = None
        view_2: "b8[384, 4]" = torch.ops.aten.reshape.default(primals_7, [-1, 4]);  primals_7 = None
        clone_1: "b8[384, 4]" = torch.ops.aten.clone.default(view_2);  view_2 = None
        return (clone_1, clone, add, add_1, eq, primals_1, primals_2, iota)
        