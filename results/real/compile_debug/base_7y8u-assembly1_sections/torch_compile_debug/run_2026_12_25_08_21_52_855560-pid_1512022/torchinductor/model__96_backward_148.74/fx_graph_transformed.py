class GraphModule(torch.nn.Module):
    def forward(self, unsqueeze: "i64[1, 170586, 1]", tangents_1: "f32[1, 117, 27, 54, 16]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view_7: "f32[1, 170586, 16]" = torch.ops.aten.reshape.default(tangents_1, [1, 170586, 16])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2532 in torch_dynamo_resume_in_forward_at_2510, code: pairwise_repr_cond = pairwise_repr_cond.gather(1, rowcol_indices)
        full_default: "f32[1, 147456, 16]" = torch.ops.aten.full.default([1, 147456, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2527 in torch_dynamo_resume_in_forward_at_2510, code: rowcol_indices = repeat(
        expand_2: "i64[1, 170586, 16]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 16]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2532 in torch_dynamo_resume_in_forward_at_2510, code: pairwise_repr_cond = pairwise_repr_cond.gather(1, rowcol_indices)
        scatter_add: "f32[1, 147456, 16]" = torch.ops.aten.scatter_add.default(full_default, 1, expand_2, view_7);  full_default = expand_2 = view_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_8: "f32[1, 384, 384, 16]" = torch.ops.aten.reshape.default(scatter_add, [1, 384, 384, 16]);  scatter_add = None
        return (None, view_8, tangents_1)
        