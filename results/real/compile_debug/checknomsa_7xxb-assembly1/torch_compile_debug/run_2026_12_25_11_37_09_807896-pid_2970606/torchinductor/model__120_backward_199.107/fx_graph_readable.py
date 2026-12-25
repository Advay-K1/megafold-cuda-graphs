class GraphModule(torch.nn.Module):
    def forward(self, getitem_1: "i64[49, 2891]", tangents_1: "f32[49, 2891, 3]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5492 in torch_dynamo_resume_in_optimally_permute_symmetric_atoms_at_5471, code: indices_permutation_expanded = indices_permutation[..., None].expand(-1, -1, 3)
        unsqueeze: "i64[49, 2891, 1]" = torch.ops.aten.unsqueeze.default(getitem_1, 2);  getitem_1 = None
        expand: "i64[49, 2891, 3]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 3]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5493 in torch_dynamo_resume_in_optimally_permute_symmetric_atoms_at_5471, code: pred_coord_permuted = pred_coords.gather(1, indices_permutation_expanded)
        full_default: "f32[49, 2891, 3]" = torch.ops.aten.full.default([49, 2891, 3], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        scatter_add: "f32[49, 2891, 3]" = torch.ops.aten.scatter_add.default(full_default, 1, expand, tangents_1);  full_default = expand = tangents_1 = None
        return (None, scatter_add, None)
        