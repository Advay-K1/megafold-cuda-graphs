class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[49, 3024]", primals_2: "f32[49, 3024, 3]", primals_3: "b8[3024]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5491 in torch_dynamo_resume_in_optimally_permute_symmetric_atoms_at_5471, code: indices_permutation = torch.argsort(indices_permutation, dim=1)
        sort = torch.ops.aten.sort.default(primals_1, 1);  primals_1 = None
        getitem_1: "i64[49, 3024]" = sort[1];  sort = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5492 in torch_dynamo_resume_in_optimally_permute_symmetric_atoms_at_5471, code: indices_permutation_expanded = indices_permutation[..., None].expand(-1, -1, 3)
        unsqueeze: "i64[49, 3024, 1]" = torch.ops.aten.unsqueeze.default(getitem_1, 2)
        expand: "i64[49, 3024, 3]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 3]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5493 in torch_dynamo_resume_in_optimally_permute_symmetric_atoms_at_5471, code: pred_coord_permuted = pred_coords.gather(1, indices_permutation_expanded)
        gather: "f32[49, 3024, 3]" = torch.ops.aten.gather.default(primals_2, 1, expand);  primals_2 = expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5497 in torch_dynamo_resume_in_optimally_permute_symmetric_atoms_at_5471, code: mask[indices_permutation],
        index: "b8[49, 3024]" = torch.ops.aten.index.Tensor(primals_3, [getitem_1]);  primals_3 = None
        return (gather, index, getitem_1, getitem_1)
        