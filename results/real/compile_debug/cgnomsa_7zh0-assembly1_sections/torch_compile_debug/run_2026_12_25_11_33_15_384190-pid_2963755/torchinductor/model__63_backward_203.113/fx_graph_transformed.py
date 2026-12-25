class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "b8[1, 3024]", tangents_1: "f32[4, 3024, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2483 in torch_dynamo_resume_in_forward_at_2466, code: atom_feats = noised_atom_pos_feats + atom_feats
        sum_1: "f32[1, 3024, 128]" = torch.ops.aten.sum.dim_IntList(tangents_1, [0], True)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2477 in torch_dynamo_resume_in_forward_at_2466, code: noised_atom_pos_feats = torch.where(
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2478 in torch_dynamo_resume_in_forward_at_2466, code: missing_atom_mask[..., None], self.missing_atom_feat, noised_atom_pos_feats
        unsqueeze: "b8[1, 3024, 1]" = torch.ops.aten.unsqueeze.default(primals_1, 2);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2477 in torch_dynamo_resume_in_forward_at_2466, code: noised_atom_pos_feats = torch.where(
        where_1: "f32[4, 3024, 128]" = torch.ops.aten.where.self(unsqueeze, full_default, tangents_1)
        where_2: "f32[4, 3024, 128]" = torch.ops.aten.where.self(unsqueeze, tangents_1, full_default);  unsqueeze = tangents_1 = full_default = None
        sum_2: "f32[1, 1, 128]" = torch.ops.aten.sum.dim_IntList(where_2, [0, 1], True);  where_2 = None
        view: "f32[128]" = torch.ops.aten.reshape.default(sum_2, [128]);  sum_2 = None
        return (None, view, where_1, sum_1)
        