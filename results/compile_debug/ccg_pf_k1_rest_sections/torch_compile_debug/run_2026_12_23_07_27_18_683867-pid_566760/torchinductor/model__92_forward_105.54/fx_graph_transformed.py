class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "b8[1, 3481]", primals_2: "f32[128]", primals_3: "f32[1, 3481, 128]", primals_4: "f32[1, 3481, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2478 in torch_dynamo_resume_in_forward_at_2466, code: missing_atom_mask[..., None], self.missing_atom_feat, noised_atom_pos_feats
        unsqueeze: "b8[1, 3481, 1]" = torch.ops.aten.unsqueeze.default(primals_1, 2)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2477 in torch_dynamo_resume_in_forward_at_2466, code: noised_atom_pos_feats = torch.where(
        where: "f32[1, 3481, 128]" = torch.ops.aten.where.self(unsqueeze, primals_2, primals_3);  unsqueeze = primals_2 = primals_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2483 in torch_dynamo_resume_in_forward_at_2466, code: atom_feats = noised_atom_pos_feats + atom_feats
        add: "f32[1, 3481, 128]" = torch.ops.aten.add.Tensor(where, primals_4);  where = primals_4 = None
        return (add, primals_1)
        