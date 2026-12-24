class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 3481, 128]", primals_2: "f32[1, 3481, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2493 in torch_dynamo_resume_in_forward_at_2488, code: atom_feats_cond = single_repr_cond + atom_feats_cond
        add: "f32[1, 3481, 128]" = torch.ops.aten.add.Tensor(primals_2, primals_1);  primals_2 = primals_1 = None
        return (add,)
        