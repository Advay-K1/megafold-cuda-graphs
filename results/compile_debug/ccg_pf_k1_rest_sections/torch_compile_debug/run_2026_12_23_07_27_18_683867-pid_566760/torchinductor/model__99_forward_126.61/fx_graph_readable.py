class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 129, 27, 54, 16]", primals_2: "f32[1, 129, 27, 54, 16]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2556 in torch_dynamo_resume_in_forward_at_2556, code: atompair_feats = self.atompair_feats_mlp(atompair_feats) + atompair_feats
        add: "f32[1, 129, 27, 54, 16]" = torch.ops.aten.add.Tensor(primals_1, primals_2);  primals_1 = primals_2 = None
        return (add,)
        