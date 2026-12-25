class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[1, 2891, 128]", primals_2: "f32[1, 2891, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8934 in torch_dynamo_resume_in_run_trunk_at_8933, code: atom_feats = atom_feats + atom_embeds
        add: "f32[1, 2891, 128]" = torch.ops.aten.add.Tensor(primals_1, primals_2);  primals_1 = primals_2 = None
        return (add,)
        