class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[4, 2891, 128]", primals_2: "f32[4, 2891, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2616 in torch_dynamo_resume_in_forward_at_2611, code: atom_decoder_input = atom_decoder_input + atom_feats_skip
        add: "f32[4, 2891, 128]" = torch.ops.aten.add.Tensor(primals_2, primals_1);  primals_2 = primals_1 = None
        return (add,)
        