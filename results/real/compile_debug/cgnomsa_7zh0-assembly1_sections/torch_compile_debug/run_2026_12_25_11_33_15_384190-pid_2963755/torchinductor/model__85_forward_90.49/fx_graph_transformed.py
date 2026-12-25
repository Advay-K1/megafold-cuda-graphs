class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[4, 384, 768]", primals_2: "f32[1, 384, 768]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2596 in torch_dynamo_resume_in_forward_at_2596, code: tokens = self.cond_tokens_with_cond_single(conditioned_single_repr) + tokens
        add: "f32[4, 384, 768]" = torch.ops.aten.add.Tensor(primals_1, primals_2);  primals_1 = primals_2 = None
        return (add,)
        