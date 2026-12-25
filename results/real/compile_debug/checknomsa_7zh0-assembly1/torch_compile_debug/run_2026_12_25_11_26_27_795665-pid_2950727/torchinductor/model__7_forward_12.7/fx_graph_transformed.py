class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[1, 4, 112, 27, 54]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:626 in torch_dynamo_resume_in_forward_at_626, code: attn_bias = self.to_attn_bias(pairwise_repr) + attn_bias
        add: "bf16[1, 4, 112, 27, 54]" = torch.ops.aten.add.Tensor(primals_1, 0.0);  primals_1 = None
        return (add,)
        