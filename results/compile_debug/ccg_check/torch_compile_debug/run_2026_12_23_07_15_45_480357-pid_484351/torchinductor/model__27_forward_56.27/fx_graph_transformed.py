class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384, 128]", primals_2: "b8[1]", primals_3: "f32[128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1281 in torch_dynamo_resume_in_forward_at_1265, code: pairwise_repr = pairwise_repr * has_msa[..., None, None, None]
        unsqueeze: "b8[1, 1]" = torch.ops.aten.unsqueeze.default(primals_2, 1)
        unsqueeze_1: "b8[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2: "b8[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None
        mul: "f32[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(primals_1, unsqueeze_2);  unsqueeze_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1283 in torch_dynamo_resume_in_forward_at_1265, code: return pairwise_repr * self.layerscale_output
        mul_1: "f32[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(mul, primals_3);  mul = None
        return (mul_1, primals_1, primals_2, primals_3)
        