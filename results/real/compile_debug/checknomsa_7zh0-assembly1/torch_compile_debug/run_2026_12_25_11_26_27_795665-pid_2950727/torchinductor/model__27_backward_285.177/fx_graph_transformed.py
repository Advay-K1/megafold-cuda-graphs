class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384, 128]", primals_2: "b8[1]", primals_3: "f32[128]", tangents_1: "f32[1, 384, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1281 in torch_dynamo_resume_in_forward_at_1265, code: pairwise_repr = pairwise_repr * has_msa[..., None, None, None]
        unsqueeze: "b8[1, 1]" = torch.ops.aten.unsqueeze.default(primals_2, 1);  primals_2 = None
        unsqueeze_1: "b8[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2: "b8[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None
        mul: "f32[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(primals_1, unsqueeze_2);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1283 in torch_dynamo_resume_in_forward_at_1265, code: return pairwise_repr * self.layerscale_output
        mul_2: "f32[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(tangents_1, mul);  mul = None
        mul_3: "f32[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(tangents_1, primals_3);  tangents_1 = primals_3 = None
        sum_1: "f32[1, 1, 1, 128]" = torch.ops.aten.sum.dim_IntList(mul_2, [0, 1, 2], True, dtype = torch.float32);  mul_2 = None
        view: "f32[128]" = torch.ops.aten.reshape.default(sum_1, [128]);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1281 in torch_dynamo_resume_in_forward_at_1265, code: pairwise_repr = pairwise_repr * has_msa[..., None, None, None]
        mul_4: "f32[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(mul_3, unsqueeze_2);  mul_3 = unsqueeze_2 = None
        return (mul_4, None, view)
        