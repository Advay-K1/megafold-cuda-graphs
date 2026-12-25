class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[128, 128]", primals_2: "f32[128]", primals_3: "bf16[1, 3024, 128]", primals_4: "bf16[1, 3024, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:440 in torch_dynamo_resume_in_forward_at_438, code: gamma = self.to_adaln_zero_gamma(cond)
        convert_element_type: "bf16[128, 128]" = torch.ops.prims.convert_element_type.default(primals_1, torch.bfloat16);  primals_1 = None
        convert_element_type_1: "bf16[128]" = torch.ops.prims.convert_element_type.default(primals_2, torch.bfloat16);  primals_2 = None
        view: "bf16[3024, 128]" = torch.ops.aten.reshape.default(primals_3, [3024, 128]);  primals_3 = None
        permute: "bf16[128, 128]" = torch.ops.aten.permute.default(convert_element_type, [1, 0]);  convert_element_type = None
        addmm: "bf16[3024, 128]" = torch.ops.aten.addmm.default(convert_element_type_1, view, permute);  convert_element_type_1 = None
        view_1: "bf16[1, 3024, 128]" = torch.ops.aten.reshape.default(addmm, [1, 3024, 128])
        sigmoid: "bf16[1, 3024, 128]" = torch.ops.aten.sigmoid.default(view_1);  view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:441 in torch_dynamo_resume_in_forward_at_438, code: return out * gamma
        mul: "bf16[1, 3024, 128]" = torch.ops.aten.mul.Tensor(primals_4, sigmoid);  sigmoid = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:440 in torch_dynamo_resume_in_forward_at_438, code: gamma = self.to_adaln_zero_gamma(cond)
        permute_1: "bf16[128, 128]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (mul, primals_4, view, addmm, permute_1)
        