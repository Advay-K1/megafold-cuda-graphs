class GraphModule(torch.nn.Module):
    def forward(self, primals_4: "bf16[1, 3136, 128]", view: "bf16[3136, 128]", addmm: "bf16[3136, 128]", permute_1: "bf16[128, 128]", tangents_1: "bf16[1, 3136, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:441 in torch_dynamo_resume_in_forward_at_438, code: return out * gamma
        mul_1: "bf16[1, 3136, 128]" = torch.ops.aten.mul.Tensor(tangents_1, primals_4);  primals_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:440 in torch_dynamo_resume_in_forward_at_438, code: gamma = self.to_adaln_zero_gamma(cond)
        view_1: "bf16[1, 3136, 128]" = torch.ops.aten.view.default(addmm, [1, 3136, 128]);  addmm = None
        sigmoid: "bf16[1, 3136, 128]" = torch.ops.aten.sigmoid.default(view_1);  view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:441 in torch_dynamo_resume_in_forward_at_438, code: return out * gamma
        mul_2: "bf16[1, 3136, 128]" = torch.ops.aten.mul.Tensor(tangents_1, sigmoid);  tangents_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:440 in torch_dynamo_resume_in_forward_at_438, code: gamma = self.to_adaln_zero_gamma(cond)
        convert_element_type_5: "f32[1, 3136, 128]" = torch.ops.prims.convert_element_type.default(mul_1, torch.float32);  mul_1 = None
        convert_element_type_6: "f32[1, 3136, 128]" = torch.ops.prims.convert_element_type.default(sigmoid, torch.float32);  sigmoid = None
        sub: "f32[1, 3136, 128]" = torch.ops.aten.sub.Tensor(1, convert_element_type_6)
        mul_3: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_6, sub);  convert_element_type_6 = sub = None
        mul_4: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_5, mul_3);  convert_element_type_5 = mul_3 = None
        convert_element_type_7: "bf16[1, 3136, 128]" = torch.ops.prims.convert_element_type.default(mul_4, torch.bfloat16);  mul_4 = None
        view_2: "bf16[3136, 128]" = torch.ops.aten.view.default(convert_element_type_7, [3136, 128]);  convert_element_type_7 = None
        mm: "bf16[3136, 128]" = torch.ops.aten.mm.default(view_2, permute_1);  permute_1 = None
        permute_2: "bf16[128, 3136]" = torch.ops.aten.permute.default(view_2, [1, 0])
        mm_1: "bf16[128, 128]" = torch.ops.aten.mm.default(permute_2, view);  permute_2 = view = None
        sum_1: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_2, [0], True, dtype = torch.float32);  view_2 = None
        view_3: "f32[128]" = torch.ops.aten.view.default(sum_1, [128]);  sum_1 = None
        view_4: "bf16[1, 3136, 128]" = torch.ops.aten.view.default(mm, [1, 3136, 128]);  mm = None
        convert_element_type_default: "f32[128]" = torch.ops.prims.convert_element_type.default(view_3, torch.float32);  view_3 = None
        convert_element_type_14: "f32[128, 128]" = torch.ops.prims.convert_element_type.default(mm_1, torch.float32);  mm_1 = None
        return (convert_element_type_14, convert_element_type_default, view_4, mul_2)
        