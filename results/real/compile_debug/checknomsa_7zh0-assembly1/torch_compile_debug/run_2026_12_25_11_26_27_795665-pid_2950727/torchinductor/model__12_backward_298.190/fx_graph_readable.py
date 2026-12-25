class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[1, 3024, 128]", primals_2: "f32[128]", primals_3: "bf16[1, 3024, 128]", getitem_1: "f32[1, 3024, 1]", rsqrt: "f32[1, 3024, 1]", getitem_3: "f32[1, 3024, 1]", rsqrt_1: "f32[1, 3024, 1]", view: "bf16[3024, 128]", addmm: "bf16[3024, 128]", permute_4: "bf16[128, 128]", permute_6: "bf16[128, 128]", tangents_1: "f32[1, 3024, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:397 in forward, code: return normed * gamma + beta
        convert_element_type_12: "bf16[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(tangents_1, torch.bfloat16)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:392 in forward, code: normed = self.norm(x)
        convert_element_type: "f32[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        sub: "f32[1, 3024, 128]" = torch.ops.aten.sub.Tensor(convert_element_type, getitem_1);  convert_element_type = getitem_1 = None
        mul: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:397 in forward, code: return normed * gamma + beta
        mul_4: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(tangents_1, mul)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:395 in forward, code: gamma = self.to_gamma(normed_cond)
        view_1: "bf16[1, 3024, 128]" = torch.ops.aten.view.default(addmm, [1, 3024, 128]);  addmm = None
        sigmoid: "bf16[1, 3024, 128]" = torch.ops.aten.sigmoid.default(view_1);  view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:397 in forward, code: return normed * gamma + beta
        mul_5: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(tangents_1, sigmoid);  tangents_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:396 in forward, code: beta = self.to_beta(normed_cond)
        view_4: "bf16[3024, 128]" = torch.ops.aten.view.default(convert_element_type_12, [3024, 128]);  convert_element_type_12 = None
        permute_2: "bf16[128, 3024]" = torch.ops.aten.permute.default(view_4, [1, 0])
        mm_1: "bf16[128, 128]" = torch.ops.aten.mm.default(permute_2, view);  permute_2 = None
        mm_2: "bf16[3024, 128]" = torch.ops.aten.mm.default(view_4, permute_4);  view_4 = permute_4 = None
        view_5: "bf16[1, 3024, 128]" = torch.ops.aten.view.default(mm_2, [1, 3024, 128]);  mm_2 = None
        convert_element_type_18: "f32[128, 128]" = torch.ops.prims.convert_element_type.default(mm_1, torch.float32);  mm_1 = None
        convert_element_type_19: "f32[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(view_5, torch.float32);  view_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:395 in forward, code: gamma = self.to_gamma(normed_cond)
        convert_element_type_default_1: "f32[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(mul_4, torch.float32);  mul_4 = None
        convert_element_type_21: "f32[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(sigmoid, torch.float32);  sigmoid = None
        sub_2: "f32[1, 3024, 128]" = torch.ops.aten.sub.Tensor(1, convert_element_type_21)
        mul_6: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_21, sub_2);  convert_element_type_21 = sub_2 = None
        mul_7: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_default_1, mul_6);  convert_element_type_default_1 = mul_6 = None
        convert_element_type_22: "bf16[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(mul_7, torch.bfloat16);  mul_7 = None
        view_6: "bf16[3024, 128]" = torch.ops.aten.view.default(convert_element_type_22, [3024, 128]);  convert_element_type_22 = None
        mm_3: "bf16[3024, 128]" = torch.ops.aten.mm.default(view_6, permute_6);  permute_6 = None
        permute_7: "bf16[128, 3024]" = torch.ops.aten.permute.default(view_6, [1, 0])
        mm_4: "bf16[128, 128]" = torch.ops.aten.mm.default(permute_7, view);  permute_7 = view = None
        sum_1: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_6, [0], True, dtype = torch.float32);  view_6 = None
        view_7: "f32[128]" = torch.ops.aten.view.default(sum_1, [128]);  sum_1 = None
        view_8: "bf16[1, 3024, 128]" = torch.ops.aten.view.default(mm_3, [1, 3024, 128]);  mm_3 = None
        convert_element_type_default: "f32[128]" = torch.ops.prims.convert_element_type.default(view_7, torch.float32);  view_7 = None
        convert_element_type_29: "f32[128, 128]" = torch.ops.prims.convert_element_type.default(mm_4, torch.float32);  mm_4 = None
        convert_element_type_30: "f32[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(view_8, torch.float32);  view_8 = None
        add_3: "f32[1, 3024, 128]" = torch.ops.aten.add.Tensor(convert_element_type_19, convert_element_type_30);  convert_element_type_19 = convert_element_type_30 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:393 in forward, code: normed_cond = self.norm_cond(cond)
        mul_9: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(add_3, primals_2);  primals_2 = None
        mul_10: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(mul_9, 128)
        sum_2: "f32[1, 3024, 1]" = torch.ops.aten.sum.dim_IntList(mul_9, [2], True)
        convert_element_type_1: "f32[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32);  primals_3 = None
        sub_1: "f32[1, 3024, 128]" = torch.ops.aten.sub.Tensor(convert_element_type_1, getitem_3);  convert_element_type_1 = getitem_3 = None
        mul_1: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = None
        mul_11: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(mul_9, mul_1);  mul_9 = None
        sum_3: "f32[1, 3024, 1]" = torch.ops.aten.sum.dim_IntList(mul_11, [2], True);  mul_11 = None
        mul_12: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(mul_1, sum_3);  sum_3 = None
        sub_4: "f32[1, 3024, 128]" = torch.ops.aten.sub.Tensor(mul_10, sum_2);  mul_10 = sum_2 = None
        sub_5: "f32[1, 3024, 128]" = torch.ops.aten.sub.Tensor(sub_4, mul_12);  sub_4 = mul_12 = None
        div: "f32[1, 3024, 1]" = torch.ops.aten.div.Tensor(rsqrt_1, 128);  rsqrt_1 = None
        mul_13: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(div, sub_5);  div = sub_5 = None
        mul_14: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(add_3, mul_1);  add_3 = mul_1 = None
        sum_4: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_14, [0, 1]);  mul_14 = None
        convert_element_type_31: "bf16[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(mul_13, torch.bfloat16);  mul_13 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:392 in forward, code: normed = self.norm(x)
        mul_16: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(mul_5, 128)
        sum_5: "f32[1, 3024, 1]" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True)
        mul_17: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(mul_5, mul);  mul_5 = None
        sum_6: "f32[1, 3024, 1]" = torch.ops.aten.sum.dim_IntList(mul_17, [2], True);  mul_17 = None
        mul_18: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(mul, sum_6);  mul = sum_6 = None
        sub_7: "f32[1, 3024, 128]" = torch.ops.aten.sub.Tensor(mul_16, sum_5);  mul_16 = sum_5 = None
        sub_8: "f32[1, 3024, 128]" = torch.ops.aten.sub.Tensor(sub_7, mul_18);  sub_7 = mul_18 = None
        div_1: "f32[1, 3024, 1]" = torch.ops.aten.div.Tensor(rsqrt, 128);  rsqrt = None
        mul_19: "f32[1, 3024, 128]" = torch.ops.aten.mul.Tensor(div_1, sub_8);  div_1 = sub_8 = None
        convert_element_type_32: "bf16[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(mul_19, torch.bfloat16);  mul_19 = None
        return (convert_element_type_32, sum_4, convert_element_type_31, convert_element_type_29, convert_element_type_default, convert_element_type_18)
        