class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[64]", primals_2: "f32[64]", primals_3: "bf16[1, 384, 384, 64]", primals_4: "b8[1, 1]", primals_6: "b8[1]", primals_7: "f32[128]", getitem_1: "f32[1, 384, 384, 1]", rsqrt: "f32[1, 384, 384, 1]", view_1: "bf16[147456, 64]", mm: "bf16[147456, 128]", permute_4: "bf16[128, 64]", tangents_1: "f32[1, 384, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1771 in torch_dynamo_resume_in_forward_at_1752, code: out = self.to_out(avg_template_repr)
        view_2: "bf16[1, 384, 384, 128]" = torch.ops.aten.reshape.default(mm, [1, 384, 384, 128]);  mm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1774 in torch_dynamo_resume_in_forward_at_1752, code: out = out * has_templates[..., None, None, None]
        unsqueeze_6: "b8[1, 1]" = torch.ops.aten.unsqueeze.default(primals_6, 1);  primals_6 = None
        unsqueeze_7: "b8[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, 2);  unsqueeze_6 = None
        unsqueeze_8: "b8[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_7, 3);  unsqueeze_7 = None
        mul_3: "bf16[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(view_2, unsqueeze_8);  view_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1776 in torch_dynamo_resume_in_forward_at_1752, code: return out * self.layerscale
        mul_5: "f32[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(tangents_1, mul_3);  mul_3 = None
        mul_6: "f32[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(tangents_1, primals_7);  tangents_1 = primals_7 = None
        convert_element_type_6: "bf16[1, 384, 384, 128]" = torch.ops.prims.convert_element_type.default(mul_6, torch.bfloat16);  mul_6 = None
        sum_3: "f32[1, 1, 1, 128]" = torch.ops.aten.sum.dim_IntList(mul_5, [0, 1, 2], True, dtype = torch.float32);  mul_5 = None
        view_3: "f32[128]" = torch.ops.aten.reshape.default(sum_3, [128]);  sum_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1774 in torch_dynamo_resume_in_forward_at_1752, code: out = out * has_templates[..., None, None, None]
        mul_7: "bf16[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_6, unsqueeze_8);  convert_element_type_6 = unsqueeze_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1771 in torch_dynamo_resume_in_forward_at_1752, code: out = self.to_out(avg_template_repr)
        view_4: "bf16[147456, 128]" = torch.ops.aten.reshape.default(mul_7, [147456, 128]);  mul_7 = None
        permute_2: "bf16[128, 147456]" = torch.ops.aten.permute.default(view_4, [1, 0])
        mm_1: "bf16[128, 64]" = torch.ops.aten.mm.default(permute_2, view_1);  permute_2 = view_1 = None
        mm_2: "bf16[147456, 64]" = torch.ops.aten.mm.default(view_4, permute_4);  view_4 = permute_4 = None
        view_5: "bf16[1, 384, 384, 64]" = torch.ops.aten.reshape.default(mm_2, [1, 384, 384, 64]);  mm_2 = None
        convert_element_type_11: "f32[128, 64]" = torch.ops.prims.convert_element_type.default(mm_1, torch.float32);  mm_1 = None
        convert_element_type_12: "f32[1, 384, 384, 64]" = torch.ops.prims.convert_element_type.default(view_5, torch.float32);  view_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1756 in torch_dynamo_resume_in_forward_at_1752, code: templates = self.final_norm(templates)
        convert_element_type: "f32[1, 384, 384, 64]" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32);  primals_3 = None
        sub: "f32[1, 384, 384, 64]" = torch.ops.aten.sub.Tensor(convert_element_type, getitem_1);  convert_element_type = getitem_1 = None
        mul: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(mul, primals_1)
        add_1: "f32[1, 384, 384, 64]" = torch.ops.aten.add.Tensor(mul_1, primals_2);  mul_1 = primals_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view: "f32[1, 1, 384, 384, 64]" = torch.ops.aten.reshape.default(add_1, [1, 1, 384, 384, 64]);  add_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1763 in torch_dynamo_resume_in_forward_at_1752, code: templates = templates * template_mask[..., None, None, None]
        unsqueeze: "b8[1, 1, 1]" = torch.ops.aten.unsqueeze.default(primals_4, 2)
        unsqueeze_1: "b8[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 3);  unsqueeze = None
        unsqueeze_2: "b8[1, 1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 4);  unsqueeze_1 = None
        mul_2: "f32[1, 1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(view, unsqueeze_2);  view = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1765 in torch_dynamo_resume_in_forward_at_1752, code: num = reduce(templates, "b t i j d -> b i j d", "sum")
        permute: "f32[1, 384, 384, 64, 1]" = torch.ops.aten.permute.default(mul_2, [0, 2, 3, 4, 1]);  mul_2 = None
        sum_1: "f32[1, 384, 384, 64]" = torch.ops.aten.sum.dim_IntList(permute, [4], dtype = torch.float32);  permute = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1766 in torch_dynamo_resume_in_forward_at_1752, code: den = reduce(template_mask.type(dtype), "b t -> b", "sum")
        convert_element_type_1: "bf16[1, 1]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        sum_2: "f32[1]" = torch.ops.aten.sum.dim_IntList(convert_element_type_1, [1], dtype = torch.float32);  convert_element_type_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1769 in torch_dynamo_resume_in_forward_at_1752, code: avg_template_repr = num / den[..., None, None, None].clamp(min=self.eps)
        unsqueeze_3: "f32[1, 1]" = torch.ops.aten.unsqueeze.default(sum_2, 1);  sum_2 = None
        unsqueeze_4: "f32[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_3, 2);  unsqueeze_3 = None
        unsqueeze_5: "f32[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3);  unsqueeze_4 = None
        clamp_min: "f32[1, 1, 1, 1]" = torch.ops.aten.clamp_min.default(unsqueeze_5, 1e-05);  unsqueeze_5 = None
        div: "f32[1, 384, 384, 64]" = torch.ops.aten.div.Tensor(sum_1, clamp_min);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1771 in torch_dynamo_resume_in_forward_at_1752, code: out = self.to_out(avg_template_repr)
        relu: "f32[1, 384, 384, 64]" = torch.ops.aten.relu.default(div);  div = None
        le: "b8[1, 384, 384, 64]" = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[1, 384, 384, 64]" = torch.ops.aten.where.self(le, full_default, convert_element_type_12);  le = full_default = convert_element_type_12 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1769 in torch_dynamo_resume_in_forward_at_1752, code: avg_template_repr = num / den[..., None, None, None].clamp(min=self.eps)
        div_1: "f32[1, 384, 384, 64]" = torch.ops.aten.div.Tensor(where, clamp_min);  where = clamp_min = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1765 in torch_dynamo_resume_in_forward_at_1752, code: num = reduce(templates, "b t i j d -> b i j d", "sum")
        unsqueeze_9: "f32[1, 384, 384, 64, 1]" = torch.ops.aten.unsqueeze.default(div_1, 4);  div_1 = None
        expand: "f32[1, 384, 384, 64, 1]" = torch.ops.aten.expand.default(unsqueeze_9, [1, 384, 384, 64, 1]);  unsqueeze_9 = None
        permute_6: "f32[1, 1, 384, 384, 64]" = torch.ops.aten.permute.default(expand, [0, 4, 1, 2, 3]);  expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1763 in torch_dynamo_resume_in_forward_at_1752, code: templates = templates * template_mask[..., None, None, None]
        mul_8: "f32[1, 1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(permute_6, unsqueeze_2);  permute_6 = unsqueeze_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view_6: "f32[1, 384, 384, 64]" = torch.ops.aten.reshape.default(mul_8, [1, 384, 384, 64]);  mul_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1756 in torch_dynamo_resume_in_forward_at_1752, code: templates = self.final_norm(templates)
        mul_10: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(view_6, primals_1);  primals_1 = None
        mul_11: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(mul_10, 64)
        sum_4: "f32[1, 384, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_10, [3], True)
        mul_12: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(mul_10, mul);  mul_10 = None
        sum_5: "f32[1, 384, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_12, [3], True);  mul_12 = None
        mul_13: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(mul, sum_5);  sum_5 = None
        sub_2: "f32[1, 384, 384, 64]" = torch.ops.aten.sub.Tensor(mul_11, sum_4);  mul_11 = sum_4 = None
        sub_3: "f32[1, 384, 384, 64]" = torch.ops.aten.sub.Tensor(sub_2, mul_13);  sub_2 = mul_13 = None
        div_2: "f32[1, 384, 384, 1]" = torch.ops.aten.div.Tensor(rsqrt, 64);  rsqrt = None
        mul_14: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(div_2, sub_3);  div_2 = sub_3 = None
        mul_15: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(view_6, mul);  mul = None
        sum_6: "f32[64]" = torch.ops.aten.sum.dim_IntList(mul_15, [0, 1, 2]);  mul_15 = None
        sum_7: "f32[64]" = torch.ops.aten.sum.dim_IntList(view_6, [0, 1, 2]);  view_6 = None
        convert_element_type_13: "bf16[1, 384, 384, 64]" = torch.ops.prims.convert_element_type.default(mul_14, torch.bfloat16);  mul_14 = None
        return (sum_6, sum_7, convert_element_type_13, None, convert_element_type_11, None, view_3)
        