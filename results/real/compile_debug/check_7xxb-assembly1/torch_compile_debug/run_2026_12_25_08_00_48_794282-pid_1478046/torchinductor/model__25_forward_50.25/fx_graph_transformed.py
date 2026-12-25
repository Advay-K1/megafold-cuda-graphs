class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[64]", primals_2: "f32[64]", primals_3: "bf16[1, 384, 384, 64]", primals_4: "b8[1, 1]", primals_5: "f32[128, 64]", primals_6: "b8[1]", primals_7: "f32[128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1756 in torch_dynamo_resume_in_forward_at_1752, code: templates = self.final_norm(templates)
        convert_element_type: "f32[1, 384, 384, 64]" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32)
        var_mean = torch.ops.aten.var_mean.correction(convert_element_type, [3], correction = 0, keepdim = True)
        getitem: "f32[1, 384, 384, 1]" = var_mean[0]
        getitem_1: "f32[1, 384, 384, 1]" = var_mean[1];  var_mean = None
        add: "f32[1, 384, 384, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 384, 384, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[1, 384, 384, 64]" = torch.ops.aten.sub.Tensor(convert_element_type, getitem_1);  convert_element_type = None
        mul: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(mul, primals_1);  mul = None
        add_1: "f32[1, 384, 384, 64]" = torch.ops.aten.add.Tensor(mul_1, primals_2);  mul_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view: "f32[1, 1, 384, 384, 64]" = torch.ops.aten.reshape.default(add_1, [1, 1, 384, 384, 64]);  add_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1763 in torch_dynamo_resume_in_forward_at_1752, code: templates = templates * template_mask[..., None, None, None]
        unsqueeze: "b8[1, 1, 1]" = torch.ops.aten.unsqueeze.default(primals_4, 2)
        unsqueeze_1: "b8[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 3);  unsqueeze = None
        unsqueeze_2: "b8[1, 1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 4);  unsqueeze_1 = None
        mul_2: "f32[1, 1, 384, 384, 64]" = torch.ops.aten.mul.Tensor(view, unsqueeze_2);  view = unsqueeze_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1765 in torch_dynamo_resume_in_forward_at_1752, code: num = reduce(templates, "b t i j d -> b i j d", "sum")
        permute: "f32[1, 384, 384, 64, 1]" = torch.ops.aten.permute.default(mul_2, [0, 2, 3, 4, 1]);  mul_2 = None
        sum_1: "f32[1, 384, 384, 64]" = torch.ops.aten.sum.dim_IntList(permute, [4], dtype = torch.float32);  permute = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1766 in torch_dynamo_resume_in_forward_at_1752, code: den = reduce(template_mask.type(dtype), "b t -> b", "sum")
        convert_element_type_1: "bf16[1, 1]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16)
        sum_2: "f32[1]" = torch.ops.aten.sum.dim_IntList(convert_element_type_1, [1], dtype = torch.float32);  convert_element_type_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1769 in torch_dynamo_resume_in_forward_at_1752, code: avg_template_repr = num / den[..., None, None, None].clamp(min=self.eps)
        unsqueeze_3: "f32[1, 1]" = torch.ops.aten.unsqueeze.default(sum_2, 1);  sum_2 = None
        unsqueeze_4: "f32[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_3, 2);  unsqueeze_3 = None
        unsqueeze_5: "f32[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3);  unsqueeze_4 = None
        clamp_min: "f32[1, 1, 1, 1]" = torch.ops.aten.clamp_min.default(unsqueeze_5, 1e-05);  unsqueeze_5 = None
        div: "f32[1, 384, 384, 64]" = torch.ops.aten.div.Tensor(sum_1, clamp_min);  sum_1 = clamp_min = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1771 in torch_dynamo_resume_in_forward_at_1752, code: out = self.to_out(avg_template_repr)
        relu: "f32[1, 384, 384, 64]" = torch.ops.aten.relu.default(div);  div = None
        convert_element_type_2: "bf16[1, 384, 384, 64]" = torch.ops.prims.convert_element_type.default(relu, torch.bfloat16);  relu = None
        convert_element_type_3: "bf16[128, 64]" = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        permute_1: "bf16[64, 128]" = torch.ops.aten.permute.default(convert_element_type_3, [1, 0]);  convert_element_type_3 = None
        view_1: "bf16[147456, 64]" = torch.ops.aten.reshape.default(convert_element_type_2, [147456, 64]);  convert_element_type_2 = None
        mm: "bf16[147456, 128]" = torch.ops.aten.mm.default(view_1, permute_1)
        view_2: "bf16[1, 384, 384, 128]" = torch.ops.aten.reshape.default(mm, [1, 384, 384, 128])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1774 in torch_dynamo_resume_in_forward_at_1752, code: out = out * has_templates[..., None, None, None]
        unsqueeze_6: "b8[1, 1]" = torch.ops.aten.unsqueeze.default(primals_6, 1)
        unsqueeze_7: "b8[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, 2);  unsqueeze_6 = None
        unsqueeze_8: "b8[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_7, 3);  unsqueeze_7 = None
        mul_3: "bf16[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(view_2, unsqueeze_8);  view_2 = unsqueeze_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1776 in torch_dynamo_resume_in_forward_at_1752, code: return out * self.layerscale
        mul_4: "f32[1, 384, 384, 128]" = torch.ops.aten.mul.Tensor(mul_3, primals_7);  mul_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1771 in torch_dynamo_resume_in_forward_at_1752, code: out = self.to_out(avg_template_repr)
        permute_4: "bf16[128, 64]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        return (mul_4, primals_1, primals_2, primals_3, primals_4, primals_6, primals_7, getitem_1, rsqrt, view_1, mm, permute_4)
        