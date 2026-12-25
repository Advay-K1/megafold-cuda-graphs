class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[1, 3136, 128]", primals_2: "f32[128]", primals_3: "bf16[1, 3136, 128]", primals_4: "f32[128, 128]", primals_5: "f32[128]", primals_6: "f32[128, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:392 in forward, code: normed = self.norm(x)
        convert_element_type: "f32[1, 3136, 128]" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        var_mean = torch.ops.aten.var_mean.correction(convert_element_type, [2], correction = 0, keepdim = True)
        getitem: "f32[1, 3136, 1]" = var_mean[0]
        getitem_1: "f32[1, 3136, 1]" = var_mean[1];  var_mean = None
        add: "f32[1, 3136, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 3136, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[1, 3136, 128]" = torch.ops.aten.sub.Tensor(convert_element_type, getitem_1);  convert_element_type = None
        mul: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:393 in forward, code: normed_cond = self.norm_cond(cond)
        convert_element_type_1: "f32[1, 3136, 128]" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32)
        var_mean_1 = torch.ops.aten.var_mean.correction(convert_element_type_1, [2], correction = 0, keepdim = True)
        getitem_2: "f32[1, 3136, 1]" = var_mean_1[0]
        getitem_3: "f32[1, 3136, 1]" = var_mean_1[1];  var_mean_1 = None
        add_1: "f32[1, 3136, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-05);  getitem_2 = None
        rsqrt_1: "f32[1, 3136, 1]" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        sub_1: "f32[1, 3136, 128]" = torch.ops.aten.sub.Tensor(convert_element_type_1, getitem_3);  convert_element_type_1 = None
        mul_1: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = None
        mul_2: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(mul_1, primals_2);  mul_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:395 in forward, code: gamma = self.to_gamma(normed_cond)
        convert_element_type_2: "bf16[1, 3136, 128]" = torch.ops.prims.convert_element_type.default(mul_2, torch.bfloat16);  mul_2 = None
        convert_element_type_3: "bf16[128, 128]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        convert_element_type_4: "bf16[128]" = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        view: "bf16[3136, 128]" = torch.ops.aten.reshape.default(convert_element_type_2, [3136, 128]);  convert_element_type_2 = None
        permute: "bf16[128, 128]" = torch.ops.aten.permute.default(convert_element_type_3, [1, 0]);  convert_element_type_3 = None
        addmm: "bf16[3136, 128]" = torch.ops.aten.addmm.default(convert_element_type_4, view, permute);  convert_element_type_4 = None
        view_1: "bf16[1, 3136, 128]" = torch.ops.aten.reshape.default(addmm, [1, 3136, 128])
        sigmoid: "bf16[1, 3136, 128]" = torch.ops.aten.sigmoid.default(view_1);  view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:396 in forward, code: beta = self.to_beta(normed_cond)
        convert_element_type_9: "bf16[128, 128]" = torch.ops.prims.convert_element_type.default(primals_6, torch.bfloat16);  primals_6 = None
        permute_1: "bf16[128, 128]" = torch.ops.aten.permute.default(convert_element_type_9, [1, 0]);  convert_element_type_9 = None
        mm: "bf16[3136, 128]" = torch.ops.aten.mm.default(view, permute_1)
        view_3: "bf16[1, 3136, 128]" = torch.ops.aten.reshape.default(mm, [1, 3136, 128]);  mm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:397 in forward, code: return normed * gamma + beta
        mul_3: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(mul, sigmoid);  mul = sigmoid = None
        add_2: "f32[1, 3136, 128]" = torch.ops.aten.add.Tensor(mul_3, view_3);  mul_3 = view_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:396 in forward, code: beta = self.to_beta(normed_cond)
        permute_4: "bf16[128, 128]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:395 in forward, code: gamma = self.to_gamma(normed_cond)
        permute_6: "bf16[128, 128]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (add_2, primals_1, primals_2, primals_3, getitem_1, rsqrt, getitem_3, rsqrt_1, view, addmm, permute_4, permute_6)
        