class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[1, 3481, 128]", primals_2: "f32[128]", primals_3: "bf16[1, 3481, 128]", primals_4: "f32[128, 128]", primals_5: "f32[128]", primals_6: "f32[128, 128]", primals_7: "f32[512, 128]", primals_8: "f32[128, 256]", primals_9: "f32[128, 128]", primals_10: "f32[128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:392 in forward, code: normed = self.norm(x)
        convert_element_type: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        var_mean = torch.ops.aten.var_mean.correction(convert_element_type, [2], correction = 0, keepdim = True)
        getitem: "f32[1, 3481, 1]" = var_mean[0]
        getitem_1: "f32[1, 3481, 1]" = var_mean[1];  var_mean = None
        add: "f32[1, 3481, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 3481, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(convert_element_type, getitem_1);  convert_element_type = None
        mul: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:393 in forward, code: normed_cond = self.norm_cond(cond)
        convert_element_type_1: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32)
        var_mean_1 = torch.ops.aten.var_mean.correction(convert_element_type_1, [2], correction = 0, keepdim = True)
        getitem_2: "f32[1, 3481, 1]" = var_mean_1[0]
        getitem_3: "f32[1, 3481, 1]" = var_mean_1[1];  var_mean_1 = None
        add_1: "f32[1, 3481, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-05);  getitem_2 = None
        rsqrt_1: "f32[1, 3481, 1]" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        sub_1: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(convert_element_type_1, getitem_3);  convert_element_type_1 = None
        mul_1: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = None
        mul_2: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul_1, primals_2);  mul_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:395 in forward, code: gamma = self.to_gamma(normed_cond)
        convert_element_type_2: "bf16[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(mul_2, torch.bfloat16);  mul_2 = None
        convert_element_type_3: "bf16[128, 128]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        convert_element_type_4: "bf16[128]" = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        view: "bf16[3481, 128]" = torch.ops.aten.view.default(convert_element_type_2, [3481, 128]);  convert_element_type_2 = None
        permute: "bf16[128, 128]" = torch.ops.aten.permute.default(convert_element_type_3, [1, 0]);  convert_element_type_3 = None
        addmm: "bf16[3481, 128]" = torch.ops.aten.addmm.default(convert_element_type_4, view, permute);  convert_element_type_4 = None
        view_1: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(addmm, [1, 3481, 128])
        sigmoid: "bf16[1, 3481, 128]" = torch.ops.aten.sigmoid.default(view_1);  view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:396 in forward, code: beta = self.to_beta(normed_cond)
        convert_element_type_9: "bf16[128, 128]" = torch.ops.prims.convert_element_type.default(primals_6, torch.bfloat16);  primals_6 = None
        permute_1: "bf16[128, 128]" = torch.ops.aten.permute.default(convert_element_type_9, [1, 0]);  convert_element_type_9 = None
        mm: "bf16[3481, 128]" = torch.ops.aten.mm.default(view, permute_1)
        view_3: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(mm, [1, 3481, 128]);  mm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:397 in forward, code: return normed * gamma + beta
        mul_3: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul, sigmoid);  mul = sigmoid = None
        add_2: "f32[1, 3481, 128]" = torch.ops.aten.add.Tensor(mul_3, view_3);  mul_3 = view_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        convert_element_type_12: "bf16[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(add_2, torch.bfloat16);  add_2 = None
        convert_element_type_13: "bf16[512, 128]" = torch.ops.prims.convert_element_type.default(primals_7, torch.bfloat16);  primals_7 = None
        permute_2: "bf16[128, 512]" = torch.ops.aten.permute.default(convert_element_type_13, [1, 0]);  convert_element_type_13 = None
        view_4: "bf16[3481, 128]" = torch.ops.aten.view.default(convert_element_type_12, [3481, 128]);  convert_element_type_12 = None
        mm_1: "bf16[3481, 512]" = torch.ops.aten.mm.default(view_4, permute_2)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:94 in swiglu_forward, code: y = torch.empty((M, dim_out), device=x.device, dtype=x.dtype)
        empty: "bf16[3481, 256]" = torch.ops.aten.empty.memory_format([3481, 256], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:97 in swiglu_forward, code: _swiglu_forward_kernel[(M,)](
        triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 16, constant_args_idx = 13, grid = [(3481, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'x_ptr': mm_1, 'y_ptr': empty}, tensors_to_clone = ['y_ptr']);  empty = None
        getitem_4: "bf16[3481, 256]" = triton_kernel_wrapper_functional_proxy['y_ptr'];  triton_kernel_wrapper_functional_proxy = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        convert_element_type_16: "bf16[128, 256]" = torch.ops.prims.convert_element_type.default(primals_8, torch.bfloat16);  primals_8 = None
        permute_3: "bf16[256, 128]" = torch.ops.aten.permute.default(convert_element_type_16, [1, 0]);  convert_element_type_16 = None
        constant_pad_nd_default: "bf16[3488, 256]" = torch.ops.aten.constant_pad_nd.default(getitem_4, [0, 0, 0, 7])
        mm_default: "bf16[3488, 128]" = torch.ops.aten.mm.default(constant_pad_nd_default, permute_3);  constant_pad_nd_default = None
        slice_tensor: "bf16[3481, 128]" = torch.ops.aten.slice.Tensor(mm_default, 0, 0, -7)
        view_12: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(slice_tensor, [1, 3481, 128]);  slice_tensor = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:440 in forward, code: gamma = self.to_adaln_zero_gamma(cond)
        convert_element_type_19: "bf16[128, 128]" = torch.ops.prims.convert_element_type.default(primals_9, torch.bfloat16);  primals_9 = None
        convert_element_type_20: "bf16[128]" = torch.ops.prims.convert_element_type.default(primals_10, torch.bfloat16);  primals_10 = None
        view_13: "bf16[3481, 128]" = torch.ops.aten.view.default(primals_3, [3481, 128])
        permute_4: "bf16[128, 128]" = torch.ops.aten.permute.default(convert_element_type_19, [1, 0]);  convert_element_type_19 = None
        addmm_1: "bf16[3481, 128]" = torch.ops.aten.addmm.default(convert_element_type_20, view_13, permute_4);  convert_element_type_20 = view_13 = None
        view_14: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(addmm_1, [1, 3481, 128])
        sigmoid_1: "bf16[1, 3481, 128]" = torch.ops.aten.sigmoid.default(view_14);  view_14 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:441 in forward, code: return out * gamma
        mul_4: "bf16[1, 3481, 128]" = torch.ops.aten.mul.Tensor(view_12, sigmoid_1);  view_12 = sigmoid_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:440 in forward, code: gamma = self.to_adaln_zero_gamma(cond)
        permute_5: "bf16[128, 128]" = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        permute_11: "bf16[128, 256]" = torch.ops.aten.permute.default(permute_3, [1, 0]);  permute_3 = None
        permute_16: "bf16[512, 128]" = torch.ops.aten.permute.default(permute_2, [1, 0]);  permute_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:396 in forward, code: beta = self.to_beta(normed_cond)
        permute_20: "bf16[128, 128]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:395 in forward, code: gamma = self.to_gamma(normed_cond)
        permute_22: "bf16[128, 128]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (mul_4, primals_1, primals_2, primals_3, getitem_1, rsqrt, getitem_3, rsqrt_1, view, addmm, view_4, mm_1, getitem_4, mm_default, addmm_1, permute_5, permute_11, permute_16, permute_20, permute_22)
        