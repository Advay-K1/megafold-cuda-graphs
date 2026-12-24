class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[1, 3481, 128]", primals_2: "f32[128]", primals_3: "bf16[1, 3481, 128]", getitem_1: "f32[1, 3481, 1]", rsqrt: "f32[1, 3481, 1]", getitem_3: "f32[1, 3481, 1]", rsqrt_1: "f32[1, 3481, 1]", view: "bf16[3481, 128]", addmm: "bf16[3481, 128]", view_4: "bf16[3481, 128]", mm_1: "bf16[3481, 512]", getitem_4: "bf16[3481, 256]", mm_2: "bf16[3481, 128]", addmm_1: "bf16[3481, 128]", permute_5: "bf16[128, 128]", permute_11: "bf16[128, 256]", permute_16: "bf16[512, 128]", permute_20: "bf16[128, 128]", permute_22: "bf16[128, 128]", tangents_1: "bf16[1, 3481, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        view_12: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(mm_2, [1, 3481, 128]);  mm_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:441 in forward, code: return out * gamma
        mul_5: "bf16[1, 3481, 128]" = torch.ops.aten.mul.Tensor(tangents_1, view_12);  view_12 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:440 in forward, code: gamma = self.to_adaln_zero_gamma(cond)
        view_14: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(addmm_1, [1, 3481, 128]);  addmm_1 = None
        sigmoid_1: "bf16[1, 3481, 128]" = torch.ops.aten.sigmoid.default(view_14);  view_14 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:441 in forward, code: return out * gamma
        mul_6: "bf16[1, 3481, 128]" = torch.ops.aten.mul.Tensor(tangents_1, sigmoid_1);  tangents_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:440 in forward, code: gamma = self.to_adaln_zero_gamma(cond)
        convert_element_type_24: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(mul_5, torch.float32);  mul_5 = None
        convert_element_type_25: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(sigmoid_1, torch.float32);  sigmoid_1 = None
        sub_2: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(1, convert_element_type_25)
        mul_7: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_25, sub_2);  convert_element_type_25 = sub_2 = None
        mul_8: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_24, mul_7);  convert_element_type_24 = mul_7 = None
        convert_element_type_26: "bf16[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(mul_8, torch.bfloat16);  mul_8 = None
        view_15: "bf16[3481, 128]" = torch.ops.aten.view.default(convert_element_type_26, [3481, 128]);  convert_element_type_26 = None
        mm_3: "bf16[3481, 128]" = torch.ops.aten.mm.default(view_15, permute_5);  permute_5 = None
        permute_6: "bf16[128, 3481]" = torch.ops.aten.permute.default(view_15, [1, 0])
        view_13: "bf16[3481, 128]" = torch.ops.aten.view.default(primals_3, [3481, 128])
        mm_4: "bf16[128, 128]" = torch.ops.aten.mm.default(permute_6, view_13);  permute_6 = view_13 = None
        sum_1: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_15, [0], True, dtype = torch.float32);  view_15 = None
        view_16: "f32[128]" = torch.ops.aten.view.default(sum_1, [128]);  sum_1 = None
        view_17: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(mm_3, [1, 3481, 128]);  mm_3 = None
        convert_element_type_default_2: "f32[128]" = torch.ops.prims.convert_element_type.default(view_16, torch.float32);  view_16 = None
        convert_element_type_33: "f32[128, 128]" = torch.ops.prims.convert_element_type.default(mm_4, torch.float32);  mm_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        view_18: "bf16[3481, 128]" = torch.ops.aten.view.default(mul_6, [3481, 128]);  mul_6 = None
        permute_9: "bf16[128, 3481]" = torch.ops.aten.permute.default(view_18, [1, 0])
        mm_5: "bf16[128, 256]" = torch.ops.aten.mm.default(permute_9, getitem_4);  permute_9 = getitem_4 = None
        mm_6: "bf16[3481, 256]" = torch.ops.aten.mm.default(view_18, permute_11);  view_18 = permute_11 = None
        convert_element_type_38: "f32[128, 256]" = torch.ops.prims.convert_element_type.default(mm_5, torch.float32);  mm_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:155 in _swiglu_backward, code: dx = torch.empty_like(x)
        empty_1: "bf16[3481, 512]" = torch.ops.aten.empty.memory_format([3481, 512], dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:157 in _swiglu_backward, code: _swiglu_backward_kernel[(M,)](dy, x, dx, dy.stride(0), D=D, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
        triton_kernel_wrapper_functional_proxy_1 = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 18, constant_args_idx = 14, grid = [(3481, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'dy_ptr': mm_6, 'x_ptr': mm_1, 'dx_ptr': empty_1}, tensors_to_clone = ['dx_ptr']);  mm_6 = mm_1 = empty_1 = None
        getitem_5: "bf16[3481, 512]" = triton_kernel_wrapper_functional_proxy_1['dx_ptr'];  triton_kernel_wrapper_functional_proxy_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        permute_14: "bf16[512, 3481]" = torch.ops.aten.permute.default(getitem_5, [1, 0])
        constant_pad_nd_default: "bf16[512, 3488]" = torch.ops.aten.constant_pad_nd.default(permute_14, [0, 7, 0, 0]);  permute_14 = None
        constant_pad_nd_default_1: "bf16[3488, 128]" = torch.ops.aten.constant_pad_nd.default(view_4, [0, 0, 0, 7]);  view_4 = None
        mm_default: "bf16[512, 128]" = torch.ops.aten.mm.default(constant_pad_nd_default, constant_pad_nd_default_1);  constant_pad_nd_default = constant_pad_nd_default_1 = None
        mm_8: "bf16[3481, 128]" = torch.ops.aten.mm.default(getitem_5, permute_16);  getitem_5 = permute_16 = None
        view_28: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(mm_8, [1, 3481, 128]);  mm_8 = None
        convert_element_type_43: "f32[512, 128]" = torch.ops.prims.convert_element_type.default(mm_default, torch.float32);  mm_default = None
        convert_element_type_44: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(view_28, torch.float32);  view_28 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:397 in forward, code: return normed * gamma + beta
        convert_element_type_45: "bf16[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(convert_element_type_44, torch.bfloat16)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:392 in forward, code: normed = self.norm(x)
        convert_element_type: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        sub: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(convert_element_type, getitem_1);  convert_element_type = getitem_1 = None
        mul: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:397 in forward, code: return normed * gamma + beta
        mul_9: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_44, mul)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:395 in forward, code: gamma = self.to_gamma(normed_cond)
        view_1: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(addmm, [1, 3481, 128]);  addmm = None
        sigmoid: "bf16[1, 3481, 128]" = torch.ops.aten.sigmoid.default(view_1);  view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:397 in forward, code: return normed * gamma + beta
        mul_10: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_44, sigmoid);  convert_element_type_44 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:396 in forward, code: beta = self.to_beta(normed_cond)
        view_29: "bf16[3481, 128]" = torch.ops.aten.view.default(convert_element_type_45, [3481, 128]);  convert_element_type_45 = None
        permute_18: "bf16[128, 3481]" = torch.ops.aten.permute.default(view_29, [1, 0])
        mm_9: "bf16[128, 128]" = torch.ops.aten.mm.default(permute_18, view);  permute_18 = None
        mm_10: "bf16[3481, 128]" = torch.ops.aten.mm.default(view_29, permute_20);  view_29 = permute_20 = None
        view_30: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(mm_10, [1, 3481, 128]);  mm_10 = None
        convert_element_type_51: "f32[128, 128]" = torch.ops.prims.convert_element_type.default(mm_9, torch.float32);  mm_9 = None
        convert_element_type_52: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(view_30, torch.float32);  view_30 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:395 in forward, code: gamma = self.to_gamma(normed_cond)
        convert_element_type_default_1: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(mul_9, torch.float32);  mul_9 = None
        convert_element_type_54: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(sigmoid, torch.float32);  sigmoid = None
        sub_3: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(1, convert_element_type_54)
        mul_11: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_54, sub_3);  convert_element_type_54 = sub_3 = None
        mul_12: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_default_1, mul_11);  convert_element_type_default_1 = mul_11 = None
        convert_element_type_55: "bf16[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(mul_12, torch.bfloat16);  mul_12 = None
        view_31: "bf16[3481, 128]" = torch.ops.aten.view.default(convert_element_type_55, [3481, 128]);  convert_element_type_55 = None
        mm_11: "bf16[3481, 128]" = torch.ops.aten.mm.default(view_31, permute_22);  permute_22 = None
        permute_23: "bf16[128, 3481]" = torch.ops.aten.permute.default(view_31, [1, 0])
        mm_12: "bf16[128, 128]" = torch.ops.aten.mm.default(permute_23, view);  permute_23 = view = None
        sum_2: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_31, [0], True, dtype = torch.float32);  view_31 = None
        view_32: "f32[128]" = torch.ops.aten.view.default(sum_2, [128]);  sum_2 = None
        view_33: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(mm_11, [1, 3481, 128]);  mm_11 = None
        convert_element_type_default: "f32[128]" = torch.ops.prims.convert_element_type.default(view_32, torch.float32);  view_32 = None
        convert_element_type_62: "f32[128, 128]" = torch.ops.prims.convert_element_type.default(mm_12, torch.float32);  mm_12 = None
        convert_element_type_63: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(view_33, torch.float32);  view_33 = None
        add_3: "f32[1, 3481, 128]" = torch.ops.aten.add.Tensor(convert_element_type_52, convert_element_type_63);  convert_element_type_52 = convert_element_type_63 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:393 in forward, code: normed_cond = self.norm_cond(cond)
        mul_14: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(add_3, primals_2);  primals_2 = None
        mul_15: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul_14, 128)
        sum_3: "f32[1, 3481, 1]" = torch.ops.aten.sum.dim_IntList(mul_14, [2], True)
        convert_element_type_1: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32);  primals_3 = None
        sub_1: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(convert_element_type_1, getitem_3);  convert_element_type_1 = getitem_3 = None
        mul_1: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = None
        mul_16: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul_14, mul_1);  mul_14 = None
        sum_4: "f32[1, 3481, 1]" = torch.ops.aten.sum.dim_IntList(mul_16, [2], True);  mul_16 = None
        mul_17: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul_1, sum_4);  sum_4 = None
        sub_5: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(mul_15, sum_3);  mul_15 = sum_3 = None
        sub_6: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(sub_5, mul_17);  sub_5 = mul_17 = None
        div: "f32[1, 3481, 1]" = torch.ops.aten.div.Tensor(rsqrt_1, 128);  rsqrt_1 = None
        mul_18: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(div, sub_6);  div = sub_6 = None
        mul_19: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(add_3, mul_1);  add_3 = mul_1 = None
        sum_5: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_19, [0, 1]);  mul_19 = None
        convert_element_type_64: "bf16[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(mul_18, torch.bfloat16);  mul_18 = None
        add_4: "bf16[1, 3481, 128]" = torch.ops.aten.add.Tensor(view_17, convert_element_type_64);  view_17 = convert_element_type_64 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:392 in forward, code: normed = self.norm(x)
        mul_21: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul_10, 128)
        sum_6: "f32[1, 3481, 1]" = torch.ops.aten.sum.dim_IntList(mul_10, [2], True)
        mul_22: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul_10, mul);  mul_10 = None
        sum_7: "f32[1, 3481, 1]" = torch.ops.aten.sum.dim_IntList(mul_22, [2], True);  mul_22 = None
        mul_23: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul, sum_7);  mul = sum_7 = None
        sub_8: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(mul_21, sum_6);  mul_21 = sum_6 = None
        sub_9: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(sub_8, mul_23);  sub_8 = mul_23 = None
        div_1: "f32[1, 3481, 1]" = torch.ops.aten.div.Tensor(rsqrt, 128);  rsqrt = None
        mul_24: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(div_1, sub_9);  div_1 = sub_9 = None
        convert_element_type_65: "bf16[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(mul_24, torch.bfloat16);  mul_24 = None
        return (convert_element_type_65, sum_5, add_4, convert_element_type_62, convert_element_type_default, convert_element_type_51, convert_element_type_43, convert_element_type_38, convert_element_type_33, convert_element_type_default_2)
        