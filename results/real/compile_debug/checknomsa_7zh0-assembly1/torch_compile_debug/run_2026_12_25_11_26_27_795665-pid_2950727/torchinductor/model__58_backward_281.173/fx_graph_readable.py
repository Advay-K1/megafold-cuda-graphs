class GraphModule(torch.nn.Module):
    def forward(self, primals_3: "f32[801]", primals_4: "f32[801]", primals_10: "f32[801, 256]", primals_11: "f32[801]", primals_13: "f32[801, 3204]", primals_14: "f32[801, 1602]", primals_15: "f32[801]", primals_17: "f32[801, 3204]", primals_18: "f32[801, 1602]", cat: "f32[1, 384, 801]", getitem_1: "f32[1, 384, 1]", rsqrt: "f32[1, 384, 1]", addmm: "f32[4, 256]", getitem_3: "f32[4, 1]", rsqrt_1: "f32[4, 1]", add_3: "f32[4, 256]", mm_default_5: "f32[4, 804]", getitem_5: "f32[4, 384, 1]", rsqrt_2: "f32[4, 384, 1]", mm_default_4: "f32[1536, 3204]", getitem_6: "f32[1536, 1602]", mul_8: "f32[4, 384, 801]", mm_default_3: "f32[1536, 3204]", getitem_9: "f32[1536, 1602]", permute_12: "f32[801, 1536]", div_1: "f32[4, 384, 1]", permute_20: "f32[801, 1536]", tangents_1: "f32[4, 384, 801]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        view_20: "f32[1536, 801]" = torch.ops.aten.view.default(tangents_1, [1536, 801])
        permute_8: "f32[801, 1536]" = torch.ops.aten.permute.default(view_20, [1, 0])
        constant_pad_nd_default_3: "f32[804, 1536]" = torch.ops.aten.constant_pad_nd.default(permute_8, [0, 0, 0, 3]);  permute_8 = None
        constant_pad_nd_default_4: "f32[1536, 1604]" = torch.ops.aten.constant_pad_nd.default(getitem_9, [0, 2, 0, 0]);  getitem_9 = None
        mm_default_2: "f32[804, 1604]" = torch.ops.aten.mm.default(constant_pad_nd_default_3, constant_pad_nd_default_4);  constant_pad_nd_default_3 = constant_pad_nd_default_4 = None
        slice_tensor_3: "f32[801, 1604]" = torch.ops.aten.slice.Tensor(mm_default_2, 0, 0, -3);  mm_default_2 = None
        slice_tensor_4: "f32[801, 1602]" = torch.ops.aten.slice.Tensor(slice_tensor_3, 1, 0, -2);  slice_tensor_3 = None
        permute_7: "f32[1602, 801]" = torch.ops.aten.permute.default(primals_18, [1, 0]);  primals_18 = None
        permute_10: "f32[801, 1602]" = torch.ops.aten.permute.default(permute_7, [1, 0]);  permute_7 = None
        mm_6: "f32[1536, 1602]" = torch.ops.aten.mm.default(view_20, permute_10);  view_20 = permute_10 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:158 in _swiglu_backward, code: dx = torch.empty_like(x)
        empty_2: "f32[1536, 3204]" = torch.ops.aten.empty.memory_format([1536, 3204], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:160 in _swiglu_backward, code: _swiglu_backward_kernel[(M,)](dy, x, dx, dy.stride(0), D=D, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
        triton_kernel_wrapper_functional_proxy_2 = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 57, constant_args_idx = 53, grid = [(1536, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'dy_ptr': mm_6, 'x_ptr': mm_default_3, 'dx_ptr': empty_2}, tensors_to_clone = ['dx_ptr']);  mm_6 = mm_default_3 = empty_2 = None
        getitem_10: "f32[1536, 3204]" = triton_kernel_wrapper_functional_proxy_2['dx_ptr'];  triton_kernel_wrapper_functional_proxy_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        mm_7: "f32[801, 3204]" = torch.ops.aten.mm.default(permute_12, getitem_10);  permute_12 = None
        permute_13: "f32[3204, 801]" = torch.ops.aten.permute.default(primals_17, [1, 0]);  primals_17 = None
        mm_8: "f32[1536, 801]" = torch.ops.aten.mm.default(getitem_10, permute_13);  getitem_10 = permute_13 = None
        view_28: "f32[4, 384, 801]" = torch.ops.aten.view.default(mm_8, [4, 384, 801]);  mm_8 = None
        mul_11: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(view_28, primals_15);  primals_15 = None
        mul_12: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_11, 801)
        sum_1: "f32[4, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_11, [2], True)
        mul_13: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_11, mul_8);  mul_11 = None
        sum_2: "f32[4, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_13, [2], True);  mul_13 = None
        mul_14: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_8, sum_2);  sum_2 = None
        sub_5: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(mul_12, sum_1);  mul_12 = sum_1 = None
        sub_6: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(sub_5, mul_14);  sub_5 = mul_14 = None
        mul_15: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(div_1, sub_6);  div_1 = sub_6 = None
        mul_16: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(view_28, mul_8);  mul_8 = None
        sum_3: "f32[801]" = torch.ops.aten.sum.dim_IntList(mul_16, [0, 1]);  mul_16 = None
        sum_4: "f32[801]" = torch.ops.aten.sum.dim_IntList(view_28, [0, 1]);  view_28 = None
        add_11: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(tangents_1, mul_15);  tangents_1 = mul_15 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        view_29: "f32[1536, 801]" = torch.ops.aten.view.default(add_11, [1536, 801])
        permute_16: "f32[801, 1536]" = torch.ops.aten.permute.default(view_29, [1, 0])
        constant_pad_nd_default_1: "f32[804, 1536]" = torch.ops.aten.constant_pad_nd.default(permute_16, [0, 0, 0, 3]);  permute_16 = None
        constant_pad_nd_default_2: "f32[1536, 1604]" = torch.ops.aten.constant_pad_nd.default(getitem_6, [0, 2, 0, 0]);  getitem_6 = None
        mm_default_1: "f32[804, 1604]" = torch.ops.aten.mm.default(constant_pad_nd_default_1, constant_pad_nd_default_2);  constant_pad_nd_default_1 = constant_pad_nd_default_2 = None
        slice_tensor_1: "f32[801, 1604]" = torch.ops.aten.slice.Tensor(mm_default_1, 0, 0, -3);  mm_default_1 = None
        slice_tensor_2: "f32[801, 1602]" = torch.ops.aten.slice.Tensor(slice_tensor_1, 1, 0, -2);  slice_tensor_1 = None
        permute_4: "f32[1602, 801]" = torch.ops.aten.permute.default(primals_14, [1, 0]);  primals_14 = None
        permute_18: "f32[801, 1602]" = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        mm_10: "f32[1536, 1602]" = torch.ops.aten.mm.default(view_29, permute_18);  view_29 = permute_18 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:158 in _swiglu_backward, code: dx = torch.empty_like(x)
        empty_3: "f32[1536, 3204]" = torch.ops.aten.empty.memory_format([1536, 3204], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:160 in _swiglu_backward, code: _swiglu_backward_kernel[(M,)](dy, x, dx, dy.stride(0), D=D, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
        triton_kernel_wrapper_functional_proxy_3 = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 55, constant_args_idx = 51, grid = [(1536, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'dy_ptr': mm_10, 'x_ptr': mm_default_4, 'dx_ptr': empty_3}, tensors_to_clone = ['dx_ptr']);  mm_10 = mm_default_4 = empty_3 = None
        getitem_11: "f32[1536, 3204]" = triton_kernel_wrapper_functional_proxy_3['dx_ptr'];  triton_kernel_wrapper_functional_proxy_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        mm_11: "f32[801, 3204]" = torch.ops.aten.mm.default(permute_20, getitem_11);  permute_20 = None
        permute_21: "f32[3204, 801]" = torch.ops.aten.permute.default(primals_13, [1, 0]);  primals_13 = None
        mm_12: "f32[1536, 801]" = torch.ops.aten.mm.default(getitem_11, permute_21);  getitem_11 = permute_21 = None
        view_37: "f32[4, 384, 801]" = torch.ops.aten.view.default(mm_12, [4, 384, 801]);  mm_12 = None
        mul_18: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(view_37, primals_11);  primals_11 = None
        mul_19: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_18, 801)
        sum_5: "f32[4, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_18, [2], True)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1924 in forward, code: single_repr = self.norm_single(single_repr)
        sub: "f32[1, 384, 801]" = torch.ops.aten.sub.Tensor(cat, getitem_1);  cat = getitem_1 = None
        mul: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(mul, primals_3)
        add_1: "f32[1, 384, 801]" = torch.ops.aten.add.Tensor(mul_1, primals_4);  mul_1 = primals_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1931 in forward, code: fourier_to_single = self.fourier_to_single(normed_fourier)
        slice_tensor_5: "f32[4, 801]" = torch.ops.aten.slice.Tensor(mm_default_5, 1, 0, -3);  mm_default_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1933 in forward, code: single_repr = rearrange(fourier_to_single, "b d -> b 1 d") + single_repr
        view_1: "f32[4, 1, 801]" = torch.ops.aten.view.default(slice_tensor_5, [4, 1, 801]);  slice_tensor_5 = None
        add_4: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(view_1, add_1);  view_1 = add_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        sub_2: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(add_4, getitem_5);  add_4 = getitem_5 = None
        mul_6: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = None
        mul_20: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_18, mul_6);  mul_18 = None
        sum_6: "f32[4, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_20, [2], True);  mul_20 = None
        mul_21: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_6, sum_6);  sum_6 = None
        sub_8: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(mul_19, sum_5);  mul_19 = sum_5 = None
        sub_9: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(sub_8, mul_21);  sub_8 = mul_21 = None
        div_2: "f32[4, 384, 1]" = torch.ops.aten.div.Tensor(rsqrt_2, 801);  rsqrt_2 = None
        mul_22: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(div_2, sub_9);  div_2 = sub_9 = None
        mul_23: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(view_37, mul_6);  mul_6 = None
        sum_7: "f32[801]" = torch.ops.aten.sum.dim_IntList(mul_23, [0, 1]);  mul_23 = None
        sum_8: "f32[801]" = torch.ops.aten.sum.dim_IntList(view_37, [0, 1]);  view_37 = None
        add_12: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(add_11, mul_22);  add_11 = mul_22 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1933 in forward, code: single_repr = rearrange(fourier_to_single, "b d -> b 1 d") + single_repr
        sum_9: "f32[4, 1, 801]" = torch.ops.aten.sum.dim_IntList(add_12, [1], True)
        sum_10: "f32[1, 384, 801]" = torch.ops.aten.sum.dim_IntList(add_12, [0], True);  add_12 = None
        view_38: "f32[4, 801]" = torch.ops.aten.view.default(sum_9, [4, 801]);  sum_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1931 in forward, code: fourier_to_single = self.fourier_to_single(normed_fourier)
        permute_24: "f32[801, 4]" = torch.ops.aten.permute.default(view_38, [1, 0])
        constant_pad_nd_default: "f32[804, 4]" = torch.ops.aten.constant_pad_nd.default(permute_24, [0, 0, 0, 3]);  permute_24 = None
        mm_default: "f32[804, 256]" = torch.ops.aten.mm.default(constant_pad_nd_default, add_3);  constant_pad_nd_default = add_3 = None
        slice_tensor: "f32[801, 256]" = torch.ops.aten.slice.Tensor(mm_default, 0, 0, -3);  mm_default = None
        permute_1: "f32[256, 801]" = torch.ops.aten.permute.default(primals_10, [1, 0]);  primals_10 = None
        permute_26: "f32[801, 256]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        mm_14: "f32[4, 256]" = torch.ops.aten.mm.default(view_38, permute_26);  view_38 = permute_26 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1803 in forward, code: return torch.cos(2 * pi * rand_proj)
        mul_3: "f32[4, 256]" = torch.ops.aten.mul.Tensor(addmm, 6.283185307179586);  addmm = None
        cos: "f32[4, 256]" = torch.ops.aten.cos.default(mul_3);  mul_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1930 in forward, code: normed_fourier = self.norm_fourier(fourier_embed)
        sub_1: "f32[4, 256]" = torch.ops.aten.sub.Tensor(cos, getitem_3);  cos = getitem_3 = None
        mul_4: "f32[4, 256]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_29: "f32[4, 256]" = torch.ops.aten.mul.Tensor(mm_14, mul_4);  mul_4 = None
        sum_13: "f32[256]" = torch.ops.aten.sum.dim_IntList(mul_29, [0]);  mul_29 = None
        sum_14: "f32[256]" = torch.ops.aten.sum.dim_IntList(mm_14, [0]);  mm_14 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1924 in forward, code: single_repr = self.norm_single(single_repr)
        mul_31: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(sum_10, primals_3);  primals_3 = None
        mul_32: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(mul_31, 801)
        sum_15: "f32[1, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_31, [2], True)
        mul_33: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(mul_31, mul);  mul_31 = None
        sum_16: "f32[1, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_33, [2], True);  mul_33 = None
        mul_34: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(mul, sum_16);  sum_16 = None
        sub_14: "f32[1, 384, 801]" = torch.ops.aten.sub.Tensor(mul_32, sum_15);  mul_32 = sum_15 = None
        sub_15: "f32[1, 384, 801]" = torch.ops.aten.sub.Tensor(sub_14, mul_34);  sub_14 = mul_34 = None
        div_3: "f32[1, 384, 1]" = torch.ops.aten.div.Tensor(rsqrt, 801);  rsqrt = None
        mul_35: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(div_3, sub_15);  div_3 = sub_15 = None
        mul_36: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(sum_10, mul);  mul = None
        sum_17: "f32[801]" = torch.ops.aten.sum.dim_IntList(mul_36, [0, 1]);  mul_36 = None
        sum_18: "f32[801]" = torch.ops.aten.sum.dim_IntList(sum_10, [0, 1]);  sum_10 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1918 in forward, code: single_repr = torch.cat((single_trunk_repr, single_inputs_repr), dim=-1)
        slice_1: "f32[1, 384, 384]" = torch.ops.aten.slice.Tensor(mul_35, 2, 0, 384)
        slice_2: "f32[1, 384, 417]" = torch.ops.aten.slice.Tensor(mul_35, 2, 384, 801);  mul_35 = None
        return (slice_1, slice_2, sum_17, sum_18, None, None, None, sum_13, sum_14, slice_tensor, sum_7, sum_8, mm_11, slice_tensor_2, sum_3, sum_4, mm_7, slice_tensor_4)
        