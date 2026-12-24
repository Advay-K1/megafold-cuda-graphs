class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384]", primals_2: "f32[1, 384, 417]", primals_3: "f32[801]", primals_4: "f32[801]", primals_5: "f32[4]", primals_6: "f32[256, 1]", primals_7: "f32[256]", primals_8: "f32[256]", primals_9: "f32[256]", primals_10: "f32[801, 256]", primals_11: "f32[801]", primals_12: "f32[801]", primals_13: "f32[801, 3204]", primals_14: "f32[801, 1602]", primals_15: "f32[801]", primals_16: "f32[801]", primals_17: "f32[801, 3204]", primals_18: "f32[801, 1602]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1918 in forward, code: single_repr = torch.cat((single_trunk_repr, single_inputs_repr), dim=-1)
        cat: "f32[1, 384, 801]" = torch.ops.aten.cat.default([primals_1, primals_2], -1);  primals_1 = primals_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1924 in forward, code: single_repr = self.norm_single(single_repr)
        var_mean = torch.ops.aten.var_mean.correction(cat, [2], correction = 0, keepdim = True)
        getitem: "f32[1, 384, 1]" = var_mean[0]
        getitem_1: "f32[1, 384, 1]" = var_mean[1];  var_mean = None
        add: "f32[1, 384, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 384, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[1, 384, 801]" = torch.ops.aten.sub.Tensor(cat, getitem_1)
        mul: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(mul, primals_3);  mul = None
        add_1: "f32[1, 384, 801]" = torch.ops.aten.add.Tensor(mul_1, primals_4);  mul_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1927 in forward, code: times if self.flow else 0.25 * log(times / self.sigma_data, eps=self.eps)
        div: "f32[4]" = torch.ops.aten.div.Tensor(primals_5, 16);  primals_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:169 in log, code: return torch.log(t.clamp(min=eps))
        clamp_min: "f32[4]" = torch.ops.aten.clamp_min.default(div, 1e-20);  div = None
        log: "f32[4]" = torch.ops.aten.log.default(clamp_min);  clamp_min = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1927 in forward, code: times if self.flow else 0.25 * log(times / self.sigma_data, eps=self.eps)
        mul_2: "f32[4]" = torch.ops.aten.mul.Tensor(log, 0.25);  log = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1801 in forward, code: times = rearrange(times, "b -> b 1")
        view: "f32[4, 1]" = torch.ops.aten.view.default(mul_2, [4, 1]);  mul_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1802 in forward, code: rand_proj = self.proj(times)
        permute: "f32[1, 256]" = torch.ops.aten.permute.default(primals_6, [1, 0]);  primals_6 = None
        addmm: "f32[4, 256]" = torch.ops.aten.addmm.default(primals_7, view, permute);  primals_7 = view = permute = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1803 in forward, code: return torch.cos(2 * pi * rand_proj)
        mul_3: "f32[4, 256]" = torch.ops.aten.mul.Tensor(addmm, 6.283185307179586)
        cos: "f32[4, 256]" = torch.ops.aten.cos.default(mul_3);  mul_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1930 in forward, code: normed_fourier = self.norm_fourier(fourier_embed)
        var_mean_1 = torch.ops.aten.var_mean.correction(cos, [1], correction = 0, keepdim = True)
        getitem_2: "f32[4, 1]" = var_mean_1[0]
        getitem_3: "f32[4, 1]" = var_mean_1[1];  var_mean_1 = None
        add_2: "f32[4, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-05);  getitem_2 = None
        rsqrt_1: "f32[4, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        sub_1: "f32[4, 256]" = torch.ops.aten.sub.Tensor(cos, getitem_3);  cos = None
        mul_4: "f32[4, 256]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = None
        mul_5: "f32[4, 256]" = torch.ops.aten.mul.Tensor(mul_4, primals_8);  mul_4 = primals_8 = None
        add_3: "f32[4, 256]" = torch.ops.aten.add.Tensor(mul_5, primals_9);  mul_5 = primals_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1931 in forward, code: fourier_to_single = self.fourier_to_single(normed_fourier)
        permute_1: "f32[256, 801]" = torch.ops.aten.permute.default(primals_10, [1, 0])
        constant_pad_nd_default_8: "f32[256, 804]" = torch.ops.aten.constant_pad_nd.default(permute_1, [0, 3, 0, 0]);  permute_1 = None
        mm_default_5: "f32[4, 804]" = torch.ops.aten.mm.default(add_3, constant_pad_nd_default_8);  constant_pad_nd_default_8 = None
        slice_tensor_3: "f32[4, 801]" = torch.ops.aten.slice.Tensor(mm_default_5, 1, 0, -3)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1933 in forward, code: single_repr = rearrange(fourier_to_single, "b d -> b 1 d") + single_repr
        view_1: "f32[4, 1, 801]" = torch.ops.aten.view.default(slice_tensor_3, [4, 1, 801]);  slice_tensor_3 = None
        add_4: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(view_1, add_1);  view_1 = add_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        var_mean_2 = torch.ops.aten.var_mean.correction(add_4, [2], correction = 0, keepdim = True)
        getitem_4: "f32[4, 384, 1]" = var_mean_2[0]
        getitem_5: "f32[4, 384, 1]" = var_mean_2[1];  var_mean_2 = None
        add_5: "f32[4, 384, 1]" = torch.ops.aten.add.Tensor(getitem_4, 1e-05);  getitem_4 = None
        rsqrt_2: "f32[4, 384, 1]" = torch.ops.aten.rsqrt.default(add_5);  add_5 = None
        sub_2: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(add_4, getitem_5)
        mul_6: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = None
        mul_7: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_6, primals_11);  mul_6 = None
        add_6: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(mul_7, primals_12);  mul_7 = primals_12 = None
        view_2: "f32[1536, 801]" = torch.ops.aten.view.default(add_6, [1536, 801]);  add_6 = None
        constant_pad_nd_default_6: "f32[1536, 804]" = torch.ops.aten.constant_pad_nd.default(view_2, [0, 3, 0, 0])
        constant_pad_nd_default_7: "f32[804, 3204]" = torch.ops.aten.constant_pad_nd.default(primals_13, [0, 0, 0, 3])
        mm_default_4: "f32[1536, 3204]" = torch.ops.aten.mm.default(constant_pad_nd_default_6, constant_pad_nd_default_7);  constant_pad_nd_default_6 = constant_pad_nd_default_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:94 in swiglu_forward, code: y = torch.empty((M, dim_out), device=x.device, dtype=x.dtype)
        empty: "f32[1536, 1602]" = torch.ops.aten.empty.memory_format([1536, 1602], dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:97 in swiglu_forward, code: _swiglu_forward_kernel[(M,)](
        triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 48, constant_args_idx = 44, grid = [(1536, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'x_ptr': mm_default_4, 'y_ptr': empty}, tensors_to_clone = ['y_ptr']);  empty = None
        getitem_6: "f32[1536, 1602]" = triton_kernel_wrapper_functional_proxy['y_ptr'];  triton_kernel_wrapper_functional_proxy = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        permute_4: "f32[1602, 801]" = torch.ops.aten.permute.default(primals_14, [1, 0])
        mm_2: "f32[1536, 801]" = torch.ops.aten.mm.default(getitem_6, permute_4);  permute_4 = None
        view_10: "f32[4, 384, 801]" = torch.ops.aten.view.default(mm_2, [4, 384, 801]);  mm_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1936 in forward, code: single_repr = transition(single_repr) + single_repr
        add_7: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(view_10, add_4);  view_10 = add_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        var_mean_3 = torch.ops.aten.var_mean.correction(add_7, [2], correction = 0, keepdim = True)
        getitem_7: "f32[4, 384, 1]" = var_mean_3[0]
        getitem_8: "f32[4, 384, 1]" = var_mean_3[1];  var_mean_3 = None
        add_8: "f32[4, 384, 1]" = torch.ops.aten.add.Tensor(getitem_7, 1e-05);  getitem_7 = None
        rsqrt_3: "f32[4, 384, 1]" = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        sub_3: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(add_7, getitem_8);  getitem_8 = None
        mul_8: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = None
        mul_9: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_8, primals_15)
        add_9: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(mul_9, primals_16);  mul_9 = primals_16 = None
        view_11: "f32[1536, 801]" = torch.ops.aten.view.default(add_9, [1536, 801]);  add_9 = None
        constant_pad_nd_default_4: "f32[1536, 804]" = torch.ops.aten.constant_pad_nd.default(view_11, [0, 3, 0, 0])
        constant_pad_nd_default_5: "f32[804, 3204]" = torch.ops.aten.constant_pad_nd.default(primals_17, [0, 0, 0, 3])
        mm_default_3: "f32[1536, 3204]" = torch.ops.aten.mm.default(constant_pad_nd_default_4, constant_pad_nd_default_5);  constant_pad_nd_default_4 = constant_pad_nd_default_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:94 in swiglu_forward, code: y = torch.empty((M, dim_out), device=x.device, dtype=x.dtype)
        empty_1: "f32[1536, 1602]" = torch.ops.aten.empty.memory_format([1536, 1602], dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:97 in swiglu_forward, code: _swiglu_forward_kernel[(M,)](
        triton_kernel_wrapper_functional_proxy_1 = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 50, constant_args_idx = 46, grid = [(1536, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'x_ptr': mm_default_3, 'y_ptr': empty_1}, tensors_to_clone = ['y_ptr']);  empty_1 = None
        getitem_9: "f32[1536, 1602]" = triton_kernel_wrapper_functional_proxy_1['y_ptr'];  triton_kernel_wrapper_functional_proxy_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        permute_7: "f32[1602, 801]" = torch.ops.aten.permute.default(primals_18, [1, 0])
        mm_4: "f32[1536, 801]" = torch.ops.aten.mm.default(getitem_9, permute_7);  permute_7 = None
        view_19: "f32[4, 384, 801]" = torch.ops.aten.view.default(mm_4, [4, 384, 801]);  mm_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1936 in forward, code: single_repr = transition(single_repr) + single_repr
        add_10: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(view_19, add_7);  view_19 = add_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        permute_12: "f32[801, 1536]" = torch.ops.aten.permute.default(view_11, [1, 0]);  view_11 = None
        div_1: "f32[4, 384, 1]" = torch.ops.aten.div.Tensor(rsqrt_3, 801);  rsqrt_3 = None
        permute_20: "f32[801, 1536]" = torch.ops.aten.permute.default(view_2, [1, 0]);  view_2 = None
        return (add_10, primals_3, primals_4, primals_10, primals_11, primals_13, primals_14, primals_15, primals_17, primals_18, cat, getitem_1, rsqrt, addmm, getitem_3, rsqrt_1, add_3, mm_default_5, getitem_5, rsqrt_2, mm_default_4, getitem_6, mul_8, mm_default_3, getitem_9, permute_12, div_1, permute_20)
        