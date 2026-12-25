class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384]", primals_4: "f32[384]", primals_5: "f32[384]", primals_6: "f32[384, 3072]", primals_7: "f32[384, 1536]", getitem_2: "f32[384, 1536]", tangents_1: "f32[1, 384, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        view_9: "f32[384, 384]" = torch.ops.aten.view.default(tangents_1, [384, 384])
        permute_3: "f32[384, 384]" = torch.ops.aten.permute.default(view_9, [1, 0])
        mm_2: "f32[384, 1536]" = torch.ops.aten.mm.default(permute_3, getitem_2);  permute_3 = getitem_2 = None
        
        # # ac_graph_id: 2 - PREFER_RECOMPUTE File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        permute_2: "f32[1536, 384]" = torch.ops.aten.permute.default(primals_7, [1, 0]);  primals_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        permute_5: "f32[384, 1536]" = torch.ops.aten.permute.default(permute_2, [1, 0]);  permute_2 = None
        mm_3: "f32[384, 1536]" = torch.ops.aten.mm.default(view_9, permute_5);  view_9 = permute_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:158 in _swiglu_backward, code: dx = torch.empty_like(x)
        empty_1: "f32[384, 3072]" = torch.ops.aten.empty.memory_format([384, 3072], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # # ac_graph_id: 2 - PREFER_RECOMPUTE File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        var_mean = torch.ops.aten.var_mean.correction(primals_1, [2], correction = 0, keepdim = True)
        getitem: "f32[1, 384, 1]" = var_mean[0]
        getitem_1: "f32[1, 384, 1]" = var_mean[1];  var_mean = None
        add: "f32[1, 384, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 384, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[1, 384, 384]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  primals_1 = getitem_1 = None
        mul: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(mul, primals_4)
        add_1: "f32[1, 384, 384]" = torch.ops.aten.add.Tensor(mul_1, primals_5);  mul_1 = primals_5 = None
        view: "f32[384, 384]" = torch.ops.aten.view.default(add_1, [384, 384]);  add_1 = None
        mm: "f32[384, 3072]" = torch.ops.aten.mm.default(view, primals_6)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:160 in _swiglu_backward, code: _swiglu_backward_kernel[(M,)](dy, x, dx, dy.stride(0), D=D, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
        triton_kernel_wrapper_functional_proxy_1 = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 104, constant_args_idx = 100, grid = [(384, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'dy_ptr': mm_3, 'x_ptr': mm, 'dx_ptr': empty_1}, tensors_to_clone = ['dx_ptr']);  mm_3 = mm = empty_1 = None
        getitem_3: "f32[384, 3072]" = triton_kernel_wrapper_functional_proxy_1['dx_ptr'];  triton_kernel_wrapper_functional_proxy_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        permute_7: "f32[384, 384]" = torch.ops.aten.permute.default(view, [1, 0]);  view = None
        mm_4: "f32[384, 3072]" = torch.ops.aten.mm.default(permute_7, getitem_3);  permute_7 = None
        permute_8: "f32[3072, 384]" = torch.ops.aten.permute.default(primals_6, [1, 0]);  primals_6 = None
        mm_5: "f32[384, 384]" = torch.ops.aten.mm.default(getitem_3, permute_8);  getitem_3 = permute_8 = None
        view_17: "f32[1, 384, 384]" = torch.ops.aten.view.default(mm_5, [1, 384, 384]);  mm_5 = None
        mul_3: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(view_17, primals_4);  primals_4 = None
        mul_4: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(mul_3, 384)
        sum_1: "f32[1, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True)
        mul_5: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(mul_3, mul);  mul_3 = None
        sum_2: "f32[1, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True);  mul_5 = None
        mul_6: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(mul, sum_2);  sum_2 = None
        sub_2: "f32[1, 384, 384]" = torch.ops.aten.sub.Tensor(mul_4, sum_1);  mul_4 = sum_1 = None
        sub_3: "f32[1, 384, 384]" = torch.ops.aten.sub.Tensor(sub_2, mul_6);  sub_2 = mul_6 = None
        div: "f32[1, 384, 1]" = torch.ops.aten.div.Tensor(rsqrt, 384);  rsqrt = None
        mul_7: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_8: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(view_17, mul);  mul = None
        sum_3: "f32[384]" = torch.ops.aten.sum.dim_IntList(mul_8, [0, 1]);  mul_8 = None
        sum_4: "f32[384]" = torch.ops.aten.sum.dim_IntList(view_17, [0, 1]);  view_17 = None
        add_3: "f32[1, 384, 384]" = torch.ops.aten.add.Tensor(tangents_1, mul_7);  tangents_1 = mul_7 = None
        return (add_3, None, None, sum_3, sum_4, mm_4, mm_2)
        