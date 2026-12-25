class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384]", primals_2: "f32[1, 384, 384, 128]", primals_3: "b8[1, 384]", primals_4: "f32[384]", primals_5: "f32[384]", primals_6: "f32[384, 3072]", primals_7: "f32[384, 1536]"):
        # # ac_graph_id: 2 - PREFER_RECOMPUTE File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        var_mean = torch.ops.aten.var_mean.correction(primals_1, [2], correction = 0, keepdim = True)
        getitem: "f32[1, 384, 1]" = var_mean[0]
        getitem_1: "f32[1, 384, 1]" = var_mean[1];  var_mean = None
        add: "f32[1, 384, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 384, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[1, 384, 384]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  getitem_1 = None
        mul: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(mul, primals_4);  mul = None
        add_1: "f32[1, 384, 384]" = torch.ops.aten.add.Tensor(mul_1, primals_5);  mul_1 = None
        view: "f32[384, 384]" = torch.ops.aten.view.default(add_1, [384, 384]);  add_1 = None
        mm: "f32[384, 3072]" = torch.ops.aten.mm.default(view, primals_6);  view = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:94 in swiglu_forward, code: y = torch.empty((M, dim_out), device=x.device, dtype=x.dtype)
        empty: "f32[384, 1536]" = torch.ops.aten.empty.memory_format([384, 1536], dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:97 in swiglu_forward, code: _swiglu_forward_kernel[(M,)](
        triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 103, constant_args_idx = 99, grid = [(384, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'x_ptr': mm, 'y_ptr': empty}, tensors_to_clone = ['y_ptr']);  mm = empty = None
        getitem_2: "f32[384, 1536]" = triton_kernel_wrapper_functional_proxy['y_ptr'];  triton_kernel_wrapper_functional_proxy = None
        
        # # ac_graph_id: 2 - PREFER_RECOMPUTE File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:174 in forward, code: return self.ff(input)
        permute_2: "f32[1536, 384]" = torch.ops.aten.permute.default(primals_7, [1, 0])
        mm_1: "f32[384, 384]" = torch.ops.aten.mm.default(getitem_2, permute_2);  permute_2 = None
        view_8: "f32[1, 384, 384]" = torch.ops.aten.view.default(mm_1, [1, 384, 384]);  mm_1 = None
        
        # # ac_graph_id: 2 - PREFER_RECOMPUTE File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1435 in inner, code: single_repr = layer(single_repr) + single_repr
        add_2: "f32[1, 384, 384]" = torch.ops.aten.add.Tensor(view_8, primals_1);  view_8 = None
        return (add_2, primals_1, primals_4, primals_5, primals_6, primals_7, getitem_2)
        