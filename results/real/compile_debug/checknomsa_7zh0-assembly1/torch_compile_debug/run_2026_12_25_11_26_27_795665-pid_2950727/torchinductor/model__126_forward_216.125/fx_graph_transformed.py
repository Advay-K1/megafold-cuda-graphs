class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384]", primals_2: "f32[384]", primals_3: "f32[384]", primals_4: "f32[384, 384]", primals_5: "f32[384, 417]", primals_6: "f32[1, 384, 417]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        var_mean = torch.ops.aten.var_mean.correction(primals_1, [2], correction = 0, keepdim = True)
        getitem: "f32[1, 384, 1]" = var_mean[0]
        getitem_1: "f32[1, 384, 1]" = var_mean[1];  var_mean = None
        add: "f32[1, 384, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 384, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[1, 384, 384]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1)
        mul: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(mul, primals_2);  mul = primals_2 = None
        add_1: "f32[1, 384, 384]" = torch.ops.aten.add.Tensor(mul_1, primals_3);  mul_1 = primals_3 = None
        view: "f32[384, 384]" = torch.ops.aten.reshape.default(add_1, [384, 384]);  add_1 = None
        mm: "f32[384, 384]" = torch.ops.aten.mm.default(view, primals_4)
        view_1: "f32[1, 384, 384]" = torch.ops.aten.reshape.default(mm, [1, 384, 384]);  mm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:6272 in forward, code: single_repr = self.single_repr_embed(single_repr) + self.single_inputs_embed(single_inputs_repr)
        permute_2: "f32[417, 384]" = torch.ops.aten.permute.default(primals_5, [1, 0]);  primals_5 = None
        view_2: "f32[384, 417]" = torch.ops.aten.reshape.default(primals_6, [384, 417]);  primals_6 = None
        mm_1: "f32[384, 384]" = torch.ops.aten.mm.default(view_2, permute_2);  permute_2 = None
        view_3: "f32[1, 384, 384]" = torch.ops.aten.reshape.default(mm_1, [1, 384, 384]);  mm_1 = None
        add_2: "f32[1, 384, 384]" = torch.ops.aten.add.Tensor(view_1, view_3);  view_1 = view_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        permute_6: "f32[384, 384]" = torch.ops.aten.permute.default(view, [1, 0]);  view = None
        return (add_2, primals_1, primals_4, getitem_1, rsqrt, view_2, permute_6)
        