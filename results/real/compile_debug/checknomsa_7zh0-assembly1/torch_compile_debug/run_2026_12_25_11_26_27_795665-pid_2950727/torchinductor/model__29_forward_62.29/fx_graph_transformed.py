class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384]", primals_2: "f32[384]", primals_3: "f32[384]", primals_4: "f32[384, 384]"):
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
        permute: "f32[384, 384]" = torch.ops.aten.permute.default(primals_4, [1, 0]);  primals_4 = None
        convert_element_type: "bf16[1, 384, 384]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        convert_element_type_1: "bf16[384, 384]" = torch.ops.prims.convert_element_type.default(permute, torch.bfloat16);  permute = None
        permute_1: "bf16[384, 384]" = torch.ops.aten.permute.default(convert_element_type_1, [1, 0]);  convert_element_type_1 = None
        view: "bf16[384, 384]" = torch.ops.aten.reshape.default(convert_element_type, [384, 384]);  convert_element_type = None
        mm: "bf16[384, 384]" = torch.ops.aten.mm.default(view, permute_1)
        view_1: "bf16[1, 384, 384]" = torch.ops.aten.reshape.default(mm, [1, 384, 384]);  mm = None
        permute_2: "bf16[384, 384]" = torch.ops.aten.permute.default(view, [1, 0]);  view = None
        permute_3: "bf16[384, 384]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        return (view_1, primals_1, getitem_1, rsqrt, permute_2, permute_3)
        