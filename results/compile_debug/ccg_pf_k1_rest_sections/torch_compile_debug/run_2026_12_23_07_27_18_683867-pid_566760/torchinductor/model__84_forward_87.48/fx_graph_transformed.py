class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[4, 384, 801]", primals_2: "f32[801]", primals_3: "f32[801]", primals_4: "f32[801, 768]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        var_mean = torch.ops.aten.var_mean.correction(primals_1, [2], correction = 0, keepdim = True)
        getitem: "f32[4, 384, 1]" = var_mean[0]
        getitem_1: "f32[4, 384, 1]" = var_mean[1];  var_mean = None
        add: "f32[4, 384, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[4, 384, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1)
        mul: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul, primals_2);  mul = None
        add_1: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(mul_1, primals_3);  mul_1 = primals_3 = None
        view: "f32[1536, 801]" = torch.ops.aten.reshape.default(add_1, [1536, 801]);  add_1 = None
        constant_pad_nd_default: "f32[1536, 804]" = torch.ops.aten.constant_pad_nd.default(view, [0, 3, 0, 0])
        constant_pad_nd_default_1: "f32[804, 768]" = torch.ops.aten.constant_pad_nd.default(primals_4, [0, 0, 0, 3])
        mm_default: "f32[1536, 768]" = torch.ops.aten.mm.default(constant_pad_nd_default, constant_pad_nd_default_1);  constant_pad_nd_default = constant_pad_nd_default_1 = None
        view_1: "f32[4, 384, 768]" = torch.ops.aten.reshape.default(mm_default, [4, 384, 768]);  mm_default = None
        permute_2: "f32[801, 1536]" = torch.ops.aten.permute.default(view, [1, 0]);  view = None
        return (view_1, primals_1, primals_2, primals_4, getitem_1, rsqrt, permute_2)
        