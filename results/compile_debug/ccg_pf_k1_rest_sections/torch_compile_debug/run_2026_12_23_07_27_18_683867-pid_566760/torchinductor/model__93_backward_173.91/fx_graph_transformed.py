class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 801]", primals_2: "f32[801]", primals_4: "f32[801, 128]", getitem_1: "f32[1, 384, 1]", rsqrt: "f32[1, 384, 1]", permute_2: "f32[801, 384]", tangents_1: "f32[1, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        view_2: "f32[384, 128]" = torch.ops.aten.reshape.default(tangents_1, [384, 128]);  tangents_1 = None
        constant_pad_nd_default_1: "f32[804, 384]" = torch.ops.aten.constant_pad_nd.default(permute_2, [0, 0, 0, 3]);  permute_2 = None
        mm_default_1: "f32[804, 128]" = torch.ops.aten.mm.default(constant_pad_nd_default_1, view_2);  constant_pad_nd_default_1 = None
        slice_tensor_1: "f32[801, 128]" = torch.ops.aten.slice.Tensor(mm_default_1, 0, 0, -3);  mm_default_1 = None
        permute_3: "f32[128, 801]" = torch.ops.aten.permute.default(primals_4, [1, 0]);  primals_4 = None
        constant_pad_nd_default: "f32[128, 804]" = torch.ops.aten.constant_pad_nd.default(permute_3, [0, 3, 0, 0]);  permute_3 = None
        mm_default: "f32[384, 804]" = torch.ops.aten.mm.default(view_2, constant_pad_nd_default);  view_2 = constant_pad_nd_default = None
        slice_tensor: "f32[384, 801]" = torch.ops.aten.slice.Tensor(mm_default, 1, 0, -3);  mm_default = None
        view_3: "f32[1, 384, 801]" = torch.ops.aten.reshape.default(slice_tensor, [1, 384, 801]);  slice_tensor = None
        mul_3: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(view_3, primals_2);  primals_2 = None
        mul_4: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(mul_3, 801)
        sum_1: "f32[1, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True)
        sub: "f32[1, 384, 801]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  primals_1 = getitem_1 = None
        mul: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_5: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(mul_3, mul);  mul_3 = None
        sum_2: "f32[1, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True);  mul_5 = None
        mul_6: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(mul, sum_2);  sum_2 = None
        sub_2: "f32[1, 384, 801]" = torch.ops.aten.sub.Tensor(mul_4, sum_1);  mul_4 = sum_1 = None
        sub_3: "f32[1, 384, 801]" = torch.ops.aten.sub.Tensor(sub_2, mul_6);  sub_2 = mul_6 = None
        div: "f32[1, 384, 1]" = torch.ops.aten.div.Tensor(rsqrt, 801);  rsqrt = None
        mul_7: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_8: "f32[1, 384, 801]" = torch.ops.aten.mul.Tensor(view_3, mul);  mul = None
        sum_3: "f32[801]" = torch.ops.aten.sum.dim_IntList(mul_8, [0, 1]);  mul_8 = None
        sum_4: "f32[801]" = torch.ops.aten.sum.dim_IntList(view_3, [0, 1]);  view_3 = None
        return (mul_7, sum_3, sum_4, slice_tensor_1)
        