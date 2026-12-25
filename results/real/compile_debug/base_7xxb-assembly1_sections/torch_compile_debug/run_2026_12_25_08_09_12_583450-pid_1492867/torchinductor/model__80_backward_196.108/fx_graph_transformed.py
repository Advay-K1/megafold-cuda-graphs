class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[4, 2891, 128]", primals_2: "f32[128]", primals_4: "f32[128, 32]", getitem_1: "f32[4, 2891, 1]", rsqrt: "f32[4, 2891, 1]", permute_2: "f32[128, 11564]", tangents_1: "f32[4, 2891, 32]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        view_2: "f32[11564, 32]" = torch.ops.aten.reshape.default(tangents_1, [11564, 32]);  tangents_1 = None
        mm_1: "f32[128, 32]" = torch.ops.aten.mm.default(permute_2, view_2);  permute_2 = None
        permute_3: "f32[32, 128]" = torch.ops.aten.permute.default(primals_4, [1, 0]);  primals_4 = None
        mm_2: "f32[11564, 128]" = torch.ops.aten.mm.default(view_2, permute_3);  view_2 = permute_3 = None
        view_3: "f32[4, 2891, 128]" = torch.ops.aten.reshape.default(mm_2, [4, 2891, 128]);  mm_2 = None
        mul_3: "f32[4, 2891, 128]" = torch.ops.aten.mul.Tensor(view_3, primals_2);  primals_2 = None
        mul_4: "f32[4, 2891, 128]" = torch.ops.aten.mul.Tensor(mul_3, 128)
        sum_1: "f32[4, 2891, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True)
        sub: "f32[4, 2891, 128]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  primals_1 = getitem_1 = None
        mul: "f32[4, 2891, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_5: "f32[4, 2891, 128]" = torch.ops.aten.mul.Tensor(mul_3, mul);  mul_3 = None
        sum_2: "f32[4, 2891, 1]" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True);  mul_5 = None
        mul_6: "f32[4, 2891, 128]" = torch.ops.aten.mul.Tensor(mul, sum_2);  sum_2 = None
        sub_2: "f32[4, 2891, 128]" = torch.ops.aten.sub.Tensor(mul_4, sum_1);  mul_4 = sum_1 = None
        sub_3: "f32[4, 2891, 128]" = torch.ops.aten.sub.Tensor(sub_2, mul_6);  sub_2 = mul_6 = None
        div: "f32[4, 2891, 1]" = torch.ops.aten.div.Tensor(rsqrt, 128);  rsqrt = None
        mul_7: "f32[4, 2891, 128]" = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_8: "f32[4, 2891, 128]" = torch.ops.aten.mul.Tensor(view_3, mul);  mul = None
        sum_3: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_8, [0, 1]);  mul_8 = None
        sum_4: "f32[128]" = torch.ops.aten.sum.dim_IntList(view_3, [0, 1]);  view_3 = None
        return (mul_7, sum_3, sum_4, mm_1)
        