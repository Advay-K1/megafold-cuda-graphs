class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384]", primals_4: "f32[384, 384]", getitem_1: "f32[1, 384, 1]", rsqrt: "f32[1, 384, 1]", view_2: "f32[384, 417]", permute_6: "f32[384, 384]", tangents_1: "f32[1, 384, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:6272 in forward, code: single_repr = self.single_repr_embed(single_repr) + self.single_inputs_embed(single_inputs_repr)
        view_4: "f32[384, 384]" = torch.ops.aten.reshape.default(tangents_1, [384, 384]);  tangents_1 = None
        permute_3: "f32[384, 384]" = torch.ops.aten.permute.default(view_4, [1, 0])
        mm_2: "f32[384, 417]" = torch.ops.aten.mm.default(permute_3, view_2);  permute_3 = view_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        mm_3: "f32[384, 384]" = torch.ops.aten.mm.default(permute_6, view_4);  permute_6 = None
        permute_7: "f32[384, 384]" = torch.ops.aten.permute.default(primals_4, [1, 0]);  primals_4 = None
        mm_4: "f32[384, 384]" = torch.ops.aten.mm.default(view_4, permute_7);  view_4 = permute_7 = None
        view_6: "f32[1, 384, 384]" = torch.ops.aten.reshape.default(mm_4, [1, 384, 384]);  mm_4 = None
        sub: "f32[1, 384, 384]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  primals_1 = getitem_1 = None
        mul: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_7: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(view_6, mul);  mul = None
        sum_3: "f32[384]" = torch.ops.aten.sum.dim_IntList(mul_7, [0, 1]);  mul_7 = None
        sum_4: "f32[384]" = torch.ops.aten.sum.dim_IntList(view_6, [0, 1]);  view_6 = None
        return (None, sum_3, sum_4, mm_3, mm_2, None)
        