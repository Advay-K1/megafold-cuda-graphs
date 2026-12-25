class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384]", getitem_1: "f32[1, 384, 1]", rsqrt: "f32[1, 384, 1]", permute_2: "bf16[384, 384]", permute_3: "bf16[384, 384]", tangents_1: "bf16[1, 384, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        view_2: "bf16[384, 384]" = torch.ops.aten.reshape.default(tangents_1, [384, 384]);  tangents_1 = None
        mm_1: "bf16[384, 384]" = torch.ops.aten.mm.default(permute_2, view_2);  permute_2 = None
        mm_2: "bf16[384, 384]" = torch.ops.aten.mm.default(view_2, permute_3);  view_2 = permute_3 = None
        view_3: "bf16[1, 384, 384]" = torch.ops.aten.reshape.default(mm_2, [1, 384, 384]);  mm_2 = None
        permute_4: "bf16[384, 384]" = torch.ops.aten.permute.default(mm_1, [1, 0]);  mm_1 = None
        convert_element_type_8: "f32[384, 384]" = torch.ops.prims.convert_element_type.default(permute_4, torch.float32);  permute_4 = None
        convert_element_type_9: "f32[1, 384, 384]" = torch.ops.prims.convert_element_type.default(view_3, torch.float32);  view_3 = None
        permute_5: "f32[384, 384]" = torch.ops.aten.permute.default(convert_element_type_8, [1, 0]);  convert_element_type_8 = None
        sub: "f32[1, 384, 384]" = torch.ops.aten.sub.Tensor(primals_1, getitem_1);  primals_1 = getitem_1 = None
        mul: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_7: "f32[1, 384, 384]" = torch.ops.aten.mul.Tensor(convert_element_type_9, mul);  mul = None
        sum_3: "f32[384]" = torch.ops.aten.sum.dim_IntList(mul_7, [0, 1]);  mul_7 = None
        sum_4: "f32[384]" = torch.ops.aten.sum.dim_IntList(convert_element_type_9, [0, 1]);  convert_element_type_9 = None
        return (None, sum_3, sum_4, permute_5)
        