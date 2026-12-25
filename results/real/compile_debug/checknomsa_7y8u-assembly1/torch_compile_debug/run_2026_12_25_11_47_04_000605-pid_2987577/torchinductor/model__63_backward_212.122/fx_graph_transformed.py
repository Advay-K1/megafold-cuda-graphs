class GraphModule(torch.nn.Module):
    def forward(self, primals_3: "b8[1, 3136]", primals_6: "f32[4, 384, 801]", primals_7: "f32[801]", primals_9: "f32[801, 128]", view: "f32[12544, 3]", getitem_1: "f32[4, 384, 1]", rsqrt: "f32[4, 384, 1]", permute_3: "f32[801, 1536]", tangents_1: "f32[4, 384, 128]", tangents_2: "f32[4, 3136, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        view_4: "f32[1536, 128]" = torch.ops.aten.reshape.default(tangents_1, [1536, 128]);  tangents_1 = None
        mm_2: "f32[801, 128]" = torch.ops.aten.mm.default(permute_3, view_4);  permute_3 = None
        permute_4: "f32[128, 801]" = torch.ops.aten.permute.default(primals_9, [1, 0]);  primals_9 = None
        mm_3: "f32[1536, 801]" = torch.ops.aten.mm.default(view_4, permute_4);  view_4 = permute_4 = None
        view_5: "f32[4, 384, 801]" = torch.ops.aten.reshape.default(mm_3, [4, 384, 801]);  mm_3 = None
        mul_3: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(view_5, primals_7);  primals_7 = None
        mul_4: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_3, 801)
        sum_1: "f32[4, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True)
        sub: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(primals_6, getitem_1);  primals_6 = getitem_1 = None
        mul: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_5: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_3, mul);  mul_3 = None
        sum_2: "f32[4, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True);  mul_5 = None
        mul_6: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul, sum_2);  sum_2 = None
        sub_2: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(mul_4, sum_1);  mul_4 = sum_1 = None
        sub_3: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(sub_2, mul_6);  sub_2 = mul_6 = None
        div: "f32[4, 384, 1]" = torch.ops.aten.div.Tensor(rsqrt, 801);  rsqrt = None
        mul_7: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_8: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(view_5, mul);  mul = None
        sum_3: "f32[801]" = torch.ops.aten.sum.dim_IntList(mul_8, [0, 1]);  mul_8 = None
        sum_4: "f32[801]" = torch.ops.aten.sum.dim_IntList(view_5, [0, 1]);  view_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2483 in torch_dynamo_resume_in_forward_at_2450, code: atom_feats = noised_atom_pos_feats + atom_feats
        sum_5: "f32[1, 3136, 128]" = torch.ops.aten.sum.dim_IntList(tangents_2, [0], True)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2477 in torch_dynamo_resume_in_forward_at_2450, code: noised_atom_pos_feats = torch.where(
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2478 in torch_dynamo_resume_in_forward_at_2450, code: missing_atom_mask[..., None], self.missing_atom_feat, noised_atom_pos_feats
        unsqueeze: "b8[1, 3136, 1]" = torch.ops.aten.unsqueeze.default(primals_3, 2);  primals_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2477 in torch_dynamo_resume_in_forward_at_2450, code: noised_atom_pos_feats = torch.where(
        where_1: "f32[4, 3136, 128]" = torch.ops.aten.where.self(unsqueeze, full_default, tangents_2)
        where_2: "f32[4, 3136, 128]" = torch.ops.aten.where.self(unsqueeze, tangents_2, full_default);  unsqueeze = tangents_2 = full_default = None
        sum_6: "f32[1, 1, 128]" = torch.ops.aten.sum.dim_IntList(where_2, [0, 1], True);  where_2 = None
        view_6: "f32[128]" = torch.ops.aten.reshape.default(sum_6, [128]);  sum_6 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2466 in torch_dynamo_resume_in_forward_at_2450, code: noised_atom_pos_feats = self.atom_pos_to_atom_feat(noised_atom_pos)
        view_7: "f32[12544, 128]" = torch.ops.aten.reshape.default(where_1, [12544, 128]);  where_1 = None
        permute_7: "f32[128, 12544]" = torch.ops.aten.permute.default(view_7, [1, 0]);  view_7 = None
        mm_4: "f32[128, 3]" = torch.ops.aten.mm.default(permute_7, view);  permute_7 = view = None
        return (mm_4, None, None, view_6, sum_5, mul_7, sum_3, sum_4, mm_2)
        