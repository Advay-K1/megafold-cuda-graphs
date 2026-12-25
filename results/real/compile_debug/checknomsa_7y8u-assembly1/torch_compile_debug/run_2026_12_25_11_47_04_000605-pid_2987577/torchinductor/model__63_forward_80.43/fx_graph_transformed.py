class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[128, 3]", primals_2: "f32[4, 3136, 3]", primals_3: "b8[1, 3136]", primals_4: "f32[128]", primals_5: "f32[1, 3136, 128]", primals_6: "f32[4, 384, 801]", primals_7: "f32[801]", primals_8: "f32[801]", primals_9: "f32[801, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2466 in torch_dynamo_resume_in_forward_at_2450, code: noised_atom_pos_feats = self.atom_pos_to_atom_feat(noised_atom_pos)
        permute: "f32[3, 128]" = torch.ops.aten.permute.default(primals_1, [1, 0]);  primals_1 = None
        view: "f32[12544, 3]" = torch.ops.aten.reshape.default(primals_2, [12544, 3]);  primals_2 = None
        mm: "f32[12544, 128]" = torch.ops.aten.mm.default(view, permute);  permute = None
        view_1: "f32[4, 3136, 128]" = torch.ops.aten.reshape.default(mm, [4, 3136, 128]);  mm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2478 in torch_dynamo_resume_in_forward_at_2450, code: missing_atom_mask[..., None], self.missing_atom_feat, noised_atom_pos_feats
        unsqueeze: "b8[1, 3136, 1]" = torch.ops.aten.unsqueeze.default(primals_3, 2)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2477 in torch_dynamo_resume_in_forward_at_2450, code: noised_atom_pos_feats = torch.where(
        where: "f32[4, 3136, 128]" = torch.ops.aten.where.self(unsqueeze, primals_4, view_1);  unsqueeze = primals_4 = view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2483 in torch_dynamo_resume_in_forward_at_2450, code: atom_feats = noised_atom_pos_feats + atom_feats
        add: "f32[4, 3136, 128]" = torch.ops.aten.add.Tensor(where, primals_5);  where = primals_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        var_mean = torch.ops.aten.var_mean.correction(primals_6, [2], correction = 0, keepdim = True)
        getitem: "f32[4, 384, 1]" = var_mean[0]
        getitem_1: "f32[4, 384, 1]" = var_mean[1];  var_mean = None
        add_1: "f32[4, 384, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[4, 384, 1]" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        sub: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(primals_6, getitem_1)
        mul: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul, primals_7);  mul = None
        add_2: "f32[4, 384, 801]" = torch.ops.aten.add.Tensor(mul_1, primals_8);  mul_1 = primals_8 = None
        view_2: "f32[1536, 801]" = torch.ops.aten.reshape.default(add_2, [1536, 801]);  add_2 = None
        mm_1: "f32[1536, 128]" = torch.ops.aten.mm.default(view_2, primals_9)
        view_3: "f32[4, 384, 128]" = torch.ops.aten.reshape.default(mm_1, [4, 384, 128]);  mm_1 = None
        permute_3: "f32[801, 1536]" = torch.ops.aten.permute.default(view_2, [1, 0]);  view_2 = None
        return (view_3, add, primals_3, primals_6, primals_7, primals_9, view, getitem_1, rsqrt, permute_3)
        