class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[768, 128]", primals_3: "i64[1, 384]", primals_4: "f32[4, 384, 801]", primals_5: "f32[801]", primals_7: "f32[801, 768]", view: "f32[12096, 128]", constant_pad_nd_1: "i64[1, 385]", bitwise_not: "b8[1, 384, 1]", getitem_1: "f32[4, 384, 1]", rsqrt: "f32[4, 384, 1]", permute_3: "f32[801, 1536]", le_1: "b8[4, 3024, 768]", tangents_1: "f32[4, 384, 768]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2596 in torch_dynamo_resume_in_forward_at_2577, code: tokens = self.cond_tokens_with_cond_single(conditioned_single_repr) + tokens
        sum_2: "f32[1, 384, 768]" = torch.ops.aten.sum.dim_IntList(tangents_1, [0], True)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        view_4: "f32[1536, 768]" = torch.ops.aten.reshape.default(tangents_1, [1536, 768]);  tangents_1 = None
        mm_2: "f32[801, 768]" = torch.ops.aten.mm.default(permute_3, view_4);  permute_3 = None
        permute_4: "f32[768, 801]" = torch.ops.aten.permute.default(primals_7, [1, 0]);  primals_7 = None
        mm_3: "f32[1536, 801]" = torch.ops.aten.mm.default(view_4, permute_4);  view_4 = permute_4 = None
        view_5: "f32[4, 384, 801]" = torch.ops.aten.reshape.default(mm_3, [4, 384, 801]);  mm_3 = None
        mul_3: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(view_5, primals_5);  primals_5 = None
        mul_4: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_3, 801)
        sum_3: "f32[4, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True)
        sub_1: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(primals_4, getitem_1);  primals_4 = getitem_1 = None
        mul: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt);  sub_1 = None
        mul_5: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul_3, mul);  mul_3 = None
        sum_4: "f32[4, 384, 1]" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True);  mul_5 = None
        mul_6: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(mul, sum_4);  sum_4 = None
        sub_3: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(mul_4, sum_3);  mul_4 = sum_3 = None
        sub_4: "f32[4, 384, 801]" = torch.ops.aten.sub.Tensor(sub_3, mul_6);  sub_3 = mul_6 = None
        div_1: "f32[4, 384, 1]" = torch.ops.aten.div.Tensor(rsqrt, 801);  rsqrt = None
        mul_7: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(div_1, sub_4);  div_1 = sub_4 = None
        mul_8: "f32[4, 384, 801]" = torch.ops.aten.mul.Tensor(view_5, mul);  mul = None
        sum_5: "f32[801]" = torch.ops.aten.sum.dim_IntList(mul_8, [0, 1]);  mul_8 = None
        sum_6: "f32[801]" = torch.ops.aten.sum.dim_IntList(view_5, [0, 1]);  view_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:479 in mean_pool_with_lens, code: avg = avg.masked_fill(~mask.unsqueeze(-1), 0.0)
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "f32[1, 384, 768]" = torch.ops.aten.where.self(bitwise_not, full_default, sum_2);  bitwise_not = sum_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:478 in mean_pool_with_lens, code: avg = summed / lens.clamp(min=1).unsqueeze(-1)
        clamp_min: "i64[1, 384]" = torch.ops.aten.clamp_min.default(primals_3, 1);  primals_3 = None
        unsqueeze_1: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(clamp_min, -1);  clamp_min = None
        div_2: "f32[1, 384, 768]" = torch.ops.aten.div.Tensor(where_1, unsqueeze_1);  where_1 = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:515 in sum_pool_with_lens, code: summed = sel_cumsum[:, 1:] - sel_cumsum[:, :-1]
        neg: "f32[1, 384, 768]" = torch.ops.aten.neg.default(div_2)
        full_default_2: "f32[1, 385, 768]" = torch.ops.aten.full.default([1, 385, 768], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # No stacktrace found for following nodes
        slice_scatter_default: "f32[1, 385, 768]" = torch.ops.aten.slice_scatter.default(full_default_2, neg, 1, 0, -1);  neg = None
        slice_scatter_default_1: "f32[1, 385, 768]" = torch.ops.aten.slice_scatter.default(full_default_2, div_2, 1, 1, 9223372036854775807);  full_default_2 = div_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:515 in sum_pool_with_lens, code: summed = sel_cumsum[:, 1:] - sel_cumsum[:, :-1]
        add_3: "f32[1, 385, 768]" = torch.ops.aten.add.Tensor(slice_scatter_default, slice_scatter_default_1);  slice_scatter_default = slice_scatter_default_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:512 in sum_pool_with_lens, code: sel_cumsum = cumsum_feats.gather(-2, cumsum_indices)
        full_default_4: "f32[4, 3025, 768]" = torch.ops.aten.full.default([4, 3025, 768], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:511 in sum_pool_with_lens, code: cumsum_indices = repeat(cumsum_indices, "b n -> b n d", d=cumsum_feats.shape[-1])
        unsqueeze: "i64[1, 385, 1]" = torch.ops.aten.unsqueeze.default(constant_pad_nd_1, 2);  constant_pad_nd_1 = None
        expand: "i64[1, 385, 768]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 768]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:512 in sum_pool_with_lens, code: sel_cumsum = cumsum_feats.gather(-2, cumsum_indices)
        scatter_add: "f32[4, 3025, 768]" = torch.ops.aten.scatter_add.default(full_default_4, -2, expand, add_3);  full_default_4 = expand = add_3 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_2: "f32[4, 3024, 768]" = torch.ops.aten.constant_pad_nd.default(scatter_add, [0, 0, -1, 0]);  scatter_add = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:503 in sum_pool_with_lens, code: cumsum_feats = feats.cumsum(dim=1)
        rev: "f32[4, 3024, 768]" = torch.ops.prims.rev.default(constant_pad_nd_2, [1]);  constant_pad_nd_2 = None
        cumsum_2: "f32[4, 3024, 768]" = torch.ops.aten.cumsum.default(rev, 1);  rev = None
        rev_1: "f32[4, 3024, 768]" = torch.ops.prims.rev.default(cumsum_2, [1]);  cumsum_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2243 in forward, code: atom_feats = self.proj(atom_feats)
        where_2: "f32[4, 3024, 768]" = torch.ops.aten.where.self(le_1, full_default, rev_1);  le_1 = full_default = rev_1 = None
        view_6: "f32[12096, 768]" = torch.ops.aten.reshape.default(where_2, [12096, 768]);  where_2 = None
        permute_7: "f32[768, 12096]" = torch.ops.aten.permute.default(view_6, [1, 0])
        mm_4: "f32[768, 128]" = torch.ops.aten.mm.default(permute_7, view);  permute_7 = view = None
        permute: "f32[128, 768]" = torch.ops.aten.permute.default(primals_1, [1, 0]);  primals_1 = None
        permute_9: "f32[768, 128]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        mm_5: "f32[12096, 128]" = torch.ops.aten.mm.default(view_6, permute_9);  view_6 = permute_9 = None
        view_7: "f32[4, 3024, 128]" = torch.ops.aten.reshape.default(mm_5, [4, 3024, 128]);  mm_5 = None
        return (mm_4, view_7, None, mul_7, sum_5, sum_6, mm_2)
        