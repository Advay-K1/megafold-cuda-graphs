class GraphModule(torch.nn.Module):
    def forward(self, primals_4: "f32[1, 3481, 128]", primals_5: "f32[128]", primals_7: "f32[128, 32]", primals_8: "f32[16, 16]", primals_9: "f32[16, 16]", primals_10: "f32[16, 16]", unsqueeze: "i64[1, 188082, 1]", getitem_1: "f32[1, 3481, 1]", rsqrt: "f32[1, 3481, 1]", view_10: "f32[188082, 16]", view_12: "f32[188082, 16]", view_14: "f32[188082, 16]", le: "b8[1, 129, 27, 54, 16]", le_1: "b8[1, 129, 27, 54, 16]", le_2: "b8[1, 3481, 32]", permute_17: "f32[128, 3481]", tangents_1: "f32[1, 129, 27, 54, 16]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2556 in torch_dynamo_resume_in_forward_at_2510, code: atompair_feats = self.atompair_feats_mlp(atompair_feats) + atompair_feats
        view_16: "f32[188082, 16]" = torch.ops.aten.reshape.default(tangents_1, [188082, 16])
        permute_5: "f32[16, 188082]" = torch.ops.aten.permute.default(view_16, [1, 0])
        mm_4: "f32[16, 16]" = torch.ops.aten.mm.default(permute_5, view_14);  permute_5 = view_14 = None
        permute_4: "f32[16, 16]" = torch.ops.aten.permute.default(primals_10, [1, 0]);  primals_10 = None
        permute_7: "f32[16, 16]" = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        mm_5: "f32[188082, 16]" = torch.ops.aten.mm.default(view_16, permute_7);  view_16 = permute_7 = None
        view_17: "f32[1, 129, 27, 54, 16]" = torch.ops.aten.reshape.default(mm_5, [1, 129, 27, 54, 16]);  mm_5 = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[1, 129, 27, 54, 16]" = torch.ops.aten.where.self(le, full_default, view_17);  le = view_17 = None
        view_18: "f32[188082, 16]" = torch.ops.aten.reshape.default(where, [188082, 16]);  where = None
        permute_9: "f32[16, 188082]" = torch.ops.aten.permute.default(view_18, [1, 0])
        mm_6: "f32[16, 16]" = torch.ops.aten.mm.default(permute_9, view_12);  permute_9 = view_12 = None
        permute_3: "f32[16, 16]" = torch.ops.aten.permute.default(primals_9, [1, 0]);  primals_9 = None
        permute_11: "f32[16, 16]" = torch.ops.aten.permute.default(permute_3, [1, 0]);  permute_3 = None
        mm_7: "f32[188082, 16]" = torch.ops.aten.mm.default(view_18, permute_11);  view_18 = permute_11 = None
        view_19: "f32[1, 129, 27, 54, 16]" = torch.ops.aten.reshape.default(mm_7, [1, 129, 27, 54, 16]);  mm_7 = None
        where_1: "f32[1, 129, 27, 54, 16]" = torch.ops.aten.where.self(le_1, full_default, view_19);  le_1 = view_19 = None
        view_20: "f32[188082, 16]" = torch.ops.aten.reshape.default(where_1, [188082, 16]);  where_1 = None
        permute_13: "f32[16, 188082]" = torch.ops.aten.permute.default(view_20, [1, 0])
        mm_8: "f32[16, 16]" = torch.ops.aten.mm.default(permute_13, view_10);  permute_13 = view_10 = None
        permute_2: "f32[16, 16]" = torch.ops.aten.permute.default(primals_8, [1, 0]);  primals_8 = None
        permute_15: "f32[16, 16]" = torch.ops.aten.permute.default(permute_2, [1, 0]);  permute_2 = None
        mm_9: "f32[188082, 16]" = torch.ops.aten.mm.default(view_20, permute_15);  view_20 = permute_15 = None
        view_21: "f32[1, 129, 27, 54, 16]" = torch.ops.aten.reshape.default(mm_9, [1, 129, 27, 54, 16]);  mm_9 = None
        add_7: "f32[1, 129, 27, 54, 16]" = torch.ops.aten.add.Tensor(tangents_1, view_21);  tangents_1 = view_21 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2552 in torch_dynamo_resume_in_forward_at_2510, code: atompair_feats = atompair_feats + atom_repr_cond_col[..., None, :, :]
        sum_1: "f32[1, 129, 1, 54, 16]" = torch.ops.aten.sum.dim_IntList(add_7, [2], True)
        squeeze: "f32[1, 129, 54, 16]" = torch.ops.aten.squeeze.dim(sum_1, 2);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2551 in torch_dynamo_resume_in_forward_at_2510, code: atompair_feats = atompair_feats + atom_repr_cond_row[..., None, :]
        sum_2: "f32[1, 129, 27, 1, 16]" = torch.ops.aten.sum.dim_IntList(add_7, [3], True)
        squeeze_1: "f32[1, 129, 27, 16]" = torch.ops.aten.squeeze.dim(sum_2, 3);  sum_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        slice_5: "f32[1, 129, 27, 16]" = torch.ops.aten.slice.Tensor(squeeze, 2, 0, 27)
        slice_6: "f32[1, 129, 27, 16]" = torch.ops.aten.slice.Tensor(squeeze, 2, 27, 54);  squeeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        full_default_2: "f32[1, 130, 27, 16]" = torch.ops.aten.full.default([1, 130, 27, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # No stacktrace found for following nodes
        slice_scatter_default: "f32[1, 130, 27, 16]" = torch.ops.aten.slice_scatter.default(full_default_2, slice_6, 1, 1, 9223372036854775807);  slice_6 = None
        slice_scatter_default_1: "f32[1, 130, 27, 16]" = torch.ops.aten.slice_scatter.default(full_default_2, slice_5, 1, 0, -1);  full_default_2 = slice_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        add_8: "f32[1, 130, 27, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default, slice_scatter_default_1);  slice_scatter_default = slice_scatter_default_1 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_4: "f32[1, 129, 27, 16]" = torch.ops.aten.constant_pad_nd.default(add_8, [0, 0, 0, 0, -1, 0]);  add_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2541 in torch_dynamo_resume_in_forward_at_2510, code: atom_repr_cond_row, atom_repr_cond_col = atom_repr_cond.chunk(2, dim=-1)
        cat_2: "f32[1, 129, 27, 32]" = torch.ops.aten.cat.default([squeeze_1, constant_pad_nd_4], 3);  squeeze_1 = constant_pad_nd_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view_22: "f32[1, 3483, 32]" = torch.ops.aten.reshape.default(cat_2, [1, 3483, 32]);  cat_2 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_5: "f32[1, 3481, 32]" = torch.ops.aten.constant_pad_nd.default(view_22, [0, 0, 0, -2]);  view_22 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2538 in torch_dynamo_resume_in_forward_at_2510, code: atom_repr_cond = self.atom_repr_to_atompair_feat_cond(atom_feats)
        where_2: "f32[1, 3481, 32]" = torch.ops.aten.where.self(le_2, full_default, constant_pad_nd_5);  le_2 = full_default = constant_pad_nd_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        view_23: "f32[3481, 32]" = torch.ops.aten.reshape.default(where_2, [3481, 32]);  where_2 = None
        mm_10: "f32[128, 32]" = torch.ops.aten.mm.default(permute_17, view_23);  permute_17 = None
        permute_18: "f32[32, 128]" = torch.ops.aten.permute.default(primals_7, [1, 0]);  primals_7 = None
        constant_pad_nd_default: "f32[3484, 32]" = torch.ops.aten.constant_pad_nd.default(view_23, [0, 0, 0, 3]);  view_23 = None
        mm_default: "f32[3484, 128]" = torch.ops.aten.mm.default(constant_pad_nd_default, permute_18);  constant_pad_nd_default = permute_18 = None
        slice_tensor: "f32[3481, 128]" = torch.ops.aten.slice.Tensor(mm_default, 0, 0, -3);  mm_default = None
        view_24: "f32[1, 3481, 128]" = torch.ops.aten.reshape.default(slice_tensor, [1, 3481, 128]);  slice_tensor = None
        mul_4: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(view_24, primals_5);  primals_5 = None
        mul_5: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul_4, 128)
        sum_3: "f32[1, 3481, 1]" = torch.ops.aten.sum.dim_IntList(mul_4, [2], True)
        sub: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(primals_4, getitem_1);  primals_4 = getitem_1 = None
        mul_1: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_6: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul_4, mul_1);  mul_4 = None
        sum_4: "f32[1, 3481, 1]" = torch.ops.aten.sum.dim_IntList(mul_6, [2], True);  mul_6 = None
        mul_7: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(mul_1, sum_4);  sum_4 = None
        sub_2: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(mul_5, sum_3);  mul_5 = sum_3 = None
        sub_3: "f32[1, 3481, 128]" = torch.ops.aten.sub.Tensor(sub_2, mul_7);  sub_2 = mul_7 = None
        div: "f32[1, 3481, 1]" = torch.ops.aten.div.Tensor(rsqrt, 128);  rsqrt = None
        mul_8: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_9: "f32[1, 3481, 128]" = torch.ops.aten.mul.Tensor(view_24, mul_1);  mul_1 = None
        sum_5: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_9, [0, 1]);  mul_9 = None
        sum_6: "f32[128]" = torch.ops.aten.sum.dim_IntList(view_24, [0, 1]);  view_24 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view_25: "f32[1, 188082, 16]" = torch.ops.aten.reshape.default(add_7, [1, 188082, 16])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2532 in torch_dynamo_resume_in_forward_at_2510, code: pairwise_repr_cond = pairwise_repr_cond.gather(1, rowcol_indices)
        full_default_5: "f32[1, 147456, 16]" = torch.ops.aten.full.default([1, 147456, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2527 in torch_dynamo_resume_in_forward_at_2510, code: rowcol_indices = repeat(
        expand_2: "i64[1, 188082, 16]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 16]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2532 in torch_dynamo_resume_in_forward_at_2510, code: pairwise_repr_cond = pairwise_repr_cond.gather(1, rowcol_indices)
        scatter_add: "f32[1, 147456, 16]" = torch.ops.aten.scatter_add.default(full_default_5, 1, expand_2, view_25);  full_default_5 = expand_2 = view_25 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_26: "f32[1, 384, 384, 16]" = torch.ops.aten.reshape.default(scatter_add, [1, 384, 384, 16]);  scatter_add = None
        return (None, view_26, add_7, mul_8, sum_5, sum_6, mm_10, mm_8, mm_6, mm_4)
        