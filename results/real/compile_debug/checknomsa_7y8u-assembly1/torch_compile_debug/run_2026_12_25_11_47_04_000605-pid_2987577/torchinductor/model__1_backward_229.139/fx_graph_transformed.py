class GraphModule(torch.nn.Module):
    def forward(self, primals_5: "f32[128]", view: "bf16[3136, 3]", view_1: "bf16[1, 3136, 128]", view_2: "bf16[170586, 5]", getitem_1: "f32[1, 3136, 1]", rsqrt: "f32[1, 3136, 1]", le: "b8[1, 3136, 32]", permute_4: "bf16[128, 3136]", permute_5: "bf16[32, 128]", tangents_1: "bf16[1, 3136, 128]", tangents_2: "bf16[1, 117, 27, 54, 16]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5845 in forward, code: atompair_feats = atompair_feats + atom_feats_cond_col[..., None, :, :]
        sum_1: "f32[1, 117, 1, 54, 16]" = torch.ops.aten.sum.dim_IntList(tangents_2, [2], True, dtype = torch.float32)
        convert_element_type_13: "bf16[1, 117, 1, 54, 16]" = torch.ops.prims.convert_element_type.default(sum_1, torch.bfloat16);  sum_1 = None
        squeeze: "bf16[1, 117, 54, 16]" = torch.ops.aten.squeeze.dim(convert_element_type_13, 2);  convert_element_type_13 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5844 in forward, code: atompair_feats = atompair_feats + atom_feats_cond_row[..., None, :]
        sum_2: "f32[1, 117, 27, 1, 16]" = torch.ops.aten.sum.dim_IntList(tangents_2, [3], True, dtype = torch.float32)
        convert_element_type_14: "bf16[1, 117, 27, 1, 16]" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        squeeze_1: "bf16[1, 117, 27, 16]" = torch.ops.aten.squeeze.dim(convert_element_type_14, 3);  convert_element_type_14 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        slice_3: "bf16[1, 117, 27, 16]" = torch.ops.aten.slice.Tensor(squeeze, 2, 0, 27)
        slice_4: "bf16[1, 117, 27, 16]" = torch.ops.aten.slice.Tensor(squeeze, 2, 27, 54);  squeeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        full_default: "bf16[1, 118, 27, 16]" = torch.ops.aten.full.default([1, 118, 27, 16], 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # No stacktrace found for following nodes
        slice_scatter_default: "bf16[1, 118, 27, 16]" = torch.ops.aten.slice_scatter.default(full_default, slice_4, 1, 1, 9223372036854775807);  slice_4 = None
        slice_scatter_default_1: "bf16[1, 118, 27, 16]" = torch.ops.aten.slice_scatter.default(full_default, slice_3, 1, 0, -1);  full_default = slice_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        add_4: "bf16[1, 118, 27, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default, slice_scatter_default_1);  slice_scatter_default = slice_scatter_default_1 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_2: "bf16[1, 117, 27, 16]" = torch.ops.aten.constant_pad_nd.default(add_4, [0, 0, 0, 0, -1, 0]);  add_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5835 in forward, code: atom_feats_cond_row, atom_feats_cond_col = atom_feats_cond.chunk(2, dim=-1)
        cat_1: "bf16[1, 117, 27, 32]" = torch.ops.aten.cat.default([squeeze_1, constant_pad_nd_2], 3);  squeeze_1 = constant_pad_nd_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view_7: "bf16[1, 3159, 32]" = torch.ops.aten.reshape.default(cat_1, [1, 3159, 32]);  cat_1 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_3: "bf16[1, 3136, 32]" = torch.ops.aten.constant_pad_nd.default(view_7, [0, 0, 0, -23]);  view_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5831 in forward, code: atom_feats_cond = self.atom_repr_to_atompair_feat_cond(atom_feats)
        full_default_2: "bf16[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "bf16[1, 3136, 32]" = torch.ops.aten.where.self(le, full_default_2, constant_pad_nd_3);  le = full_default_2 = constant_pad_nd_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        view_8: "bf16[3136, 32]" = torch.ops.aten.reshape.default(where, [3136, 32]);  where = None
        mm_3: "bf16[128, 32]" = torch.ops.aten.mm.default(permute_4, view_8);  permute_4 = None
        mm_4: "bf16[3136, 128]" = torch.ops.aten.mm.default(view_8, permute_5);  view_8 = permute_5 = None
        view_9: "bf16[1, 3136, 128]" = torch.ops.aten.reshape.default(mm_4, [1, 3136, 128]);  mm_4 = None
        permute_6: "bf16[32, 128]" = torch.ops.aten.permute.default(mm_3, [1, 0]);  mm_3 = None
        convert_element_type_19: "f32[32, 128]" = torch.ops.prims.convert_element_type.default(permute_6, torch.float32);  permute_6 = None
        convert_element_type_20: "f32[1, 3136, 128]" = torch.ops.prims.convert_element_type.default(view_9, torch.float32);  view_9 = None
        permute_7: "f32[128, 32]" = torch.ops.aten.permute.default(convert_element_type_19, [1, 0]);  convert_element_type_19 = None
        mul_3: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_20, primals_5);  primals_5 = None
        mul_4: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(mul_3, 128)
        sum_3: "f32[1, 3136, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True)
        convert_element_type_8: "f32[1, 3136, 128]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        sub: "f32[1, 3136, 128]" = torch.ops.aten.sub.Tensor(convert_element_type_8, getitem_1);  convert_element_type_8 = getitem_1 = None
        mul: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_5: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(mul_3, mul);  mul_3 = None
        sum_4: "f32[1, 3136, 1]" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True);  mul_5 = None
        mul_6: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(mul, sum_4);  sum_4 = None
        sub_2: "f32[1, 3136, 128]" = torch.ops.aten.sub.Tensor(mul_4, sum_3);  mul_4 = sum_3 = None
        sub_3: "f32[1, 3136, 128]" = torch.ops.aten.sub.Tensor(sub_2, mul_6);  sub_2 = mul_6 = None
        div: "f32[1, 3136, 1]" = torch.ops.aten.div.Tensor(rsqrt, 128);  rsqrt = None
        mul_7: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(div, sub_3);  div = sub_3 = None
        mul_8: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_20, mul);  mul = None
        sum_5: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_8, [0, 1]);  mul_8 = None
        sum_6: "f32[128]" = torch.ops.aten.sum.dim_IntList(convert_element_type_20, [0, 1]);  convert_element_type_20 = None
        convert_element_type_21: "bf16[1, 3136, 128]" = torch.ops.prims.convert_element_type.default(mul_7, torch.bfloat16);  mul_7 = None
        add_5: "bf16[1, 3136, 128]" = torch.ops.aten.add.Tensor(tangents_1, convert_element_type_21);  tangents_1 = convert_element_type_21 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5821 in forward, code: atompair_feats = self.to_atompair_feats(atompair_inputs)
        view_10: "bf16[170586, 16]" = torch.ops.aten.reshape.default(tangents_2, [170586, 16]);  tangents_2 = None
        permute_8: "bf16[16, 170586]" = torch.ops.aten.permute.default(view_10, [1, 0]);  view_10 = None
        mm_5: "bf16[16, 5]" = torch.ops.aten.mm.default(permute_8, view_2);  permute_8 = view_2 = None
        convert_element_type_24: "f32[16, 5]" = torch.ops.prims.convert_element_type.default(mm_5, torch.float32);  mm_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5820 in forward, code: atom_feats = self.to_atom_feats(atom_inputs)
        view_11: "bf16[3136, 128]" = torch.ops.aten.reshape.default(add_5, [3136, 128]);  add_5 = None
        permute_11: "bf16[128, 3136]" = torch.ops.aten.permute.default(view_11, [1, 0]);  view_11 = None
        mm_6: "bf16[128, 3]" = torch.ops.aten.mm.default(permute_11, view);  permute_11 = view = None
        convert_element_type_27: "f32[128, 3]" = torch.ops.prims.convert_element_type.default(mm_6, torch.float32);  mm_6 = None
        return (convert_element_type_27, None, convert_element_type_24, None, sum_5, sum_6, permute_7)
        