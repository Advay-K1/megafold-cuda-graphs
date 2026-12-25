class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[1, 3136]", primals_2: "f32[1, 384, 384, 16]", primals_3: "f32[1, 117, 27, 54, 16]", primals_4: "f32[1, 3136, 128]", primals_5: "f32[128]", primals_6: "f32[128]", primals_7: "f32[128, 32]", primals_8: "f32[16, 16]", primals_9: "f32[16, 16]", primals_10: "f32[16, 16]", primals_11: "i64[1, 3136]"):
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "i64[1, 3159]" = torch.ops.aten.constant_pad_nd.default(primals_1, [0, 23], 0.0);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view: "i64[1, 117, 27]" = torch.ops.aten.reshape.default(constant_pad_nd, [1, 117, 27]);  constant_pad_nd = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2515 in torch_dynamo_resume_in_forward_at_2510, code: row_indices = rearrange(row_indices, "b n w -> b n w 1", w=w)
        view_1: "i64[1, 117, 27, 1]" = torch.ops.aten.reshape.default(view, [1, 117, 27, 1])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2516 in torch_dynamo_resume_in_forward_at_2510, code: col_indices = rearrange(col_indices, "b n w -> b n 1 w", w=w)
        view_2: "i64[1, 117, 1, 27]" = torch.ops.aten.reshape.default(view, [1, 117, 1, 27]);  view = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_1: "i64[1, 118, 1, 27]" = torch.ops.aten.constant_pad_nd.default(view_2, [0, 0, 0, 0, 1, 0], 0.0);  view_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        slice_1: "i64[1, 117, 1, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 0, -1)
        slice_2: "i64[1, 117, 1, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 1, 9223372036854775807);  constant_pad_nd_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        cat: "i64[1, 117, 1, 54]" = torch.ops.aten.cat.default([slice_1, slice_2], -1);  slice_1 = slice_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2519 in torch_dynamo_resume_in_forward_at_2510, code: row_indices, col_indices = torch.broadcast_tensors(row_indices, col_indices)
        expand: "i64[1, 117, 27, 54]" = torch.ops.aten.expand.default(view_1, [1, 117, 27, 54]);  view_1 = None
        expand_1: "i64[1, 117, 27, 54]" = torch.ops.aten.expand.default(cat, [1, 117, 27, 54]);  cat = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        clone: "i64[1, 117, 27, 54]" = torch.ops.aten.clone.default(expand, memory_format = torch.contiguous_format);  expand = None
        view_3: "i64[1, 170586]" = torch.ops.aten.reshape.default(clone, [1, 170586]);  clone = None
        clone_2: "i64[1, 117, 27, 54]" = torch.ops.aten.clone.default(expand_1, memory_format = torch.contiguous_format);  expand_1 = None
        view_4: "i64[1, 170586]" = torch.ops.aten.reshape.default(clone_2, [1, 170586]);  clone_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2526 in torch_dynamo_resume_in_forward_at_2510, code: rowcol_indices = col_indices + row_indices * pairwise_repr_cond.shape[2]
        mul: "i64[1, 170586]" = torch.ops.aten.mul.Tensor(view_3, 384);  view_3 = None
        add: "i64[1, 170586]" = torch.ops.aten.add.Tensor(view_4, mul);  view_4 = mul = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2527 in torch_dynamo_resume_in_forward_at_2510, code: rowcol_indices = repeat(
        unsqueeze: "i64[1, 170586, 1]" = torch.ops.aten.unsqueeze.default(add, 2);  add = None
        expand_2: "i64[1, 170586, 16]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 16])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_5: "f32[1, 147456, 16]" = torch.ops.aten.reshape.default(primals_2, [1, -1, 16]);  primals_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2532 in torch_dynamo_resume_in_forward_at_2510, code: pairwise_repr_cond = pairwise_repr_cond.gather(1, rowcol_indices)
        gather: "f32[1, 170586, 16]" = torch.ops.aten.gather.default(view_5, 1, expand_2);  view_5 = expand_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view_6: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.reshape.default(gather, [1, 117, 27, 54, 16]);  gather = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2535 in torch_dynamo_resume_in_forward_at_2510, code: atompair_feats = pairwise_repr_cond + atompair_feats
        add_1: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.add.Tensor(view_6, primals_3);  view_6 = primals_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        var_mean = torch.ops.aten.var_mean.correction(primals_4, [2], correction = 0, keepdim = True)
        getitem: "f32[1, 3136, 1]" = var_mean[0]
        getitem_1: "f32[1, 3136, 1]" = var_mean[1];  var_mean = None
        add_2: "f32[1, 3136, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 3136, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        sub: "f32[1, 3136, 128]" = torch.ops.aten.sub.Tensor(primals_4, getitem_1)
        mul_1: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_2: "f32[1, 3136, 128]" = torch.ops.aten.mul.Tensor(mul_1, primals_5);  mul_1 = None
        add_3: "f32[1, 3136, 128]" = torch.ops.aten.add.Tensor(mul_2, primals_6);  mul_2 = primals_6 = None
        view_7: "f32[3136, 128]" = torch.ops.aten.reshape.default(add_3, [3136, 128]);  add_3 = None
        mm: "f32[3136, 32]" = torch.ops.aten.mm.default(view_7, primals_7)
        view_8: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(mm, [1, 3136, 32]);  mm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2538 in torch_dynamo_resume_in_forward_at_2510, code: atom_repr_cond = self.atom_repr_to_atompair_feat_cond(atom_feats)
        relu: "f32[1, 3136, 32]" = torch.ops.aten.relu.default(view_8);  view_8 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_2: "f32[1, 3159, 32]" = torch.ops.aten.constant_pad_nd.default(relu, [0, 0, 0, 23], 0.0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view_9: "f32[1, 117, 27, 32]" = torch.ops.aten.reshape.default(constant_pad_nd_2, [1, 117, 27, 32]);  constant_pad_nd_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2541 in torch_dynamo_resume_in_forward_at_2510, code: atom_repr_cond_row, atom_repr_cond_col = atom_repr_cond.chunk(2, dim=-1)
        split = torch.ops.aten.split.Tensor(view_9, 16, -1);  view_9 = None
        getitem_2: "f32[1, 117, 27, 16]" = split[0]
        getitem_3: "f32[1, 117, 27, 16]" = split[1];  split = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_3: "f32[1, 118, 27, 16]" = torch.ops.aten.constant_pad_nd.default(getitem_3, [0, 0, 0, 0, 1, 0], 0.0);  getitem_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        slice_3: "f32[1, 117, 27, 16]" = torch.ops.aten.slice.Tensor(constant_pad_nd_3, 1, 0, -1)
        slice_4: "f32[1, 117, 27, 16]" = torch.ops.aten.slice.Tensor(constant_pad_nd_3, 1, 1, 9223372036854775807);  constant_pad_nd_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        cat_1: "f32[1, 117, 54, 16]" = torch.ops.aten.cat.default([slice_3, slice_4], 2);  slice_3 = slice_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2551 in torch_dynamo_resume_in_forward_at_2510, code: atompair_feats = atompair_feats + atom_repr_cond_row[..., None, :]
        unsqueeze_1: "f32[1, 117, 27, 1, 16]" = torch.ops.aten.unsqueeze.default(getitem_2, 3);  getitem_2 = None
        add_4: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.add.Tensor(add_1, unsqueeze_1);  add_1 = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2552 in torch_dynamo_resume_in_forward_at_2510, code: atompair_feats = atompair_feats + atom_repr_cond_col[..., None, :, :]
        unsqueeze_2: "f32[1, 117, 1, 54, 16]" = torch.ops.aten.unsqueeze.default(cat_1, 2);  cat_1 = None
        add_5: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.add.Tensor(add_4, unsqueeze_2);  add_4 = unsqueeze_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2556 in torch_dynamo_resume_in_forward_at_2510, code: atompair_feats = self.atompair_feats_mlp(atompair_feats) + atompair_feats
        permute_2: "f32[16, 16]" = torch.ops.aten.permute.default(primals_8, [1, 0])
        view_10: "f32[170586, 16]" = torch.ops.aten.reshape.default(add_5, [170586, 16])
        constant_pad_nd_default_2: "f32[170588, 16]" = torch.ops.aten.constant_pad_nd.default(view_10, [0, 0, 0, 2])
        mm_default_2: "f32[170588, 16]" = torch.ops.aten.mm.default(constant_pad_nd_default_2, permute_2);  constant_pad_nd_default_2 = permute_2 = None
        slice_tensor_2: "f32[170586, 16]" = torch.ops.aten.slice.Tensor(mm_default_2, 0, 0, -2);  mm_default_2 = None
        view_11: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.reshape.default(slice_tensor_2, [1, 117, 27, 54, 16]);  slice_tensor_2 = None
        relu_1: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.relu.default(view_11);  view_11 = None
        permute_3: "f32[16, 16]" = torch.ops.aten.permute.default(primals_9, [1, 0])
        view_12: "f32[170586, 16]" = torch.ops.aten.reshape.default(relu_1, [170586, 16])
        constant_pad_nd_default_1: "f32[170588, 16]" = torch.ops.aten.constant_pad_nd.default(view_12, [0, 0, 0, 2])
        mm_default_1: "f32[170588, 16]" = torch.ops.aten.mm.default(constant_pad_nd_default_1, permute_3);  constant_pad_nd_default_1 = permute_3 = None
        slice_tensor_1: "f32[170586, 16]" = torch.ops.aten.slice.Tensor(mm_default_1, 0, 0, -2);  mm_default_1 = None
        view_13: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.reshape.default(slice_tensor_1, [1, 117, 27, 54, 16]);  slice_tensor_1 = None
        relu_2: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.relu.default(view_13);  view_13 = None
        permute_4: "f32[16, 16]" = torch.ops.aten.permute.default(primals_10, [1, 0])
        view_14: "f32[170586, 16]" = torch.ops.aten.reshape.default(relu_2, [170586, 16])
        constant_pad_nd_default: "f32[170588, 16]" = torch.ops.aten.constant_pad_nd.default(view_14, [0, 0, 0, 2])
        mm_default: "f32[170588, 16]" = torch.ops.aten.mm.default(constant_pad_nd_default, permute_4);  constant_pad_nd_default = permute_4 = None
        slice_tensor: "f32[170586, 16]" = torch.ops.aten.slice.Tensor(mm_default, 0, 0, -2);  mm_default = None
        view_15: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.reshape.default(slice_tensor, [1, 117, 27, 54, 16]);  slice_tensor = None
        add_6: "f32[1, 117, 27, 54, 16]" = torch.ops.aten.add.Tensor(view_15, add_5);  view_15 = add_5 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_4: "i64[1, 3159]" = torch.ops.aten.constant_pad_nd.default(primals_11, [0, 23], 0.0);  primals_11 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view_16: "i64[1, 117, 27]" = torch.ops.aten.reshape.default(constant_pad_nd_4, [1, 117, 27]);  constant_pad_nd_4 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_5: "i64[1, 118, 27]" = torch.ops.aten.constant_pad_nd.default(view_16, [0, 0, 1, 0], 0.0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        slice_5: "i64[1, 117, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_5, 1, 0, -1)
        slice_6: "i64[1, 117, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_5, 1, 1, 9223372036854775807);  constant_pad_nd_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        cat_2: "i64[1, 117, 54]" = torch.ops.aten.cat.default([slice_5, slice_6], 2);  slice_5 = slice_6 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2572 in torch_dynamo_resume_in_forward_at_2510, code: atom_parent_ids_rows[..., None], atom_parent_ids_columns[..., None, :]
        unsqueeze_3: "i64[1, 117, 27, 1]" = torch.ops.aten.unsqueeze.default(view_16, 3);  view_16 = None
        unsqueeze_4: "i64[1, 117, 1, 54]" = torch.ops.aten.unsqueeze.default(cat_2, 2);  cat_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2571 in torch_dynamo_resume_in_forward_at_2510, code: windowed_mask = torch.eq(
        eq: "b8[1, 117, 27, 54]" = torch.ops.aten.eq.Tensor(unsqueeze_3, unsqueeze_4);  unsqueeze_3 = unsqueeze_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2556 in torch_dynamo_resume_in_forward_at_2510, code: atompair_feats = self.atompair_feats_mlp(atompair_feats) + atompair_feats
        le: "b8[1, 117, 27, 54, 16]" = torch.ops.aten.le.Scalar(relu_2, 0);  relu_2 = None
        le_1: "b8[1, 117, 27, 54, 16]" = torch.ops.aten.le.Scalar(relu_1, 0);  relu_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2538 in torch_dynamo_resume_in_forward_at_2510, code: atom_repr_cond = self.atom_repr_to_atompair_feat_cond(atom_feats)
        le_2: "b8[1, 3136, 32]" = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        permute_17: "f32[128, 3136]" = torch.ops.aten.permute.default(view_7, [1, 0]);  view_7 = None
        return (eq, add_6, primals_4, primals_5, primals_7, primals_8, primals_9, primals_10, unsqueeze, getitem_1, rsqrt, view_10, view_12, view_14, le, le_1, le_2, permute_17)
        