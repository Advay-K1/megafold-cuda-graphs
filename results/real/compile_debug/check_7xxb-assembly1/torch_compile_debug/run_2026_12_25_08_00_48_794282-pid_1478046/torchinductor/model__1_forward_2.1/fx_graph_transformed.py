class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[128, 3]", primals_2: "f32[1, 2891, 3]", primals_3: "f32[16, 5]", primals_4: "f32[1, 108, 27, 54, 5]", primals_5: "f32[128]", primals_6: "f32[128]", primals_7: "f32[128, 32]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5820 in forward, code: atom_feats = self.to_atom_feats(atom_inputs)
        convert_element_type: "bf16[1, 2891, 3]" = torch.ops.prims.convert_element_type.default(primals_2, torch.bfloat16);  primals_2 = None
        convert_element_type_1: "bf16[128, 3]" = torch.ops.prims.convert_element_type.default(primals_1, torch.bfloat16);  primals_1 = None
        permute: "bf16[3, 128]" = torch.ops.aten.permute.default(convert_element_type_1, [1, 0]);  convert_element_type_1 = None
        view: "bf16[2891, 3]" = torch.ops.aten.reshape.default(convert_element_type, [2891, 3]);  convert_element_type = None
        constant_pad_nd_default: "bf16[2896, 8]" = torch.ops.aten.constant_pad_nd.default(view, [0, 5, 0, 5])
        constant_pad_nd_default_1: "bf16[8, 128]" = torch.ops.aten.constant_pad_nd.default(permute, [0, 0, 0, 5]);  permute = None
        mm_default: "bf16[2896, 128]" = torch.ops.aten.mm.default(constant_pad_nd_default, constant_pad_nd_default_1);  constant_pad_nd_default = constant_pad_nd_default_1 = None
        slice_tensor: "bf16[2891, 128]" = torch.ops.aten.slice.Tensor(mm_default, 0, 0, -5);  mm_default = None
        view_1: "bf16[1, 2891, 128]" = torch.ops.aten.reshape.default(slice_tensor, [1, 2891, 128]);  slice_tensor = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5821 in forward, code: atompair_feats = self.to_atompair_feats(atompair_inputs)
        convert_element_type_4: "bf16[1, 108, 27, 54, 5]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        convert_element_type_5: "bf16[16, 5]" = torch.ops.prims.convert_element_type.default(primals_3, torch.bfloat16);  primals_3 = None
        permute_1: "bf16[5, 16]" = torch.ops.aten.permute.default(convert_element_type_5, [1, 0]);  convert_element_type_5 = None
        view_2: "bf16[157464, 5]" = torch.ops.aten.reshape.default(convert_element_type_4, [157464, 5]);  convert_element_type_4 = None
        mm_1: "bf16[157464, 16]" = torch.ops.aten.mm.default(view_2, permute_1);  permute_1 = None
        view_3: "bf16[1, 108, 27, 54, 16]" = torch.ops.aten.reshape.default(mm_1, [1, 108, 27, 54, 16]);  mm_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        convert_element_type_8: "f32[1, 2891, 128]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32)
        var_mean = torch.ops.aten.var_mean.correction(convert_element_type_8, [2], correction = 0, keepdim = True)
        getitem: "f32[1, 2891, 1]" = var_mean[0]
        getitem_1: "f32[1, 2891, 1]" = var_mean[1];  var_mean = None
        add: "f32[1, 2891, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 2891, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        sub: "f32[1, 2891, 128]" = torch.ops.aten.sub.Tensor(convert_element_type_8, getitem_1);  convert_element_type_8 = None
        mul: "f32[1, 2891, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[1, 2891, 128]" = torch.ops.aten.mul.Tensor(mul, primals_5);  mul = None
        add_1: "f32[1, 2891, 128]" = torch.ops.aten.add.Tensor(mul_1, primals_6);  mul_1 = primals_6 = None
        permute_2: "f32[32, 128]" = torch.ops.aten.permute.default(primals_7, [1, 0]);  primals_7 = None
        convert_element_type_9: "bf16[1, 2891, 128]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        convert_element_type_10: "bf16[32, 128]" = torch.ops.prims.convert_element_type.default(permute_2, torch.bfloat16);  permute_2 = None
        permute_3: "bf16[128, 32]" = torch.ops.aten.permute.default(convert_element_type_10, [1, 0]);  convert_element_type_10 = None
        view_4: "bf16[2891, 128]" = torch.ops.aten.reshape.default(convert_element_type_9, [2891, 128]);  convert_element_type_9 = None
        mm_2: "bf16[2891, 32]" = torch.ops.aten.mm.default(view_4, permute_3)
        view_5: "bf16[1, 2891, 32]" = torch.ops.aten.reshape.default(mm_2, [1, 2891, 32]);  mm_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5831 in forward, code: atom_feats_cond = self.atom_repr_to_atompair_feat_cond(atom_feats)
        relu: "bf16[1, 2891, 32]" = torch.ops.aten.relu.default(view_5);  view_5 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "bf16[1, 2916, 32]" = torch.ops.aten.constant_pad_nd.default(relu, [0, 0, 0, 25], 0.0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:439 in pad_and_window, code: t = rearrange(t, "b (n w) ... -> b n w ...", w=window_size)
        view_6: "bf16[1, 108, 27, 32]" = torch.ops.aten.reshape.default(constant_pad_nd, [1, 108, 27, 32]);  constant_pad_nd = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5835 in forward, code: atom_feats_cond_row, atom_feats_cond_col = atom_feats_cond.chunk(2, dim=-1)
        split = torch.ops.aten.split.Tensor(view_6, 16, -1);  view_6 = None
        getitem_2: "bf16[1, 108, 27, 16]" = split[0]
        getitem_3: "bf16[1, 108, 27, 16]" = split[1];  split = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_1: "bf16[1, 109, 27, 16]" = torch.ops.aten.constant_pad_nd.default(getitem_3, [0, 0, 0, 0, 1, 0], 0.0);  getitem_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:348 in slice_at_dim, code: return t[tuple(colons)]
        slice_1: "bf16[1, 108, 27, 16]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 0, -1)
        slice_2: "bf16[1, 108, 27, 16]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, 1, 1, 9223372036854775807);  constant_pad_nd_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:419 in concat_previous_window, code: t = torch.cat(
        cat: "bf16[1, 108, 54, 16]" = torch.ops.aten.cat.default([slice_1, slice_2], -2);  slice_1 = slice_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5844 in forward, code: atompair_feats = atompair_feats + atom_feats_cond_row[..., None, :]
        unsqueeze: "bf16[1, 108, 27, 1, 16]" = torch.ops.aten.unsqueeze.default(getitem_2, 3);  getitem_2 = None
        add_2: "bf16[1, 108, 27, 54, 16]" = torch.ops.aten.add.Tensor(view_3, unsqueeze);  view_3 = unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5845 in forward, code: atompair_feats = atompair_feats + atom_feats_cond_col[..., None, :, :]
        unsqueeze_1: "bf16[1, 108, 1, 54, 16]" = torch.ops.aten.unsqueeze.default(cat, 2);  cat = None
        add_3: "bf16[1, 108, 27, 54, 16]" = torch.ops.aten.add.Tensor(add_2, unsqueeze_1);  add_2 = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5831 in forward, code: atom_feats_cond = self.atom_repr_to_atompair_feat_cond(atom_feats)
        le: "b8[1, 2891, 32]" = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:567 in forward, code: return F.linear(F.layer_norm(X, (self.K, ), self.WEIGHT, self.BIAS), self.linear_weight.T, self.linear_bias)
        permute_4: "bf16[128, 2891]" = torch.ops.aten.permute.default(view_4, [1, 0]);  view_4 = None
        permute_5: "bf16[32, 128]" = torch.ops.aten.permute.default(permute_3, [1, 0]);  permute_3 = None
        return (view_1, add_3, primals_5, view, view_1, view_2, getitem_1, rsqrt, le, permute_4, permute_5)
        