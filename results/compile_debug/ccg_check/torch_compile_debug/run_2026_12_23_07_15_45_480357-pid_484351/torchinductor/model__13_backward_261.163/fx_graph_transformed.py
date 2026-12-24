class GraphModule(torch.nn.Module):
    def forward(self, primals_7: "i64[1, 384]", view: "bf16[188082, 16]", view_2: "bf16[188082, 16]", view_4: "bf16[188082, 16]", view_6: "bf16[3481, 128]", constant_pad_nd_1: "i64[1, 385]", bitwise_not: "b8[1, 384, 1]", view_8: "bf16[384, 417]", where_1: "i64[1, 384]", permute_8: "bf16[256, 417]", permute_12: "bf16[384, 417]", le_1: "b8[1, 3481, 384]", permute_16: "bf16[384, 128]", permute_20: "bf16[16, 16]", le_2: "b8[1, 129, 27, 54, 16]", permute_24: "bf16[16, 16]", le_3: "b8[1, 129, 27, 54, 16]", permute_28: "bf16[16, 16]", tangents_1: "f32[1, 384, 417]", tangents_2: "f32[1, 384, 384]", tangents_3: "f32[1, 384, 384, 128]", tangents_4: "bf16[1, 129, 27, 54, 16]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5888 in torch_dynamo_resume_in_forward_at_5849, code: pairwise_init = pairwise_init + pairwise_molecule_embed
        convert_element_type_20: "bf16[1, 384, 384, 128]" = torch.ops.prims.convert_element_type.default(tangents_3, torch.bfloat16)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5887 in torch_dynamo_resume_in_forward_at_5849, code: single_init = single_init + single_molecule_embed
        convert_element_type_21: "bf16[1, 384, 384]" = torch.ops.prims.convert_element_type.default(tangents_2, torch.bfloat16)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5882 in torch_dynamo_resume_in_forward_at_5849, code: pairwise_molecule_embed[..., None, :] + pairwise_molecule_embed[..., None, :, :]
        sum_2: "f32[1, 384, 1, 128]" = torch.ops.aten.sum.dim_IntList(tangents_3, [2], True, dtype = torch.float32)
        sum_3: "f32[1, 1, 384, 128]" = torch.ops.aten.sum.dim_IntList(tangents_3, [1], True, dtype = torch.float32);  tangents_3 = None
        squeeze: "f32[1, 384, 128]" = torch.ops.aten.squeeze.dim(sum_3, 1);  sum_3 = None
        squeeze_1: "f32[1, 384, 128]" = torch.ops.aten.squeeze.dim(sum_2, 2);  sum_2 = None
        add_5: "f32[1, 384, 128]" = torch.ops.aten.add.Tensor(squeeze, squeeze_1);  squeeze = squeeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5877 in torch_dynamo_resume_in_forward_at_5849, code: pairwise_molecule_embed = self.pairwise_molecule_embed(molecule_ids)
        eq: "b8[1, 384]" = torch.ops.aten.eq.Scalar(where_1, -1)
        unsqueeze_7: "b8[1, 384, 1]" = torch.ops.aten.unsqueeze.default(eq, -1);  eq = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:479 in mean_pool_with_lens, code: avg = avg.masked_fill(~mask.unsqueeze(-1), 0.0)
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5877 in torch_dynamo_resume_in_forward_at_5849, code: pairwise_molecule_embed = self.pairwise_molecule_embed(molecule_ids)
        where_2: "f32[1, 384, 128]" = torch.ops.aten.where.self(unsqueeze_7, full_default, add_5);  add_5 = None
        full_default_3: "f32[33, 128]" = torch.ops.aten.full.default([33, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index_put: "f32[33, 128]" = torch.ops.aten.index_put_.default(full_default_3, [where_1], where_2, True);  full_default_3 = where_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5875 in torch_dynamo_resume_in_forward_at_5849, code: single_molecule_embed = self.single_molecule_embed(molecule_ids)
        where_3: "f32[1, 384, 384]" = torch.ops.aten.where.self(unsqueeze_7, full_default, tangents_2);  unsqueeze_7 = tangents_2 = None
        full_default_5: "f32[33, 384]" = torch.ops.aten.full.default([33, 384], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index_put_1: "f32[33, 384]" = torch.ops.aten.index_put_.default(full_default_5, [where_1], where_3, True);  full_default_5 = where_1 = where_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:242 in forward, code: out = single_i[..., None, :] + single_j[:, None, ...]
        sum_4: "f32[1, 384, 1, 128]" = torch.ops.aten.sum.dim_IntList(convert_element_type_20, [2], True, dtype = torch.float32)
        convert_element_type_22: "bf16[1, 384, 1, 128]" = torch.ops.prims.convert_element_type.default(sum_4, torch.bfloat16);  sum_4 = None
        sum_5: "f32[1, 1, 384, 128]" = torch.ops.aten.sum.dim_IntList(convert_element_type_20, [1], True, dtype = torch.float32);  convert_element_type_20 = None
        convert_element_type_23: "bf16[1, 1, 384, 128]" = torch.ops.prims.convert_element_type.default(sum_5, torch.bfloat16);  sum_5 = None
        squeeze_2: "bf16[1, 384, 128]" = torch.ops.aten.squeeze.dim(convert_element_type_23, 1);  convert_element_type_23 = None
        squeeze_3: "bf16[1, 384, 128]" = torch.ops.aten.squeeze.dim(convert_element_type_22, 2);  convert_element_type_22 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:240 in forward, code: single_i, single_j = self.proj(t).chunk(2, dim=-1)
        cat_1: "bf16[1, 384, 256]" = torch.ops.aten.cat.default([squeeze_3, squeeze_2], 2);  squeeze_3 = squeeze_2 = None
        view_12: "bf16[384, 256]" = torch.ops.aten.reshape.default(cat_1, [384, 256]);  cat_1 = None
        permute_6: "bf16[256, 384]" = torch.ops.aten.permute.default(view_12, [1, 0])
        constant_pad_nd_default_2: "bf16[384, 424]" = torch.ops.aten.constant_pad_nd.default(view_8, [0, 7, 0, 0])
        mm_default_2: "bf16[256, 424]" = torch.ops.aten.mm.default(permute_6, constant_pad_nd_default_2);  permute_6 = constant_pad_nd_default_2 = None
        slice_tensor_2: "bf16[256, 417]" = torch.ops.aten.slice.Tensor(mm_default_2, 1, 0, -7);  mm_default_2 = None
        constant_pad_nd_default_1: "bf16[256, 424]" = torch.ops.aten.constant_pad_nd.default(permute_8, [0, 7, 0, 0]);  permute_8 = None
        mm_default_1: "bf16[384, 424]" = torch.ops.aten.mm.default(view_12, constant_pad_nd_default_1);  view_12 = constant_pad_nd_default_1 = None
        slice_tensor_1: "bf16[384, 417]" = torch.ops.aten.slice.Tensor(mm_default_1, 1, 0, -7);  mm_default_1 = None
        view_13: "bf16[1, 384, 417]" = torch.ops.aten.reshape.default(slice_tensor_1, [1, 384, 417]);  slice_tensor_1 = None
        convert_element_type_28: "f32[256, 417]" = torch.ops.prims.convert_element_type.default(slice_tensor_2, torch.float32);  slice_tensor_2 = None
        convert_element_type_29: "f32[1, 384, 417]" = torch.ops.prims.convert_element_type.default(view_13, torch.float32);  view_13 = None
        add_6: "f32[1, 384, 417]" = torch.ops.aten.add.Tensor(tangents_1, convert_element_type_29);  tangents_1 = convert_element_type_29 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5866 in torch_dynamo_resume_in_forward_at_5849, code: single_init = self.single_input_to_single_init(single_inputs)
        view_14: "bf16[384, 384]" = torch.ops.aten.reshape.default(convert_element_type_21, [384, 384]);  convert_element_type_21 = None
        permute_10: "bf16[384, 384]" = torch.ops.aten.permute.default(view_14, [1, 0])
        mm_8: "bf16[384, 417]" = torch.ops.aten.mm.default(permute_10, view_8);  permute_10 = view_8 = None
        constant_pad_nd_default: "bf16[384, 424]" = torch.ops.aten.constant_pad_nd.default(permute_12, [0, 7, 0, 0]);  permute_12 = None
        mm_default: "bf16[384, 424]" = torch.ops.aten.mm.default(view_14, constant_pad_nd_default);  view_14 = constant_pad_nd_default = None
        slice_tensor: "bf16[384, 417]" = torch.ops.aten.slice.Tensor(mm_default, 1, 0, -7);  mm_default = None
        view_15: "bf16[1, 384, 417]" = torch.ops.aten.reshape.default(slice_tensor, [1, 384, 417]);  slice_tensor = None
        convert_element_type_34: "f32[384, 417]" = torch.ops.prims.convert_element_type.default(mm_8, torch.float32);  mm_8 = None
        convert_element_type_35: "f32[1, 384, 417]" = torch.ops.prims.convert_element_type.default(view_15, torch.float32);  view_15 = None
        add_7: "f32[1, 384, 417]" = torch.ops.aten.add.Tensor(add_6, convert_element_type_35);  add_6 = convert_element_type_35 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5864 in torch_dynamo_resume_in_forward_at_5849, code: single_inputs = torch.cat((single_inputs, additional_token_feats), dim=-1)
        slice_3: "f32[1, 384, 384]" = torch.ops.aten.slice.Tensor(add_7, 2, 0, 384);  add_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:479 in mean_pool_with_lens, code: avg = avg.masked_fill(~mask.unsqueeze(-1), 0.0)
        where_4: "f32[1, 384, 384]" = torch.ops.aten.where.self(bitwise_not, full_default, slice_3);  bitwise_not = full_default = slice_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:478 in mean_pool_with_lens, code: avg = summed / lens.clamp(min=1).unsqueeze(-1)
        clamp_min: "i64[1, 384]" = torch.ops.aten.clamp_min.default(primals_7, 1);  primals_7 = None
        unsqueeze_1: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(clamp_min, -1);  clamp_min = None
        div_1: "f32[1, 384, 384]" = torch.ops.aten.div.Tensor(where_4, unsqueeze_1);  where_4 = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:515 in sum_pool_with_lens, code: summed = sel_cumsum[:, 1:] - sel_cumsum[:, :-1]
        neg: "f32[1, 384, 384]" = torch.ops.aten.neg.default(div_1)
        full_default_7: "f32[1, 385, 384]" = torch.ops.aten.full.default([1, 385, 384], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # No stacktrace found for following nodes
        slice_scatter_default: "f32[1, 385, 384]" = torch.ops.aten.slice_scatter.default(full_default_7, neg, 1, 0, -1);  neg = None
        slice_scatter_default_1: "f32[1, 385, 384]" = torch.ops.aten.slice_scatter.default(full_default_7, div_1, 1, 1, 9223372036854775807);  full_default_7 = div_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:515 in sum_pool_with_lens, code: summed = sel_cumsum[:, 1:] - sel_cumsum[:, :-1]
        add_8: "f32[1, 385, 384]" = torch.ops.aten.add.Tensor(slice_scatter_default, slice_scatter_default_1);  slice_scatter_default = slice_scatter_default_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:512 in sum_pool_with_lens, code: sel_cumsum = cumsum_feats.gather(-2, cumsum_indices)
        full_default_9: "f32[1, 3482, 384]" = torch.ops.aten.full.default([1, 3482, 384], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:511 in sum_pool_with_lens, code: cumsum_indices = repeat(cumsum_indices, "b n -> b n d", d=cumsum_feats.shape[-1])
        unsqueeze: "i64[1, 385, 1]" = torch.ops.aten.unsqueeze.default(constant_pad_nd_1, 2);  constant_pad_nd_1 = None
        expand: "i64[1, 385, 384]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 384]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:512 in sum_pool_with_lens, code: sel_cumsum = cumsum_feats.gather(-2, cumsum_indices)
        scatter_add: "f32[1, 3482, 384]" = torch.ops.aten.scatter_add.default(full_default_9, -2, expand, add_8);  full_default_9 = expand = add_8 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_2: "f32[1, 3481, 384]" = torch.ops.aten.constant_pad_nd.default(scatter_add, [0, 0, -1, 0]);  scatter_add = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:503 in sum_pool_with_lens, code: cumsum_feats = feats.cumsum(dim=1)
        convert_element_type_36: "bf16[1, 3481, 384]" = torch.ops.prims.convert_element_type.default(constant_pad_nd_2, torch.bfloat16);  constant_pad_nd_2 = None
        rev: "bf16[1, 3481, 384]" = torch.ops.prims.rev.default(convert_element_type_36, [1]);  convert_element_type_36 = None
        cumsum_2: "f32[1, 3481, 384]" = torch.ops.aten.cumsum.default(rev, 1, dtype = torch.float32);  rev = None
        rev_1: "f32[1, 3481, 384]" = torch.ops.prims.rev.default(cumsum_2, [1]);  cumsum_2 = None
        convert_element_type_37: "bf16[1, 3481, 384]" = torch.ops.prims.convert_element_type.default(rev_1, torch.bfloat16);  rev_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2243 in forward, code: atom_feats = self.proj(atom_feats)
        full_default_10: "bf16[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_5: "bf16[1, 3481, 384]" = torch.ops.aten.where.self(le_1, full_default_10, convert_element_type_37);  le_1 = convert_element_type_37 = None
        view_16: "bf16[3481, 384]" = torch.ops.aten.reshape.default(where_5, [3481, 384]);  where_5 = None
        permute_14: "bf16[384, 3481]" = torch.ops.aten.permute.default(view_16, [1, 0])
        mm_10: "bf16[384, 128]" = torch.ops.aten.mm.default(permute_14, view_6);  permute_14 = view_6 = None
        mm_11: "bf16[3481, 128]" = torch.ops.aten.mm.default(view_16, permute_16);  view_16 = permute_16 = None
        view_17: "bf16[1, 3481, 128]" = torch.ops.aten.reshape.default(mm_11, [1, 3481, 128]);  mm_11 = None
        convert_element_type_42: "f32[384, 128]" = torch.ops.prims.convert_element_type.default(mm_10, torch.float32);  mm_10 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5856 in torch_dynamo_resume_in_forward_at_5849, code: atompair_feats = self.atompair_feats_mlp(atompair_feats) + atompair_feats
        view_18: "bf16[188082, 16]" = torch.ops.aten.reshape.default(tangents_4, [188082, 16])
        permute_18: "bf16[16, 188082]" = torch.ops.aten.permute.default(view_18, [1, 0])
        mm_12: "bf16[16, 16]" = torch.ops.aten.mm.default(permute_18, view_4);  permute_18 = view_4 = None
        mm_13: "bf16[188082, 16]" = torch.ops.aten.mm.default(view_18, permute_20);  view_18 = permute_20 = None
        view_19: "bf16[1, 129, 27, 54, 16]" = torch.ops.aten.reshape.default(mm_13, [1, 129, 27, 54, 16]);  mm_13 = None
        convert_element_type_47: "f32[16, 16]" = torch.ops.prims.convert_element_type.default(mm_12, torch.float32);  mm_12 = None
        where_6: "bf16[1, 129, 27, 54, 16]" = torch.ops.aten.where.self(le_2, full_default_10, view_19);  le_2 = view_19 = None
        view_20: "bf16[188082, 16]" = torch.ops.aten.reshape.default(where_6, [188082, 16]);  where_6 = None
        permute_22: "bf16[16, 188082]" = torch.ops.aten.permute.default(view_20, [1, 0])
        mm_14: "bf16[16, 16]" = torch.ops.aten.mm.default(permute_22, view_2);  permute_22 = view_2 = None
        mm_15: "bf16[188082, 16]" = torch.ops.aten.mm.default(view_20, permute_24);  view_20 = permute_24 = None
        view_21: "bf16[1, 129, 27, 54, 16]" = torch.ops.aten.reshape.default(mm_15, [1, 129, 27, 54, 16]);  mm_15 = None
        convert_element_type_52: "f32[16, 16]" = torch.ops.prims.convert_element_type.default(mm_14, torch.float32);  mm_14 = None
        where_7: "bf16[1, 129, 27, 54, 16]" = torch.ops.aten.where.self(le_3, full_default_10, view_21);  le_3 = full_default_10 = view_21 = None
        view_22: "bf16[188082, 16]" = torch.ops.aten.reshape.default(where_7, [188082, 16]);  where_7 = None
        permute_26: "bf16[16, 188082]" = torch.ops.aten.permute.default(view_22, [1, 0])
        mm_16: "bf16[16, 16]" = torch.ops.aten.mm.default(permute_26, view);  permute_26 = view = None
        mm_17: "bf16[188082, 16]" = torch.ops.aten.mm.default(view_22, permute_28);  view_22 = permute_28 = None
        view_23: "bf16[1, 129, 27, 54, 16]" = torch.ops.aten.reshape.default(mm_17, [1, 129, 27, 54, 16]);  mm_17 = None
        add_9: "bf16[1, 129, 27, 54, 16]" = torch.ops.aten.add.Tensor(tangents_4, view_23);  tangents_4 = view_23 = None
        convert_element_type_57: "f32[16, 16]" = torch.ops.prims.convert_element_type.default(mm_16, torch.float32);  mm_16 = None
        return (convert_element_type_57, add_9, convert_element_type_52, convert_element_type_47, convert_element_type_42, view_17, None, None, convert_element_type_34, convert_element_type_28, None, index_put_1, index_put)
        