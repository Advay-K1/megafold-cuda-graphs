class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[16, 16]", primals_2: "bf16[1, 117, 27, 54, 16]", primals_3: "f32[16, 16]", primals_4: "f32[16, 16]", primals_5: "f32[384, 128]", primals_6: "bf16[1, 3136, 128]", primals_7: "i64[1, 384]", primals_8: "f32[1, 384, 33]", primals_9: "f32[384, 417]", primals_10: "f32[256, 417]", primals_11: "i64[1, 384]", primals_12: "f32[33, 384]", primals_13: "f32[33, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5856 in torch_dynamo_resume_in_forward_at_5849, code: atompair_feats = self.atompair_feats_mlp(atompair_feats) + atompair_feats
        convert_element_type: "bf16[16, 16]" = torch.ops.prims.convert_element_type.default(primals_1, torch.bfloat16);  primals_1 = None
        permute: "bf16[16, 16]" = torch.ops.aten.permute.default(convert_element_type, [1, 0]);  convert_element_type = None
        view: "bf16[170586, 16]" = torch.ops.aten.reshape.default(primals_2, [170586, 16])
        mm: "bf16[170586, 16]" = torch.ops.aten.mm.default(view, permute)
        view_1: "bf16[1, 117, 27, 54, 16]" = torch.ops.aten.reshape.default(mm, [1, 117, 27, 54, 16]);  mm = None
        relu: "bf16[1, 117, 27, 54, 16]" = torch.ops.aten.relu.default(view_1);  view_1 = None
        convert_element_type_3: "bf16[16, 16]" = torch.ops.prims.convert_element_type.default(primals_3, torch.bfloat16);  primals_3 = None
        permute_1: "bf16[16, 16]" = torch.ops.aten.permute.default(convert_element_type_3, [1, 0]);  convert_element_type_3 = None
        view_2: "bf16[170586, 16]" = torch.ops.aten.reshape.default(relu, [170586, 16])
        constant_pad_nd_default_1: "bf16[170592, 16]" = torch.ops.aten.constant_pad_nd.default(view_2, [0, 0, 0, 6])
        mm_default_1: "bf16[170592, 16]" = torch.ops.aten.mm.default(constant_pad_nd_default_1, permute_1);  constant_pad_nd_default_1 = None
        slice_tensor_1: "bf16[170586, 16]" = torch.ops.aten.slice.Tensor(mm_default_1, 0, 0, -6);  mm_default_1 = None
        view_3: "bf16[1, 117, 27, 54, 16]" = torch.ops.aten.reshape.default(slice_tensor_1, [1, 117, 27, 54, 16]);  slice_tensor_1 = None
        relu_1: "bf16[1, 117, 27, 54, 16]" = torch.ops.aten.relu.default(view_3);  view_3 = None
        convert_element_type_6: "bf16[16, 16]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        permute_2: "bf16[16, 16]" = torch.ops.aten.permute.default(convert_element_type_6, [1, 0]);  convert_element_type_6 = None
        view_4: "bf16[170586, 16]" = torch.ops.aten.reshape.default(relu_1, [170586, 16])
        constant_pad_nd_default: "bf16[170592, 16]" = torch.ops.aten.constant_pad_nd.default(view_4, [0, 0, 0, 6])
        mm_default: "bf16[170592, 16]" = torch.ops.aten.mm.default(constant_pad_nd_default, permute_2);  constant_pad_nd_default = None
        slice_tensor: "bf16[170586, 16]" = torch.ops.aten.slice.Tensor(mm_default, 0, 0, -6);  mm_default = None
        view_5: "bf16[1, 117, 27, 54, 16]" = torch.ops.aten.reshape.default(slice_tensor, [1, 117, 27, 54, 16]);  slice_tensor = None
        add: "bf16[1, 117, 27, 54, 16]" = torch.ops.aten.add.Tensor(view_5, primals_2);  view_5 = primals_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2243 in forward, code: atom_feats = self.proj(atom_feats)
        convert_element_type_9: "bf16[384, 128]" = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        permute_3: "bf16[128, 384]" = torch.ops.aten.permute.default(convert_element_type_9, [1, 0]);  convert_element_type_9 = None
        view_6: "bf16[3136, 128]" = torch.ops.aten.reshape.default(primals_6, [3136, 128]);  primals_6 = None
        mm_3: "bf16[3136, 384]" = torch.ops.aten.mm.default(view_6, permute_3)
        view_7: "bf16[1, 3136, 384]" = torch.ops.aten.reshape.default(mm_3, [1, 3136, 384]);  mm_3 = None
        relu_2: "bf16[1, 3136, 384]" = torch.ops.aten.relu.default(view_7);  view_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:496 in sum_pool_with_lens, code: mask = lens > 0
        gt: "b8[1, 384]" = torch.ops.aten.gt.Scalar(primals_7, 0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:498 in sum_pool_with_lens, code: lens.sum(dim=-1) <= seq_len
        sum_1: "i64[1]" = torch.ops.aten.sum.dim_IntList(primals_7, [-1])
        le: "b8[1]" = torch.ops.aten.le.Scalar(sum_1, 3136);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:499 in sum_pool_with_lens, code: ).all(), (
        logical_not: "b8[1]" = torch.ops.aten.logical_not.default(le);  le = None
        any_1: "b8[]" = torch.ops.aten.any.dims(logical_not);  logical_not = None
        logical_not_1: "b8[]" = torch.ops.aten.logical_not.default(any_1);  any_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:497 in sum_pool_with_lens, code: assert (
        _assert_async = torch.ops.aten._assert_async.msg(logical_not_1, 'One of the lengths given exceeds the total sequence length of the features passed in.');  logical_not_1 = _assert_async = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:503 in sum_pool_with_lens, code: cumsum_feats = feats.cumsum(dim=1)
        cumsum: "f32[1, 3136, 384]" = torch.ops.aten.cumsum.default(relu_2, 1, dtype = torch.float32)
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[1, 3137, 384]" = torch.ops.aten.constant_pad_nd.default(cumsum, [0, 0, 1, 0], 0.0);  cumsum = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:506 in sum_pool_with_lens, code: cumsum_indices = lens.cumsum(dim=1)
        cumsum_1: "i64[1, 384]" = torch.ops.aten.cumsum.default(primals_7, 1)
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_1: "i64[1, 385]" = torch.ops.aten.constant_pad_nd.default(cumsum_1, [1, 0], 0.0);  cumsum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:511 in sum_pool_with_lens, code: cumsum_indices = repeat(cumsum_indices, "b n -> b n d", d=cumsum_feats.shape[-1])
        unsqueeze: "i64[1, 385, 1]" = torch.ops.aten.unsqueeze.default(constant_pad_nd_1, 2)
        expand: "i64[1, 385, 384]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 384]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:512 in sum_pool_with_lens, code: sel_cumsum = cumsum_feats.gather(-2, cumsum_indices)
        gather: "f32[1, 385, 384]" = torch.ops.aten.gather.default(constant_pad_nd, -2, expand);  constant_pad_nd = expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:515 in sum_pool_with_lens, code: summed = sel_cumsum[:, 1:] - sel_cumsum[:, :-1]
        slice_1: "f32[1, 384, 384]" = torch.ops.aten.slice.Tensor(gather, 1, 1, 9223372036854775807)
        slice_2: "f32[1, 384, 384]" = torch.ops.aten.slice.Tensor(gather, 1, 0, -1);  gather = None
        sub: "f32[1, 384, 384]" = torch.ops.aten.sub.Tensor(slice_1, slice_2);  slice_1 = slice_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:478 in mean_pool_with_lens, code: avg = summed / lens.clamp(min=1).unsqueeze(-1)
        clamp_min: "i64[1, 384]" = torch.ops.aten.clamp_min.default(primals_7, 1)
        unsqueeze_1: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(clamp_min, -1);  clamp_min = None
        div: "f32[1, 384, 384]" = torch.ops.aten.div.Tensor(sub, unsqueeze_1);  sub = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:479 in mean_pool_with_lens, code: avg = avg.masked_fill(~mask.unsqueeze(-1), 0.0)
        unsqueeze_2: "b8[1, 384, 1]" = torch.ops.aten.unsqueeze.default(gt, -1);  gt = None
        bitwise_not: "b8[1, 384, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_2);  unsqueeze_2 = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[1, 384, 384]" = torch.ops.aten.where.self(bitwise_not, full_default, div);  full_default = div = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5864 in torch_dynamo_resume_in_forward_at_5849, code: single_inputs = torch.cat((single_inputs, additional_token_feats), dim=-1)
        cat: "f32[1, 384, 417]" = torch.ops.aten.cat.default([where, primals_8], -1);  where = primals_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5866 in torch_dynamo_resume_in_forward_at_5849, code: single_init = self.single_input_to_single_init(single_inputs)
        convert_element_type_12: "bf16[1, 384, 417]" = torch.ops.prims.convert_element_type.default(cat, torch.bfloat16)
        convert_element_type_13: "bf16[384, 417]" = torch.ops.prims.convert_element_type.default(primals_9, torch.bfloat16);  primals_9 = None
        permute_4: "bf16[417, 384]" = torch.ops.aten.permute.default(convert_element_type_13, [1, 0]);  convert_element_type_13 = None
        view_8: "bf16[384, 417]" = torch.ops.aten.reshape.default(convert_element_type_12, [384, 417]);  convert_element_type_12 = None
        mm_4: "bf16[384, 384]" = torch.ops.aten.mm.default(view_8, permute_4)
        view_9: "bf16[1, 384, 384]" = torch.ops.aten.reshape.default(mm_4, [1, 384, 384]);  mm_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:240 in forward, code: single_i, single_j = self.proj(t).chunk(2, dim=-1)
        convert_element_type_17: "bf16[256, 417]" = torch.ops.prims.convert_element_type.default(primals_10, torch.bfloat16);  primals_10 = None
        permute_5: "bf16[417, 256]" = torch.ops.aten.permute.default(convert_element_type_17, [1, 0]);  convert_element_type_17 = None
        mm_5: "bf16[384, 256]" = torch.ops.aten.mm.default(view_8, permute_5)
        view_11: "bf16[1, 384, 256]" = torch.ops.aten.reshape.default(mm_5, [1, 384, 256]);  mm_5 = None
        split = torch.ops.aten.split.Tensor(view_11, 128, -1);  view_11 = None
        getitem: "bf16[1, 384, 128]" = split[0]
        getitem_1: "bf16[1, 384, 128]" = split[1];  split = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:242 in forward, code: out = single_i[..., None, :] + single_j[:, None, ...]
        unsqueeze_3: "bf16[1, 384, 1, 128]" = torch.ops.aten.unsqueeze.default(getitem, 2);  getitem = None
        unsqueeze_4: "bf16[1, 1, 384, 128]" = torch.ops.aten.unsqueeze.default(getitem_1, 1);  getitem_1 = None
        add_1: "bf16[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(unsqueeze_3, unsqueeze_4);  unsqueeze_3 = unsqueeze_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5872 in torch_dynamo_resume_in_forward_at_5849, code: molecule_ids >= 0, molecule_ids, NUM_HUMAN_AMINO_ACIDS
        ge: "b8[1, 384]" = torch.ops.aten.ge.Scalar(primals_11, 0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5871 in torch_dynamo_resume_in_forward_at_5849, code: molecule_ids = torch.where(
        full_default_1: "i64[]" = torch.ops.aten.full.default([], 20, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "i64[1, 384]" = torch.ops.aten.where.self(ge, primals_11, full_default_1);  ge = primals_11 = full_default_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5875 in torch_dynamo_resume_in_forward_at_5849, code: single_molecule_embed = self.single_molecule_embed(molecule_ids)
        embedding: "f32[1, 384, 384]" = torch.ops.aten.embedding.default(primals_12, where_1);  primals_12 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5877 in torch_dynamo_resume_in_forward_at_5849, code: pairwise_molecule_embed = self.pairwise_molecule_embed(molecule_ids)
        embedding_1: "f32[1, 384, 128]" = torch.ops.aten.embedding.default(primals_13, where_1);  primals_13 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5882 in torch_dynamo_resume_in_forward_at_5849, code: pairwise_molecule_embed[..., None, :] + pairwise_molecule_embed[..., None, :, :]
        unsqueeze_5: "f32[1, 384, 1, 128]" = torch.ops.aten.unsqueeze.default(embedding_1, 2)
        unsqueeze_6: "f32[1, 1, 384, 128]" = torch.ops.aten.unsqueeze.default(embedding_1, 1);  embedding_1 = None
        add_2: "f32[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(unsqueeze_5, unsqueeze_6);  unsqueeze_5 = unsqueeze_6 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5887 in torch_dynamo_resume_in_forward_at_5849, code: single_init = single_init + single_molecule_embed
        add_3: "f32[1, 384, 384]" = torch.ops.aten.add.Tensor(view_9, embedding);  view_9 = embedding = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5888 in torch_dynamo_resume_in_forward_at_5849, code: pairwise_init = pairwise_init + pairwise_molecule_embed
        add_4: "f32[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(add_1, add_2);  add_1 = add_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:240 in forward, code: single_i, single_j = self.proj(t).chunk(2, dim=-1)
        permute_8: "bf16[256, 417]" = torch.ops.aten.permute.default(permute_5, [1, 0]);  permute_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5866 in torch_dynamo_resume_in_forward_at_5849, code: single_init = self.single_input_to_single_init(single_inputs)
        permute_12: "bf16[384, 417]" = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2243 in forward, code: atom_feats = self.proj(atom_feats)
        le_1: "b8[1, 3136, 384]" = torch.ops.aten.le.Scalar(relu_2, 0);  relu_2 = None
        permute_16: "bf16[384, 128]" = torch.ops.aten.permute.default(permute_3, [1, 0]);  permute_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5856 in torch_dynamo_resume_in_forward_at_5849, code: atompair_feats = self.atompair_feats_mlp(atompair_feats) + atompair_feats
        permute_20: "bf16[16, 16]" = torch.ops.aten.permute.default(permute_2, [1, 0]);  permute_2 = None
        le_2: "b8[1, 117, 27, 54, 16]" = torch.ops.aten.le.Scalar(relu_1, 0);  relu_1 = None
        permute_24: "bf16[16, 16]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        le_3: "b8[1, 117, 27, 54, 16]" = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        permute_28: "bf16[16, 16]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (cat, add_3, add_4, add, primals_7, view, view_2, view_4, view_6, constant_pad_nd_1, bitwise_not, view_8, where_1, permute_8, permute_12, le_1, permute_16, permute_20, le_2, permute_24, le_3, permute_28)
        