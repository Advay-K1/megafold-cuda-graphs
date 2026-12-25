class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[256, 417]", primals_2: "f32[1, 384, 417]", primals_3: "f32[1, 384, 384, 128]", primals_4: "f32[1, 2891, 3]", primals_5: "i64[1, 384]", primals_6: "f32[16]", primals_7: "f32[16, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:240 in forward, code: single_i, single_j = self.proj(t).chunk(2, dim=-1)
        permute: "f32[417, 256]" = torch.ops.aten.permute.default(primals_1, [1, 0]);  primals_1 = None
        view: "f32[384, 417]" = torch.ops.aten.reshape.default(primals_2, [384, 417]);  primals_2 = None
        mm: "f32[384, 256]" = torch.ops.aten.mm.default(view, permute);  permute = None
        view_1: "f32[1, 384, 256]" = torch.ops.aten.reshape.default(mm, [1, 384, 256]);  mm = None
        split = torch.ops.aten.split.Tensor(view_1, 128, -1);  view_1 = None
        getitem: "f32[1, 384, 128]" = split[0]
        getitem_1: "f32[1, 384, 128]" = split[1];  split = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:242 in forward, code: out = single_i[..., None, :] + single_j[:, None, ...]
        unsqueeze: "f32[1, 384, 1, 128]" = torch.ops.aten.unsqueeze.default(getitem, 2);  getitem = None
        unsqueeze_1: "f32[1, 1, 384, 128]" = torch.ops.aten.unsqueeze.default(getitem_1, 1);  getitem_1 = None
        add: "f32[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:6275 in torch_dynamo_resume_in_forward_at_6275, code: pairwise_repr = self.pairwise_repr_embed(pairwise_repr) + self.single_inputs_to_pairwise(single_inputs_repr)
        add_1: "f32[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(primals_3, add);  primals_3 = add = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:6282 in torch_dynamo_resume_in_forward_at_6275, code: molecule_atom_indices = repeat(
        unsqueeze_2: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(primals_5, 2);  primals_5 = None
        expand: "i64[1, 384, 3]" = torch.ops.aten.expand.default(unsqueeze_2, [-1, -1, 3]);  unsqueeze_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:6285 in torch_dynamo_resume_in_forward_at_6275, code: pred_molecule_pos = pred_atom_pos.gather(1, molecule_atom_indices)
        gather: "f32[1, 384, 3]" = torch.ops.aten.gather.default(primals_4, 1, expand);  primals_4 = expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:6289 in torch_dynamo_resume_in_forward_at_6275, code: intermolecule_dist = torch.cdist(
        pow_1: "f32[1, 384, 3]" = torch.ops.aten.pow.Tensor_Scalar(gather, 2)
        sum_1: "f32[1, 384, 1]" = torch.ops.aten.sum.dim_IntList(pow_1, [-1], True);  pow_1 = None
        full_default: "f32[1, 384, 1]" = torch.ops.aten.full.default([1, 384, 1], 1, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        mul: "f32[1, 384, 3]" = torch.ops.aten.mul.Tensor(gather, -2)
        cat: "f32[1, 384, 5]" = torch.ops.aten.cat.default([mul, sum_1, full_default], -1);  mul = None
        cat_1: "f32[1, 384, 5]" = torch.ops.aten.cat.default([gather, full_default, sum_1], -1);  gather = full_default = sum_1 = None
        permute_1: "f32[1, 5, 384]" = torch.ops.aten.permute.default(cat_1, [0, 2, 1]);  cat_1 = None
        expand_3: "f32[1, 384, 5]" = torch.ops.aten.expand.default(cat, [1, 384, 5]);  cat = None
        expand_4: "f32[1, 5, 384]" = torch.ops.aten.expand.default(permute_1, [1, 5, 384]);  permute_1 = None
        squeeze_dim: "f32[384, 5]" = torch.ops.aten.squeeze.dim(expand_3, 0);  expand_3 = None
        squeeze_dim_1: "f32[5, 384]" = torch.ops.aten.squeeze.dim(expand_4, 0);  expand_4 = None
        mm_default: "f32[384, 384]" = torch.ops.aten.mm.default(squeeze_dim, squeeze_dim_1);  squeeze_dim = squeeze_dim_1 = None
        unsqueeze_default: "f32[1, 384, 384]" = torch.ops.aten.unsqueeze.default(mm_default, 0);  mm_default = None
        clamp_min: "f32[1, 384, 384]" = torch.ops.aten.clamp_min.default(unsqueeze_default, 0);  unsqueeze_default = None
        sqrt: "f32[1, 384, 384]" = torch.ops.aten.sqrt.default(clamp_min);  clamp_min = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:94 in distance_to_dgram, code: distance = distance.abs()
        abs_1: "f32[1, 384, 384]" = torch.ops.aten.abs.default(sqrt);  sqrt = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[17]" = torch.ops.aten.constant_pad_nd.default(primals_6, [0, 1], inf);  primals_6 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:97 in distance_to_dgram, code: low, high = bins[:-1], bins[1:]
        slice_1: "f32[16]" = torch.ops.aten.slice.Tensor(constant_pad_nd, 0, 0, -1)
        slice_2: "f32[16]" = torch.ops.aten.slice.Tensor(constant_pad_nd, 0, 1, 9223372036854775807);  constant_pad_nd = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:103 in distance_to_dgram, code: one_hot = ((distance.unsqueeze(-1) >= low) & (distance.unsqueeze(-1) < high)).long()
        unsqueeze_3: "f32[1, 384, 384, 1]" = torch.ops.aten.unsqueeze.default(abs_1, -1);  abs_1 = None
        ge: "b8[1, 384, 384, 16]" = torch.ops.aten.ge.Tensor(unsqueeze_3, slice_1);  slice_1 = None
        lt: "b8[1, 384, 384, 16]" = torch.ops.aten.lt.Tensor(unsqueeze_3, slice_2);  unsqueeze_3 = slice_2 = None
        bitwise_and: "b8[1, 384, 384, 16]" = torch.ops.aten.bitwise_and.Tensor(ge, lt);  ge = lt = None
        convert_element_type: "i64[1, 384, 384, 16]" = torch.ops.prims.convert_element_type.default(bitwise_and, torch.int64);  bitwise_and = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:106 in distance_to_dgram, code: return one_hot.argmax(dim=-1)
        argmax: "i64[1, 384, 384]" = torch.ops.aten.argmax.default(convert_element_type, -1);  convert_element_type = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:6298 in torch_dynamo_resume_in_forward_at_6275, code: # pairformer stack
        embedding: "f32[1, 384, 384, 128]" = torch.ops.aten.embedding.default(primals_7, argmax);  primals_7 = None
        add_2: "f32[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(add_1, embedding);  add_1 = embedding = None
        return (add_2, view, argmax)
        