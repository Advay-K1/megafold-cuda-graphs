class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[1, 384]", primals_2: "f32[]", primals_3: "f32[1, 64, 384, 384]", primals_4: "f32[1, 3136, 3]", primals_5: "i64[1, 384]", primals_6: "b8[1, 384]", primals_7: "f32[64]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2526 in forward, code: ) = self.zero.type(dtype)
        convert_element_type: "i64[]" = torch.ops.prims.convert_element_type.default(primals_2, torch.int64);  primals_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2530 in forward, code: mask = molecule_atom_lens > 0
        gt: "b8[1, 384]" = torch.ops.aten.gt.Scalar(primals_1, 0);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:669 in to_pairwise_mask, code: return mask_i.unsqueeze(-1) & mask_j.unsqueeze(-2)
        unsqueeze: "b8[1, 384, 1]" = torch.ops.aten.unsqueeze.default(gt, -1)
        unsqueeze_1: "b8[1, 1, 384]" = torch.ops.aten.unsqueeze.default(gt, -2)
        bitwise_and: "b8[1, 384, 384]" = torch.ops.aten.bitwise_and.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1867 in calculate_distogram_labels, code: distogram_atom_coords_indices = repeat(
        unsqueeze_2: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(primals_5, 2);  primals_5 = None
        expand: "i64[1, 384, 3]" = torch.ops.aten.expand.default(unsqueeze_2, [-1, -1, 3]);  unsqueeze_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1870 in calculate_distogram_labels, code: distogram_pos = atom_pos.gather(1, distogram_atom_coords_indices)
        gather: "f32[1, 384, 3]" = torch.ops.aten.gather.default(primals_4, 1, expand);  primals_4 = expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1875 in calculate_distogram_labels, code: distogram_dist = torch.cdist(distogram_pos.float(), distogram_pos.float(), p=2).type(
        pow_1: "f32[1, 384, 3]" = torch.ops.aten.pow.Tensor_Scalar(gather, 2)
        sum_1: "f32[1, 384, 1]" = torch.ops.aten.sum.dim_IntList(pow_1, [-1], True);  pow_1 = None
        full_default: "f32[1, 384, 1]" = torch.ops.aten.full.default([1, 384, 1], 1, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        mul: "f32[1, 384, 3]" = torch.ops.aten.mul.Tensor(gather, -2)
        cat: "f32[1, 384, 5]" = torch.ops.aten.cat.default([mul, sum_1, full_default], -1);  mul = None
        cat_1: "f32[1, 384, 5]" = torch.ops.aten.cat.default([gather, full_default, sum_1], -1);  gather = full_default = sum_1 = None
        permute: "f32[1, 5, 384]" = torch.ops.aten.permute.default(cat_1, [0, 2, 1]);  cat_1 = None
        expand_3: "f32[1, 384, 5]" = torch.ops.aten.expand.default(cat, [1, 384, 5]);  cat = None
        expand_4: "f32[1, 5, 384]" = torch.ops.aten.expand.default(permute, [1, 5, 384]);  permute = None
        squeeze_dim: "f32[384, 5]" = torch.ops.aten.squeeze.dim(expand_3, 0);  expand_3 = None
        squeeze_dim_1: "f32[5, 384]" = torch.ops.aten.squeeze.dim(expand_4, 0);  expand_4 = None
        mm_default: "f32[384, 384]" = torch.ops.aten.mm.default(squeeze_dim, squeeze_dim_1);  squeeze_dim = squeeze_dim_1 = None
        unsqueeze_default: "f32[1, 384, 384]" = torch.ops.aten.unsqueeze.default(mm_default, 0);  mm_default = None
        clamp_min: "f32[1, 384, 384]" = torch.ops.aten.clamp_min.default(unsqueeze_default, 0);  unsqueeze_default = None
        sqrt: "f32[1, 384, 384]" = torch.ops.aten.sqrt.default(clamp_min);  clamp_min = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:94 in distance_to_dgram, code: distance = distance.abs()
        abs_1: "f32[1, 384, 384]" = torch.ops.aten.abs.default(sqrt);  sqrt = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[65]" = torch.ops.aten.constant_pad_nd.default(primals_7, [0, 1], inf);  primals_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:97 in distance_to_dgram, code: low, high = bins[:-1], bins[1:]
        slice_1: "f32[64]" = torch.ops.aten.slice.Tensor(constant_pad_nd, 0, 0, -1)
        slice_2: "f32[64]" = torch.ops.aten.slice.Tensor(constant_pad_nd, 0, 1, 9223372036854775807);  constant_pad_nd = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:103 in distance_to_dgram, code: one_hot = ((distance.unsqueeze(-1) >= low) & (distance.unsqueeze(-1) < high)).long()
        unsqueeze_3: "f32[1, 384, 384, 1]" = torch.ops.aten.unsqueeze.default(abs_1, -1);  abs_1 = None
        ge: "b8[1, 384, 384, 64]" = torch.ops.aten.ge.Tensor(unsqueeze_3, slice_1);  slice_1 = None
        lt: "b8[1, 384, 384, 64]" = torch.ops.aten.lt.Tensor(unsqueeze_3, slice_2);  unsqueeze_3 = slice_2 = None
        bitwise_and_1: "b8[1, 384, 384, 64]" = torch.ops.aten.bitwise_and.Tensor(ge, lt);  ge = lt = None
        convert_element_type_1: "i64[1, 384, 384, 64]" = torch.ops.prims.convert_element_type.default(bitwise_and_1, torch.int64);  bitwise_and_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:106 in distance_to_dgram, code: return one_hot.argmax(dim=-1)
        argmax: "i64[1, 384, 384]" = torch.ops.aten.argmax.default(convert_element_type_1, -1);  convert_element_type_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:669 in to_pairwise_mask, code: return mask_i.unsqueeze(-1) & mask_j.unsqueeze(-2)
        unsqueeze_5: "b8[1, 384, 1]" = torch.ops.aten.unsqueeze.default(primals_6, -1)
        unsqueeze_6: "b8[1, 1, 384]" = torch.ops.aten.unsqueeze.default(primals_6, -2);  primals_6 = None
        bitwise_and_2: "b8[1, 384, 384]" = torch.ops.aten.bitwise_and.Tensor(unsqueeze_5, unsqueeze_6);  unsqueeze_5 = unsqueeze_6 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1884 in calculate_distogram_labels, code: distogram_labels.masked_fill_(~to_pairwise_mask(distogram_mask), self.ignore_index)
        bitwise_not: "b8[1, 384, 384]" = torch.ops.aten.bitwise_not.default(bitwise_and_2);  bitwise_and_2 = None
        full_default_2: "i64[]" = torch.ops.aten.full.default([], -1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "i64[1, 384, 384]" = torch.ops.aten.where.self(bitwise_not, full_default_2, argmax);  bitwise_not = argmax = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1908 in calculate_distogram_loss, code: distogram_labels = torch.where(
        where_1: "i64[1, 384, 384]" = torch.ops.aten.where.self(bitwise_and, where, full_default_2);  bitwise_and = where = full_default_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1911 in calculate_distogram_loss, code: distogram_loss = F.cross_entropy(
        clone: "f32[1, 64, 384, 384]" = torch.ops.aten.clone.default(primals_3, memory_format = torch.contiguous_format)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9568 in forward, code: ) = self.run_trunk(
        prepare_softmax_online_default = torch.ops.prims.prepare_softmax_online.default(clone, 1)
        getitem: "f32[1, 1, 384, 384]" = prepare_softmax_online_default[0]
        getitem_1: "f32[1, 1, 384, 384]" = prepare_softmax_online_default[1];  prepare_softmax_online_default = None
        sub_tensor: "f32[1, 64, 384, 384]" = torch.ops.aten.sub.Tensor(clone, getitem);  clone = None
        exp_default: "f32[1, 64, 384, 384]" = torch.ops.aten.exp.default(sub_tensor);  exp_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1911 in calculate_distogram_loss, code: distogram_loss = F.cross_entropy(
        log: "f32[1, 1, 384, 384]" = torch.ops.aten.log.default(getitem_1);  getitem_1 = None
        sub_1: "f32[1, 64, 384, 384]" = torch.ops.aten.sub.Tensor(sub_tensor, log);  sub_tensor = None
        ne: "b8[1, 384, 384]" = torch.ops.aten.ne.Scalar(where_1, -1)
        full_default_4: "i64[]" = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2: "i64[1, 384, 384]" = torch.ops.aten.where.self(ne, where_1, full_default_4);  full_default_4 = None
        unsqueeze_7: "i64[1, 1, 384, 384]" = torch.ops.aten.unsqueeze.default(where_2, 1);  where_2 = None
        gather_1: "f32[1, 1, 384, 384]" = torch.ops.aten.gather.default(sub_1, 1, unsqueeze_7);  sub_1 = unsqueeze_7 = None
        squeeze: "f32[1, 384, 384]" = torch.ops.aten.squeeze.dim(gather_1, 1);  gather_1 = None
        neg: "f32[1, 384, 384]" = torch.ops.aten.neg.default(squeeze);  squeeze = None
        full_default_5: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_3: "f32[1, 384, 384]" = torch.ops.aten.where.self(ne, neg, full_default_5);  neg = full_default_5 = None
        sum_4: "i64[]" = torch.ops.aten.sum.default(ne);  ne = None
        convert_element_type_2: "f32[]" = torch.ops.prims.convert_element_type.default(sum_4, torch.float32);  sum_4 = None
        sum_5: "f32[]" = torch.ops.aten.sum.default(where_3);  where_3 = None
        div: "f32[]" = torch.ops.aten.div.Tensor(sum_5, convert_element_type_2);  sum_5 = None
        unsqueeze_8: "i64[1, 1, 384, 384]" = torch.ops.aten.unsqueeze.default(where_1, 1);  where_1 = None
        return (div, convert_element_type, gt, primals_3, getitem, log, convert_element_type_2, unsqueeze_8)
        