class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 16384, 384, 32]", primals_2: "b8[1, 16384]", primals_3: "f32[1, 16384, 384, 2]", primals_4: "f32[64, 34]", primals_5: "f32[64, 417]", primals_6: "f32[1, 384, 417]", primals_7: "f32[1, 384, 384, 128]", primals_8: "b8[1, 384]"):
        # No stacktrace found for following nodes
        inductor_seeds_default: "i64[1]" = torch.ops.prims.inductor_seeds.default(1, device(type='cuda', index=0))
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1194 in forward, code: rand = torch.randn((batch, num_msa), device=device)
        inductor_lookup_seed_default: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
        inductor_random_default: "f32[1, 16384]" = torch.ops.prims.inductor_random.default([1, 16384], inductor_lookup_seed_default, 'randn');  inductor_lookup_seed_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1197 in forward, code: rand.masked_fill_(~msa_mask, max_neg_value(msa))
        bitwise_not: "b8[1, 16384]" = torch.ops.aten.bitwise_not.default(primals_2)
        full_default: "f32[]" = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[1, 16384]" = torch.ops.aten.where.self(bitwise_not, full_default, inductor_random_default);  bitwise_not = full_default = inductor_random_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1199 in forward, code: indices = rand.topk(self.max_num_msa, dim=-1).indices
        topk = torch.ops.aten.topk.default(where, 16000);  where = None
        getitem_1: "i64[1, 16000]" = topk[1];  topk = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view: "f32[1, 16384, 12288]" = torch.ops.aten.reshape.default(primals_1, [1, 16384, -1]);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1202 in forward, code: msa_indices = repeat(indices, "b sampled -> b sampled d", d=msa.shape[-1])
        unsqueeze: "i64[1, 16000, 1]" = torch.ops.aten.unsqueeze.default(getitem_1, 2)
        expand: "i64[1, 16000, 12288]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 12288])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1203 in forward, code: msa = msa.gather(1, msa_indices)
        gather: "f32[1, 16000, 12288]" = torch.ops.aten.gather.default(view, 1, expand);  view = expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view_1: "f32[1, 16000, 384, 32]" = torch.ops.aten.reshape.default(gather, [1, 16000, 384, 32]);  gather = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1207 in forward, code: msa_mask = msa_mask.gather(1, indices)
        gather_1: "b8[1, 16000]" = torch.ops.aten.gather.default(primals_2, 1, getitem_1);  primals_2 = getitem_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_2: "f32[1, 16384, 768]" = torch.ops.aten.reshape.default(primals_3, [1, 16384, -1]);  primals_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1211 in forward, code: additional_msa_indices = repeat(
        expand_1: "i64[1, 16000, 768]" = torch.ops.aten.expand.default(unsqueeze, [-1, -1, 768]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1214 in forward, code: additional_msa_feats = additional_msa_feats.gather(1, additional_msa_indices)
        gather_2: "f32[1, 16000, 768]" = torch.ops.aten.gather.default(view_2, 1, expand_1);  view_2 = expand_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view_3: "f32[1, 16000, 384, 2]" = torch.ops.aten.reshape.default(gather_2, [1, 16000, 384, 2]);  gather_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1220 in forward, code: has_msa = reduce(msa_mask, "b s -> b", "any")
        any_1: "b8[1]" = torch.ops.aten.any.dim(gather_1, 1)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1225 in forward, code: msa = torch.cat((msa, additional_msa_feats), dim=-1)
        cat: "f32[1, 16000, 384, 34]" = torch.ops.aten.cat.default([view_1, view_3], -1);  view_1 = view_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1229 in forward, code: msa = self.msa_init_proj(msa)
        convert_element_type: "bf16[1, 16000, 384, 34]" = torch.ops.prims.convert_element_type.default(cat, torch.bfloat16);  cat = None
        convert_element_type_1: "bf16[64, 34]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        permute: "bf16[34, 64]" = torch.ops.aten.permute.default(convert_element_type_1, [1, 0]);  convert_element_type_1 = None
        view_4: "bf16[6144000, 34]" = torch.ops.aten.reshape.default(convert_element_type, [6144000, 34]);  convert_element_type = None
        mm: "bf16[6144000, 64]" = torch.ops.aten.mm.default(view_4, permute);  permute = None
        view_5: "bf16[1, 16000, 384, 64]" = torch.ops.aten.reshape.default(mm, [1, 16000, 384, 64]);  mm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1231 in forward, code: single_msa_feats = self.single_to_msa_feats(single_repr)
        convert_element_type_4: "bf16[1, 384, 417]" = torch.ops.prims.convert_element_type.default(primals_6, torch.bfloat16);  primals_6 = None
        convert_element_type_5: "bf16[64, 417]" = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        permute_1: "bf16[417, 64]" = torch.ops.aten.permute.default(convert_element_type_5, [1, 0]);  convert_element_type_5 = None
        view_6: "bf16[384, 417]" = torch.ops.aten.reshape.default(convert_element_type_4, [384, 417]);  convert_element_type_4 = None
        mm_1: "bf16[384, 64]" = torch.ops.aten.mm.default(view_6, permute_1)
        view_7: "bf16[1, 384, 64]" = torch.ops.aten.reshape.default(mm_1, [1, 384, 64]);  mm_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1233 in forward, code: msa = rearrange(single_msa_feats, "b n d -> b 1 n d") + msa
        view_8: "bf16[1, 1, 384, 64]" = torch.ops.aten.reshape.default(view_7, [1, 1, 384, 64]);  view_7 = None
        add: "bf16[1, 16000, 384, 64]" = torch.ops.aten.add.Tensor(view_8, view_5);  view_8 = view_5 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[1, 384, 384, 128]" = torch.ops.aten.constant_pad_nd.default(primals_7, [0, 0, 0, 0, 0, 0], 0.0);  primals_7 = None
        constant_pad_nd_2: "b8[1, 384]" = torch.ops.aten.constant_pad_nd.default(primals_8, [0, 0], 0.0);  primals_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1254 in forward, code: num_true_in_msa_mask = reduce(msa_mask.type(msa.dtype), "... s -> ...", "sum")
        convert_element_type_8: "bf16[1, 16000]" = torch.ops.prims.convert_element_type.default(gather_1, torch.bfloat16)
        sum_1: "f32[1]" = torch.ops.aten.sum.dim_IntList(convert_element_type_8, [1], dtype = torch.float32);  convert_element_type_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1231 in forward, code: single_msa_feats = self.single_to_msa_feats(single_repr)
        permute_4: "bf16[64, 417]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        return (add, constant_pad_nd_2, constant_pad_nd, gather_1, sum_1, any_1, view_4, view_6, permute_4)
        