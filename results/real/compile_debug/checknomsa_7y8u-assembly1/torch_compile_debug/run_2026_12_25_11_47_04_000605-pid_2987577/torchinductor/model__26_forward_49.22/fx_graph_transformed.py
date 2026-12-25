class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 2994, 384, 32]", primals_2: "b8[1, 2994]", primals_3: "f32[1, 2994, 384, 2]", primals_4: "f32[64, 34]", primals_5: "f32[64, 417]", primals_6: "f32[1, 384, 417]", primals_7: "f32[1, 384, 384, 128]", primals_8: "b8[1, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1220 in forward, code: has_msa = reduce(msa_mask, "b s -> b", "any")
        any_1: "b8[1]" = torch.ops.aten.any.dim(primals_2, 1)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1225 in forward, code: msa = torch.cat((msa, additional_msa_feats), dim=-1)
        cat: "f32[1, 2994, 384, 34]" = torch.ops.aten.cat.default([primals_1, primals_3], -1);  primals_1 = primals_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1229 in forward, code: msa = self.msa_init_proj(msa)
        convert_element_type: "bf16[1, 2994, 384, 34]" = torch.ops.prims.convert_element_type.default(cat, torch.bfloat16);  cat = None
        convert_element_type_1: "bf16[64, 34]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        permute: "bf16[34, 64]" = torch.ops.aten.permute.default(convert_element_type_1, [1, 0]);  convert_element_type_1 = None
        view: "bf16[1149696, 34]" = torch.ops.aten.reshape.default(convert_element_type, [1149696, 34]);  convert_element_type = None
        mm: "bf16[1149696, 64]" = torch.ops.aten.mm.default(view, permute);  permute = None
        view_1: "bf16[1, 2994, 384, 64]" = torch.ops.aten.reshape.default(mm, [1, 2994, 384, 64]);  mm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1231 in forward, code: single_msa_feats = self.single_to_msa_feats(single_repr)
        convert_element_type_4: "bf16[1, 384, 417]" = torch.ops.prims.convert_element_type.default(primals_6, torch.bfloat16);  primals_6 = None
        convert_element_type_5: "bf16[64, 417]" = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        permute_1: "bf16[417, 64]" = torch.ops.aten.permute.default(convert_element_type_5, [1, 0]);  convert_element_type_5 = None
        view_2: "bf16[384, 417]" = torch.ops.aten.reshape.default(convert_element_type_4, [384, 417]);  convert_element_type_4 = None
        mm_1: "bf16[384, 64]" = torch.ops.aten.mm.default(view_2, permute_1)
        view_3: "bf16[1, 384, 64]" = torch.ops.aten.reshape.default(mm_1, [1, 384, 64]);  mm_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1233 in forward, code: msa = rearrange(single_msa_feats, "b n d -> b 1 n d") + msa
        view_4: "bf16[1, 1, 384, 64]" = torch.ops.aten.reshape.default(view_3, [1, 1, 384, 64]);  view_3 = None
        add: "bf16[1, 2994, 384, 64]" = torch.ops.aten.add.Tensor(view_4, view_1);  view_4 = view_1 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[1, 384, 384, 128]" = torch.ops.aten.constant_pad_nd.default(primals_7, [0, 0, 0, 0, 0, 0], 0.0);  primals_7 = None
        constant_pad_nd_2: "b8[1, 384]" = torch.ops.aten.constant_pad_nd.default(primals_8, [0, 0], 0.0);  primals_8 = None
        constant_pad_nd_3: "b8[1, 2994]" = torch.ops.aten.constant_pad_nd.default(primals_2, [0, 0], 0.0);  primals_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1254 in forward, code: num_true_in_msa_mask = reduce(msa_mask.type(msa.dtype), "... s -> ...", "sum")
        convert_element_type_8: "bf16[1, 2994]" = torch.ops.prims.convert_element_type.default(constant_pad_nd_3, torch.bfloat16)
        sum_1: "f32[1]" = torch.ops.aten.sum.dim_IntList(convert_element_type_8, [1], dtype = torch.float32);  convert_element_type_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1231 in forward, code: single_msa_feats = self.single_to_msa_feats(single_repr)
        permute_4: "bf16[64, 417]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        return (add, constant_pad_nd_2, constant_pad_nd, constant_pad_nd_3, sum_1, any_1, view, view_2, permute_4)
        