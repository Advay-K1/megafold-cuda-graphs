class GraphModule(torch.nn.Module):
    def forward(self, view_4: "bf16[6144000, 34]", view_6: "bf16[384, 417]", permute_4: "bf16[64, 417]", tangents_1: "bf16[1, 16000, 384, 64]", tangents_2: "f32[1, 384, 384, 128]"):
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_5: "f32[1, 384, 384, 128]" = torch.ops.aten.constant_pad_nd.default(tangents_2, [0, 0, 0, 0, 0, 0]);  tangents_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1233 in forward, code: msa = rearrange(single_msa_feats, "b n d -> b 1 n d") + msa
        sum_2: "f32[1, 1, 384, 64]" = torch.ops.aten.sum.dim_IntList(tangents_1, [1], True, dtype = torch.float32)
        convert_element_type_9: "bf16[1, 1, 384, 64]" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        view_9: "bf16[1, 384, 64]" = torch.ops.aten.reshape.default(convert_element_type_9, [1, 384, 64]);  convert_element_type_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1231 in forward, code: single_msa_feats = self.single_to_msa_feats(single_repr)
        view_10: "bf16[384, 64]" = torch.ops.aten.reshape.default(view_9, [384, 64]);  view_9 = None
        permute_2: "bf16[64, 384]" = torch.ops.aten.permute.default(view_10, [1, 0])
        mm_2: "bf16[64, 417]" = torch.ops.aten.mm.default(permute_2, view_6);  permute_2 = view_6 = None
        mm_3: "bf16[384, 417]" = torch.ops.aten.mm.default(view_10, permute_4);  view_10 = permute_4 = None
        view_11: "bf16[1, 384, 417]" = torch.ops.aten.reshape.default(mm_3, [1, 384, 417]);  mm_3 = None
        convert_element_type_14: "f32[64, 417]" = torch.ops.prims.convert_element_type.default(mm_2, torch.float32);  mm_2 = None
        convert_element_type_15: "f32[1, 384, 417]" = torch.ops.prims.convert_element_type.default(view_11, torch.float32);  view_11 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1229 in forward, code: msa = self.msa_init_proj(msa)
        view_12: "bf16[6144000, 64]" = torch.ops.aten.reshape.default(tangents_1, [6144000, 64]);  tangents_1 = None
        permute_6: "bf16[64, 6144000]" = torch.ops.aten.permute.default(view_12, [1, 0]);  view_12 = None
        mm_4: "bf16[64, 34]" = torch.ops.aten.mm.default(permute_6, view_4);  permute_6 = view_4 = None
        convert_element_type_18: "f32[64, 34]" = torch.ops.prims.convert_element_type.default(mm_4, torch.float32);  mm_4 = None
        return (None, None, None, convert_element_type_18, convert_element_type_14, convert_element_type_15, constant_pad_nd_5, None)
        