class GraphModule(torch.nn.Module):
    def forward(self, view: "bf16[196608, 34]", view_2: "bf16[384, 417]", permute_4: "bf16[64, 417]", tangents_1: "bf16[1, 512, 384, 64]", tangents_2: "f32[1, 384, 384, 128]"):
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_5: "f32[1, 384, 384, 128]" = torch.ops.aten.constant_pad_nd.default(tangents_2, [0, 0, 0, 0, 0, 0]);  tangents_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1233 in forward, code: msa = rearrange(single_msa_feats, "b n d -> b 1 n d") + msa
        sum_2: "f32[1, 1, 384, 64]" = torch.ops.aten.sum.dim_IntList(tangents_1, [1], True, dtype = torch.float32)
        convert_element_type_9: "bf16[1, 1, 384, 64]" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        view_5: "bf16[1, 384, 64]" = torch.ops.aten.reshape.default(convert_element_type_9, [1, 384, 64]);  convert_element_type_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1231 in forward, code: single_msa_feats = self.single_to_msa_feats(single_repr)
        view_6: "bf16[384, 64]" = torch.ops.aten.reshape.default(view_5, [384, 64]);  view_5 = None
        permute_2: "bf16[64, 384]" = torch.ops.aten.permute.default(view_6, [1, 0])
        constant_pad_nd_default: "bf16[384, 424]" = torch.ops.aten.constant_pad_nd.default(view_2, [0, 7, 0, 0]);  view_2 = None
        mm_default: "bf16[64, 424]" = torch.ops.aten.mm.default(permute_2, constant_pad_nd_default);  permute_2 = constant_pad_nd_default = None
        slice_tensor: "bf16[64, 417]" = torch.ops.aten.slice.Tensor(mm_default, 1, 0, -7);  mm_default = None
        mm_3: "bf16[384, 417]" = torch.ops.aten.mm.default(view_6, permute_4);  view_6 = permute_4 = None
        view_7: "bf16[1, 384, 417]" = torch.ops.aten.reshape.default(mm_3, [1, 384, 417]);  mm_3 = None
        convert_element_type_14: "f32[64, 417]" = torch.ops.prims.convert_element_type.default(slice_tensor, torch.float32);  slice_tensor = None
        convert_element_type_15: "f32[1, 384, 417]" = torch.ops.prims.convert_element_type.default(view_7, torch.float32);  view_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1229 in forward, code: msa = self.msa_init_proj(msa)
        view_8: "bf16[196608, 64]" = torch.ops.aten.reshape.default(tangents_1, [196608, 64]);  tangents_1 = None
        permute_6: "bf16[64, 196608]" = torch.ops.aten.permute.default(view_8, [1, 0]);  view_8 = None
        mm_4: "bf16[64, 34]" = torch.ops.aten.mm.default(permute_6, view);  permute_6 = view = None
        convert_element_type_18: "f32[64, 34]" = torch.ops.prims.convert_element_type.default(mm_4, torch.float32);  mm_4 = None
        return (None, None, None, convert_element_type_18, convert_element_type_14, convert_element_type_15, constant_pad_nd_5, None)
        