class GraphModule(torch.nn.Module):
    def forward(self, view: "bf16[3481, 128]", permute_10: "bf16[512, 128]", permute_12: "bf16[256, 128]", tangents_1: "bf16[1, 4, 3481, 64]", tangents_2: "bf16[1, 4, 3481, 64]", tangents_3: "bf16[1, 4, 3481, 64]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_5: "bf16[1, 3481, 4, 64]" = torch.ops.aten.permute.default(tangents_3, [0, 2, 1, 3]);  tangents_3 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        clone: "bf16[1, 3481, 4, 64]" = torch.ops.aten.clone.default(permute_5, memory_format = torch.contiguous_format);  permute_5 = None
        view_7: "bf16[1, 3481, 256]" = torch.ops.aten.view.default(clone, [1, 3481, 256]);  clone = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_6: "bf16[1, 3481, 4, 64]" = torch.ops.aten.permute.default(tangents_2, [0, 2, 1, 3]);  tangents_2 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        clone_1: "bf16[1, 3481, 4, 64]" = torch.ops.aten.clone.default(permute_6, memory_format = torch.contiguous_format);  permute_6 = None
        view_8: "bf16[1, 3481, 256]" = torch.ops.aten.view.default(clone_1, [1, 3481, 256]);  clone_1 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_7: "bf16[1, 3481, 4, 64]" = torch.ops.aten.permute.default(tangents_1, [0, 2, 1, 3]);  tangents_1 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        clone_2: "bf16[1, 3481, 4, 64]" = torch.ops.aten.clone.default(permute_7, memory_format = torch.contiguous_format);  permute_7 = None
        view_9: "bf16[1, 3481, 256]" = torch.ops.aten.view.default(clone_2, [1, 3481, 256]);  clone_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:210 in forward, code: k, v = self.to_kv(context_seq).chunk(2, dim=-1)
        cat: "bf16[1, 3481, 512]" = torch.ops.aten.cat.default([view_8, view_7], 2);  view_8 = view_7 = None
        view_10: "bf16[3481, 512]" = torch.ops.aten.view.default(cat, [3481, 512]);  cat = None
        permute_8: "bf16[512, 3481]" = torch.ops.aten.permute.default(view_10, [1, 0])
        constant_pad_nd_default: "bf16[512, 3488]" = torch.ops.aten.constant_pad_nd.default(permute_8, [0, 7, 0, 0]);  permute_8 = None
        constant_pad_nd_default_1: "bf16[3488, 128]" = torch.ops.aten.constant_pad_nd.default(view, [0, 0, 0, 7])
        mm_default: "bf16[512, 128]" = torch.ops.aten.mm.default(constant_pad_nd_default, constant_pad_nd_default_1);  constant_pad_nd_default = constant_pad_nd_default_1 = None
        mm_2: "bf16[3481, 128]" = torch.ops.aten.mm.default(view_10, permute_10);  view_10 = permute_10 = None
        view_11: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(mm_2, [1, 3481, 128]);  mm_2 = None
        convert_element_type_14: "f32[512, 128]" = torch.ops.prims.convert_element_type.default(mm_default, torch.float32);  mm_default = None
        convert_element_type_15: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(view_11, torch.float32);  view_11 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:207 in forward, code: q = self.to_q(seq)
        view_12: "bf16[3481, 256]" = torch.ops.aten.view.default(view_9, [3481, 256]);  view_9 = None
        mm_3: "bf16[3481, 128]" = torch.ops.aten.mm.default(view_12, permute_12);  permute_12 = None
        permute_13: "bf16[256, 3481]" = torch.ops.aten.permute.default(view_12, [1, 0])
        mm_4: "bf16[256, 128]" = torch.ops.aten.mm.default(permute_13, view);  permute_13 = view = None
        sum_1: "f32[1, 256]" = torch.ops.aten.sum.dim_IntList(view_12, [0], True, dtype = torch.float32);  view_12 = None
        view_13: "f32[256]" = torch.ops.aten.view.default(sum_1, [256]);  sum_1 = None
        view_14: "bf16[1, 3481, 128]" = torch.ops.aten.view.default(mm_3, [1, 3481, 128]);  mm_3 = None
        convert_element_type_default: "f32[256]" = torch.ops.prims.convert_element_type.default(view_13, torch.float32);  view_13 = None
        convert_element_type_22: "f32[256, 128]" = torch.ops.prims.convert_element_type.default(mm_4, torch.float32);  mm_4 = None
        convert_element_type_23: "f32[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(view_14, torch.float32);  view_14 = None
        add: "f32[1, 3481, 128]" = torch.ops.aten.add.Tensor(convert_element_type_15, convert_element_type_23);  convert_element_type_15 = convert_element_type_23 = None
        return (convert_element_type_22, convert_element_type_default, add, convert_element_type_14)
        