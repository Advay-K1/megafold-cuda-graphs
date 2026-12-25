class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[256, 128]", primals_2: "f32[256]", primals_3: "f32[1, 2891, 128]", primals_4: "f32[512, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:207 in forward, code: q = self.to_q(seq)
        convert_element_type: "bf16[1, 2891, 128]" = torch.ops.prims.convert_element_type.default(primals_3, torch.bfloat16);  primals_3 = None
        convert_element_type_1: "bf16[256, 128]" = torch.ops.prims.convert_element_type.default(primals_1, torch.bfloat16);  primals_1 = None
        convert_element_type_2: "bf16[256]" = torch.ops.prims.convert_element_type.default(primals_2, torch.bfloat16);  primals_2 = None
        view: "bf16[2891, 128]" = torch.ops.aten.reshape.default(convert_element_type, [2891, 128]);  convert_element_type = None
        permute: "bf16[128, 256]" = torch.ops.aten.permute.default(convert_element_type_1, [1, 0]);  convert_element_type_1 = None
        addmm: "bf16[2891, 256]" = torch.ops.aten.addmm.default(convert_element_type_2, view, permute);  convert_element_type_2 = None
        view_1: "bf16[1, 2891, 256]" = torch.ops.aten.reshape.default(addmm, [1, 2891, 256]);  addmm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:210 in forward, code: k, v = self.to_kv(context_seq).chunk(2, dim=-1)
        convert_element_type_7: "bf16[512, 128]" = torch.ops.prims.convert_element_type.default(primals_4, torch.bfloat16);  primals_4 = None
        permute_1: "bf16[128, 512]" = torch.ops.aten.permute.default(convert_element_type_7, [1, 0]);  convert_element_type_7 = None
        mm: "bf16[2891, 512]" = torch.ops.aten.mm.default(view, permute_1)
        view_3: "bf16[1, 2891, 512]" = torch.ops.aten.reshape.default(mm, [1, 2891, 512]);  mm = None
        split = torch.ops.aten.split.Tensor(view_3, 256, -1);  view_3 = None
        getitem: "bf16[1, 2891, 256]" = split[0]
        getitem_1: "bf16[1, 2891, 256]" = split[1];  split = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        view_4: "bf16[1, 2891, 4, 64]" = torch.ops.aten.reshape.default(view_1, [1, 2891, 4, 64]);  view_1 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_2: "bf16[1, 4, 2891, 64]" = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3]);  view_4 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        view_5: "bf16[1, 2891, 4, 64]" = torch.ops.aten.reshape.default(getitem, [1, 2891, 4, 64]);  getitem = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_3: "bf16[1, 4, 2891, 64]" = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        view_6: "bf16[1, 2891, 4, 64]" = torch.ops.aten.reshape.default(getitem_1, [1, 2891, 4, 64]);  getitem_1 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_4: "bf16[1, 4, 2891, 64]" = torch.ops.aten.permute.default(view_6, [0, 2, 1, 3]);  view_6 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:210 in forward, code: k, v = self.to_kv(context_seq).chunk(2, dim=-1)
        permute_10: "bf16[512, 128]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:207 in forward, code: q = self.to_q(seq)
        permute_12: "bf16[256, 128]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        return (permute_2, permute_3, permute_4, view, permute_10, permute_12)
        