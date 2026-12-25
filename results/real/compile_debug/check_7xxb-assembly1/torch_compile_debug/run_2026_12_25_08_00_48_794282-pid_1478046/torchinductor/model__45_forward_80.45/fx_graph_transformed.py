class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 2891, 128]", primals_2: "f32[1, 384, 384, 128]", primals_3: "f32[64, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:266 in symmetrize, code: return t + rearrange(t, "b i j ... -> b j i ...")
        permute: "f32[1, 384, 384, 128]" = torch.ops.aten.permute.default(primals_2, [0, 2, 1, 3])
        add: "f32[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(primals_2, permute);  primals_2 = permute = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5960 in to_layers, code: logits = self.to_distogram_logits(symmetrize(pairwise_repr))
        permute_1: "f32[128, 64]" = torch.ops.aten.permute.default(primals_3, [1, 0])
        view: "f32[147456, 128]" = torch.ops.aten.reshape.default(add, [147456, 128]);  add = None
        mm: "f32[147456, 64]" = torch.ops.aten.mm.default(view, permute_1);  permute_1 = None
        view_1: "f32[1, 384, 384, 64]" = torch.ops.aten.reshape.default(mm, [1, 384, 384, 64]);  mm = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_2: "f32[1, 64, 384, 384]" = torch.ops.aten.permute.default(view_1, [0, 3, 1, 2]);  view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5960 in to_layers, code: logits = self.to_distogram_logits(symmetrize(pairwise_repr))
        convert_element_type_1: "bf16[147456, 128]" = torch.ops.prims.convert_element_type.default(view, torch.bfloat16);  view = None
        return (permute_2, primals_3, convert_element_type_1)
        