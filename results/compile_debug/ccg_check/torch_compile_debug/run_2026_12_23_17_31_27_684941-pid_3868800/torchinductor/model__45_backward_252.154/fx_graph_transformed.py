class GraphModule(torch.nn.Module):
    def forward(self, primals_3: "f32[64, 128]", convert_element_type_1: "bf16[147456, 128]", tangents_1: "f32[1, 64, 384, 384]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_3: "f32[1, 384, 384, 64]" = torch.ops.aten.permute.default(tangents_1, [0, 2, 3, 1]);  tangents_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5960 in to_layers, code: logits = self.to_distogram_logits(symmetrize(pairwise_repr))
        view_2: "f32[147456, 64]" = torch.ops.aten.reshape.default(permute_3, [147456, 64]);  permute_3 = None
        permute_4: "f32[64, 147456]" = torch.ops.aten.permute.default(view_2, [1, 0])
        convert_element_type: "bf16[64, 147456]" = torch.ops.prims.convert_element_type.default(permute_4, torch.bfloat16);  permute_4 = None
        mm_1: "bf16[64, 128]" = torch.ops.aten.mm.default(convert_element_type, convert_element_type_1);  convert_element_type = convert_element_type_1 = None
        permute_5: "bf16[128, 64]" = torch.ops.aten.permute.default(mm_1, [1, 0]);  mm_1 = None
        permute_1: "f32[128, 64]" = torch.ops.aten.permute.default(primals_3, [1, 0]);  primals_3 = None
        permute_6: "f32[64, 128]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        convert_element_type_4: "bf16[147456, 64]" = torch.ops.prims.convert_element_type.default(view_2, torch.bfloat16);  view_2 = None
        convert_element_type_5: "bf16[64, 128]" = torch.ops.prims.convert_element_type.default(permute_6, torch.bfloat16);  permute_6 = None
        mm_2: "bf16[147456, 128]" = torch.ops.aten.mm.default(convert_element_type_4, convert_element_type_5);  convert_element_type_4 = convert_element_type_5 = None
        convert_element_type_8: "f32[147456, 128]" = torch.ops.prims.convert_element_type.default(mm_2, torch.float32);  mm_2 = None
        convert_element_type_9: "f32[128, 64]" = torch.ops.prims.convert_element_type.default(permute_5, torch.float32);  permute_5 = None
        view_3: "f32[1, 384, 384, 128]" = torch.ops.aten.reshape.default(convert_element_type_8, [1, 384, 384, 128]);  convert_element_type_8 = None
        permute_7: "f32[64, 128]" = torch.ops.aten.permute.default(convert_element_type_9, [1, 0]);  convert_element_type_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:266 in symmetrize, code: return t + rearrange(t, "b i j ... -> b j i ...")
        permute_8: "f32[1, 384, 384, 128]" = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3])
        add_1: "f32[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(view_3, permute_8);  view_3 = permute_8 = None
        return (None, add_1, permute_7)
        