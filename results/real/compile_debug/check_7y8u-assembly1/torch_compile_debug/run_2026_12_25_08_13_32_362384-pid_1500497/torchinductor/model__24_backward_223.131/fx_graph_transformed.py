class GraphModule(torch.nn.Module):
    def forward(self, view_1: "bf16[589824, 108]", tangents_1: "bf16[4, 384, 384, 64]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_5: "bf16[1, 4, 384, 384, 64]" = torch.ops.aten.reshape.default(tangents_1, [1, 4, 384, 384, 64]);  tangents_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1734 in torch_dynamo_resume_in_forward_at_1731, code: templates = self.template_feats_to_embed_input(templates) + pairwise_repr
        sum_1: "f32[1, 1, 384, 384, 64]" = torch.ops.aten.sum.dim_IntList(view_5, [1], True, dtype = torch.float32)
        convert_element_type_4: "bf16[1, 1, 384, 384, 64]" = torch.ops.prims.convert_element_type.default(sum_1, torch.bfloat16);  sum_1 = None
        view_6: "bf16[589824, 64]" = torch.ops.aten.reshape.default(view_5, [589824, 64]);  view_5 = None
        permute_1: "bf16[64, 589824]" = torch.ops.aten.permute.default(view_6, [1, 0]);  view_6 = None
        mm_1: "bf16[64, 108]" = torch.ops.aten.mm.default(permute_1, view_1);  permute_1 = view_1 = None
        convert_element_type_7: "f32[64, 108]" = torch.ops.prims.convert_element_type.default(mm_1, torch.float32);  mm_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1732 in torch_dynamo_resume_in_forward_at_1731, code: pairwise_repr = rearrange(pairwise_repr, "b i j d -> b 1 i j d")
        view_7: "bf16[1, 384, 384, 64]" = torch.ops.aten.reshape.default(convert_element_type_4, [1, 384, 384, 64]);  convert_element_type_4 = None
        return (view_7, convert_element_type_7, None, None, None)
        