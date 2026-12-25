class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[1, 384, 384, 64]", primals_2: "f32[64, 108]", primals_3: "f32[1, 4, 384, 384, 108]", primals_4: "b8[1, 4]", primals_5: "b8[1, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1732 in torch_dynamo_resume_in_forward_at_1731, code: pairwise_repr = rearrange(pairwise_repr, "b i j d -> b 1 i j d")
        view: "bf16[1, 1, 384, 384, 64]" = torch.ops.aten.reshape.default(primals_1, [1, 1, 384, 384, 64]);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1734 in torch_dynamo_resume_in_forward_at_1731, code: templates = self.template_feats_to_embed_input(templates) + pairwise_repr
        convert_element_type: "bf16[1, 4, 384, 384, 108]" = torch.ops.prims.convert_element_type.default(primals_3, torch.bfloat16);  primals_3 = None
        convert_element_type_1: "bf16[64, 108]" = torch.ops.prims.convert_element_type.default(primals_2, torch.bfloat16);  primals_2 = None
        permute: "bf16[108, 64]" = torch.ops.aten.permute.default(convert_element_type_1, [1, 0]);  convert_element_type_1 = None
        view_1: "bf16[589824, 108]" = torch.ops.aten.reshape.default(convert_element_type, [589824, 108]);  convert_element_type = None
        mm: "bf16[589824, 64]" = torch.ops.aten.mm.default(view_1, permute);  permute = None
        view_2: "bf16[1, 4, 384, 384, 64]" = torch.ops.aten.reshape.default(mm, [1, 4, 384, 384, 64]);  mm = None
        add: "bf16[1, 4, 384, 384, 64]" = torch.ops.aten.add.Tensor(view_2, view);  view_2 = view = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_3: "bf16[4, 384, 384, 64]" = torch.ops.aten.reshape.default(add, [-1, 384, 384, 64]);  add = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1738 in torch_dynamo_resume_in_forward_at_1731, code: has_templates = reduce(template_mask, "b t -> b", "any")
        any_1: "b8[1]" = torch.ops.aten.any.dim(primals_4, 1);  primals_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1741 in torch_dynamo_resume_in_forward_at_1731, code: mask = repeat(mask, "b n -> (b t) n", t=num_templates)
        unsqueeze: "b8[1, 1, 384]" = torch.ops.aten.unsqueeze.default(primals_5, 1);  primals_5 = None
        expand: "b8[1, 4, 384]" = torch.ops.aten.expand.default(unsqueeze, [-1, 4, -1]);  unsqueeze = None
        view_4: "b8[4, 384]" = torch.ops.aten.reshape.default(expand, [4, 384]);  expand = None
        return (view_3, view_4, any_1, view_1)
        