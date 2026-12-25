class GraphModule(torch.nn.Module):
    def forward(self, tangents_1: "f32[1, 3024, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:8934 in torch_dynamo_resume_in_run_trunk_at_8933, code: atom_feats = atom_feats + atom_embeds
        convert_element_type: "bf16[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(tangents_1, torch.bfloat16)
        return (convert_element_type, tangents_1)
        