class GraphModule(torch.nn.Module):
    def forward(self, tangents_1: "f32[4, 3024, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2493 in torch_dynamo_resume_in_forward_at_2488, code: atom_feats_cond = single_repr_cond + atom_feats_cond
        sum_1: "f32[1, 3024, 128]" = torch.ops.aten.sum.dim_IntList(tangents_1, [0], True)
        return (sum_1, tangents_1)
        