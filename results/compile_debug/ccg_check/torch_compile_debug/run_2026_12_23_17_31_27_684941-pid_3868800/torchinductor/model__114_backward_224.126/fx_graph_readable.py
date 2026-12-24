class GraphModule(torch.nn.Module):
    def forward(self, tangents_1: "f32[1, 384, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:266 in symmetrize, code: return t + rearrange(t, "b i j ... -> b j i ...")
        permute_1: "f32[1, 384, 384, 128]" = torch.ops.aten.permute.default(tangents_1, [0, 2, 1, 3])
        add_1: "f32[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(tangents_1, permute_1);  tangents_1 = permute_1 = None
        return (add_1,)
        