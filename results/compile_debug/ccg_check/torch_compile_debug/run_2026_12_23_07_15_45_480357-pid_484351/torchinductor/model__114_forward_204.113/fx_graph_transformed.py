class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:266 in symmetrize, code: return t + rearrange(t, "b i j ... -> b j i ...")
        permute: "f32[1, 384, 384, 128]" = torch.ops.aten.permute.default(primals_1, [0, 2, 1, 3])
        add: "f32[1, 384, 384, 128]" = torch.ops.aten.add.Tensor(primals_1, permute);  primals_1 = permute = None
        return (add,)
        