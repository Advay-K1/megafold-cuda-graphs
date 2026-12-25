class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[384, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view: "f32[1, 384, 384]" = torch.ops.aten.reshape.default(arg0_1, [1, 384, 384]);  arg0_1 = None
        return (view,)
        