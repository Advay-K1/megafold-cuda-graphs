class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1, 384, 384, 64]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute: "f32[1, 64, 384, 384]" = torch.ops.aten.permute.default(arg0_1, [0, 3, 1, 2]);  arg0_1 = None
        return (permute,)
        