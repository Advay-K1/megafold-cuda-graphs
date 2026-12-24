class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "b8[1, 384, 384]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/einops.py:600 in rearrange, code: return reduce(tensor, pattern, reduction="rearrange", **axes_lengths)
        permute: "b8[1, 384, 384]" = torch.ops.aten.permute.default(arg0_1, [0, 2, 1]);  arg0_1 = None
        return (permute,)
        