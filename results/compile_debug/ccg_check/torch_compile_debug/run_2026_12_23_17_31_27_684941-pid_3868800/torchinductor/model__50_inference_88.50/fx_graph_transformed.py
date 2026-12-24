class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[1, 3]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/einops.py:600 in rearrange, code: return reduce(tensor, pattern, reduction="rearrange", **axes_lengths)
        view: "i64[1, 1, 3]" = torch.ops.aten.reshape.default(arg0_1, [1, 1, 3]);  arg0_1 = None
        return (view,)
        