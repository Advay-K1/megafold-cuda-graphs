class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[0]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/einops.py:650 in repeat, code: return reduce(tensor, pattern, reduction="repeat", **axes_lengths)
        unsqueeze: "i64[0, 1]" = torch.ops.aten.unsqueeze.default(arg0_1, 1);  arg0_1 = None
        expand: "i64[0, 384]" = torch.ops.aten.expand.default(unsqueeze, [-1, 384]);  unsqueeze = None
        return (expand,)
        