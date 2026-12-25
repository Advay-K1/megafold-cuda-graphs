class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "bf16[1, 108, 27, 54, 4]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute: "bf16[1, 4, 108, 27, 54]" = torch.ops.aten.permute.default(arg0_1, [0, 4, 1, 2, 3]);  arg0_1 = None
        return (permute,)
        