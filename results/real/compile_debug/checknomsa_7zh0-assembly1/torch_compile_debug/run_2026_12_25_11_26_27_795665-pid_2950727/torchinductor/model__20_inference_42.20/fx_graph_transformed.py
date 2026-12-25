class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "bf16[1, 384, 384]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        view: "bf16[1, 384, 384, 1]" = torch.ops.aten.reshape.default(arg0_1, [1, 384, 384, 1]);  arg0_1 = None
        return (view,)
        