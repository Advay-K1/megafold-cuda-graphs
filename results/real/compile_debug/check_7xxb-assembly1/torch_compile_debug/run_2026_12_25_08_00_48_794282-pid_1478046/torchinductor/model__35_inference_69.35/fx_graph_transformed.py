class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[1, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:458 in lens_to_mask, code: max_len = lens.amax()
        amax: "i64[]" = torch.ops.aten.amax.default(arg0_1);  arg0_1 = None
        return (amax,)
        