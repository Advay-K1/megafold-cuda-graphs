class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "b8[1, 2891]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:669 in to_pairwise_mask, code: return mask_i.unsqueeze(-1) & mask_j.unsqueeze(-2)
        unsqueeze: "b8[1, 2891, 1]" = torch.ops.aten.unsqueeze.default(arg0_1, -1)
        unsqueeze_1: "b8[1, 1, 2891]" = torch.ops.aten.unsqueeze.default(arg0_1, -2);  arg0_1 = None
        bitwise_and: "b8[1, 2891, 2891]" = torch.ops.aten.bitwise_and.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        return (bitwise_and,)
        