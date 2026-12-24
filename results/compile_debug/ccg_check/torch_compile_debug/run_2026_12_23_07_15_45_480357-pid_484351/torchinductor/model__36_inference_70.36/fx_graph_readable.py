class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[12]", arg1_1: "i64[1, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:461 in torch_dynamo_resume_in_lens_to_mask_at_459, code: return arange.unsqueeze(0) < lens.unsqueeze(-1)
        unsqueeze: "i64[1, 12]" = torch.ops.aten.unsqueeze.default(arg0_1, 0);  arg0_1 = None
        unsqueeze_1: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, -1);  arg1_1 = None
        lt: "b8[1, 384, 12]" = torch.ops.aten.lt.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        return (lt,)
        