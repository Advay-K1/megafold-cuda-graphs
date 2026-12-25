class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "b8[2891]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5361 in torch_dynamo_resume_in_permute_atoms_at_5341, code: alignment_mask = alignment_mask * mask if exists(alignment_mask) else mask
        mul: "b8[2891]" = torch.ops.aten.mul.Tensor(arg0_1, arg0_1);  arg0_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5363 in torch_dynamo_resume_in_permute_atoms_at_5341, code: if alignment_mask.sum().item() < min_num_atoms_required:
        sum_1: "i64[]" = torch.ops.aten.sum.default(mul)
        return (sum_1, mul)
        