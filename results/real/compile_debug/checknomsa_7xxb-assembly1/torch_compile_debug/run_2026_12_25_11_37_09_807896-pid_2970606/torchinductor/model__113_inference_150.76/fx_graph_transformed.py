class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[373]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5230 in torch_dynamo_resume_in_identify_residues_with_symmetric_atoms_at_5230, code: zip(res_start_pos[:-1].tolist(), res_start_pos[1:].tolist())
        slice_1: "i64[372]" = torch.ops.aten.slice.Tensor(arg0_1, 0, 1, 9223372036854775807);  arg0_1 = None
        return (slice_1,)
        