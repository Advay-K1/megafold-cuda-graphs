class <lambda>(torch.nn.Module):
    def forward(self):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5223 in torch_dynamo_resume_in_identify_residues_with_symmetric_atoms_at_5224, code: diff = torch.tensor(
        _tensor_constant0: "b8[3024]" = self._tensor_constant0
        lift_fresh_copy: "b8[3024]" = torch.ops.aten.lift_fresh_copy.default(_tensor_constant0);  _tensor_constant0 = None
        return (lift_fresh_copy,)
        