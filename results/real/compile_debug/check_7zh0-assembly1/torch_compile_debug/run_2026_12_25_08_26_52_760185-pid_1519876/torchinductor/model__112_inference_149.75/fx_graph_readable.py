class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5227 in torch_dynamo_resume_in_identify_residues_with_symmetric_atoms_at_5227, code: (torch.nonzero(diff, as_tuple=True)[0], torch.tensor([len(chain_residue_index)]))
        _tensor_constant0: "i64[1]" = self._tensor_constant0;  _tensor_constant0 = None
        full_default: "i64[1]" = torch.ops.aten.full.default([1], 3024, dtype = torch.int64, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5226 in torch_dynamo_resume_in_identify_residues_with_symmetric_atoms_at_5227, code: res_start_pos = torch.cat(
        cat: "i64[385]" = torch.ops.aten.cat.default([arg0_1, full_default]);  arg0_1 = full_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5230 in torch_dynamo_resume_in_identify_residues_with_symmetric_atoms_at_5227, code: zip(res_start_pos[:-1].tolist(), res_start_pos[1:].tolist())
        slice_1: "i64[384]" = torch.ops.aten.slice.Tensor(cat, 0, 0, -1)
        return (slice_1, cat)
        