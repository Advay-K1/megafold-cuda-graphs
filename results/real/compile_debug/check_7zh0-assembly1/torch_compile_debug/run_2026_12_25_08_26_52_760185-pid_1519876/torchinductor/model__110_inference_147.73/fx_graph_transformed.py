class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[3024]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5224 in identify_residues_with_symmetric_atoms, code: [True] + (chain_residue_index[1:] != chain_residue_index[:-1]).tolist()
        slice_1: "i64[3023]" = torch.ops.aten.slice.Tensor(arg0_1, 0, 1, 9223372036854775807)
        slice_2: "i64[3023]" = torch.ops.aten.slice.Tensor(arg0_1, 0, 0, -1);  arg0_1 = None
        ne: "b8[3023]" = torch.ops.aten.ne.Tensor(slice_1, slice_2);  slice_1 = slice_2 = None
        return (ne,)
        