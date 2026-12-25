class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[1, 2891]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9606 in torch_dynamo_resume_in_forward_at_9603, code: is_ligand_atom_res_idx = torch.full_like(atom_chain_res_idx, -1, dtype=torch.long)
        full_default: "i64[1, 2891]" = torch.ops.aten.full.default([1, 2891], -1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        return (full_default,)
        