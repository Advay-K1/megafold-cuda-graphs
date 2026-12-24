class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "b8[1, 384, 5]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9604 in torch_dynamo_resume_in_forward_at_9601, code: is_molecule_types[..., IS_LIGAND], molecule_atom_lens
        select: "b8[1, 384]" = torch.ops.aten.select.int(arg0_1, 2, 3);  arg0_1 = None
        return (select,)
        