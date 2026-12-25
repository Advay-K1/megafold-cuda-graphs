class <lambda>(torch.nn.Module):
    def forward(self):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:4785 in get_identity_permutation, code: identity = torch.arange(num_atoms, device=device)
        iota: "i64[3136]" = torch.ops.prims.iota.default(3136, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:4786 in get_identity_permutation, code: return torch.stack([identity for _ in range(batch_size)], dim=0)
        unsqueeze: "i64[1, 3136]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        expand: "i64[49, 3136]" = torch.ops.aten.expand.default(unsqueeze, [49, 3136]);  unsqueeze = None
        clone: "i64[49, 3136]" = torch.ops.aten.clone.default(expand, memory_format = torch.contiguous_format);  expand = None
        return (clone,)
        