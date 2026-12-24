class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[1, 384]", arg1_1: "i64[1, 384]", arg2_1: "i64[1, 384]", arg3_1: "b8[1, 3481]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:459 in lens_to_mask, code: arange = torch.arange(max_len, device=device)
        iota: "i64[3481]" = torch.ops.prims.iota.default(3481, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:461 in lens_to_mask, code: return arange.unsqueeze(0) < lens.unsqueeze(-1)
        unsqueeze: "i64[1, 3481]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9488 in forward, code: valid_molecule_atom_mask = valid_atom_len_mask = molecule_atom_lens >= 0
        ge: "b8[1, 384]" = torch.ops.aten.ge.Scalar(arg0_1, 0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9490 in forward, code: molecule_atom_lens = molecule_atom_lens.masked_fill(~valid_atom_len_mask, 0)
        bitwise_not: "b8[1, 384]" = torch.ops.aten.bitwise_not.default(ge)
        full_default: "i64[]" = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "i64[1, 384]" = torch.ops.aten.where.self(bitwise_not, full_default, arg0_1);  bitwise_not = full_default = arg0_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9548 in forward, code: total_atoms = molecule_atom_lens.sum(dim=-1)
        sum_1: "i64[1]" = torch.ops.aten.sum.dim_IntList(where, [-1])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:461 in lens_to_mask, code: return arange.unsqueeze(0) < lens.unsqueeze(-1)
        unsqueeze_1: "i64[1, 1]" = torch.ops.aten.unsqueeze.default(sum_1, -1);  sum_1 = None
        lt: "b8[1, 3481]" = torch.ops.aten.lt.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9552 in forward, code: atom_mask = atom_mask & ~missing_atom_mask
        bitwise_not_3: "b8[1, 3481]" = torch.ops.aten.bitwise_not.default(arg3_1);  arg3_1 = None
        bitwise_and_2: "b8[1, 3481]" = torch.ops.aten.bitwise_and.Tensor(lt, bitwise_not_3);  lt = bitwise_not_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9499 in forward, code: valid_distogram_mask = distogram_atom_indices >= 0 & valid_atom_len_mask
        bitwise_and_1: "i64[1, 384]" = torch.ops.aten.bitwise_and.Scalar(ge, 0)
        ge_2: "b8[1, 384]" = torch.ops.aten.ge.Tensor(arg2_1, bitwise_and_1);  bitwise_and_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9501 in forward, code: ~valid_distogram_mask, 0
        bitwise_not_2: "b8[1, 384]" = torch.ops.aten.bitwise_not.default(ge_2)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9500 in forward, code: distogram_atom_indices = distogram_atom_indices.masked_fill(
        full_default_2: "i64[]" = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2: "i64[1, 384]" = torch.ops.aten.where.self(bitwise_not_2, full_default_2, arg2_1);  bitwise_not_2 = full_default_2 = arg2_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9493 in forward, code: valid_molecule_atom_mask = molecule_atom_indices >= 0 & valid_atom_len_mask
        bitwise_and: "i64[1, 384]" = torch.ops.aten.bitwise_and.Scalar(ge, 0);  ge = None
        ge_1: "b8[1, 384]" = torch.ops.aten.ge.Tensor(arg1_1, bitwise_and);  bitwise_and = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9495 in forward, code: ~valid_molecule_atom_mask, 0
        bitwise_not_1: "b8[1, 384]" = torch.ops.aten.bitwise_not.default(ge_1)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9494 in forward, code: molecule_atom_indices = molecule_atom_indices.masked_fill(
        full_default_1: "i64[]" = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "i64[1, 384]" = torch.ops.aten.where.self(bitwise_not_1, full_default_1, arg1_1);  bitwise_not_1 = full_default_1 = arg1_1 = None
        return (where, bitwise_and_2, where_2, where_1, ge_1, ge_2)
        