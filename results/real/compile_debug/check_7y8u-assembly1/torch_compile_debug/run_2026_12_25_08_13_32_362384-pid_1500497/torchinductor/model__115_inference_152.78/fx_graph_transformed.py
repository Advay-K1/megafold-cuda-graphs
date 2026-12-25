class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[49, 3136, 3]", arg1_1: "f32[3136, 3]", arg2_1: "b8[3136]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:777 in batch_compute_rigid_alignment, code: mask = repeat(mask, "a -> b a", b=batch_size)
        unsqueeze_1: "b8[1, 3136]" = torch.ops.aten.unsqueeze.default(arg2_1, 0);  arg2_1 = None
        expand_1: "b8[49, 3136]" = torch.ops.aten.expand.default(unsqueeze_1, [49, -1]);  unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:789 in batch_compute_rigid_alignment, code: pred_coords = pred_pos.masked_fill(~mask[..., None], 0.0)
        unsqueeze_3: "b8[49, 3136, 1]" = torch.ops.aten.unsqueeze.default(expand_1, 2)
        bitwise_not_1: "b8[49, 3136, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_3);  unsqueeze_3 = None
        full_default_1: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "f32[49, 3136, 3]" = torch.ops.aten.where.self(bitwise_not_1, full_default_1, arg0_1);  bitwise_not_1 = full_default_1 = arg0_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:788 in batch_compute_rigid_alignment, code: true_coords = true_pos.masked_fill(~mask[..., None], 0.0)
        unsqueeze_2: "b8[49, 3136, 1]" = torch.ops.aten.unsqueeze.default(expand_1, 2)
        bitwise_not: "b8[49, 3136, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_2);  unsqueeze_2 = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:769 in batch_compute_rigid_alignment, code: true_pos = repeat(true_pos, "a three -> b a three", b=batch_size)
        unsqueeze: "f32[1, 3136, 3]" = torch.ops.aten.unsqueeze.default(arg1_1, 0);  arg1_1 = None
        expand: "f32[49, 3136, 3]" = torch.ops.aten.expand.default(unsqueeze, [49, -1, -1]);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:788 in batch_compute_rigid_alignment, code: true_coords = true_pos.masked_fill(~mask[..., None], 0.0)
        where: "f32[49, 3136, 3]" = torch.ops.aten.where.self(bitwise_not, full_default, expand);  bitwise_not = full_default = expand = None
        return (where, where_1, expand_1, where)
        