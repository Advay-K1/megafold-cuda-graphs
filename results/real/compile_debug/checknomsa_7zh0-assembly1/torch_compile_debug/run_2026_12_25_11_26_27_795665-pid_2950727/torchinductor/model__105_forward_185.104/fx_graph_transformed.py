class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[49, 3024, 3]", primals_2: "f32[1, 3024, 3]", primals_3: "b8[1, 3024]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:771 in batch_compute_rigid_alignment, code: true_pos = repeat(true_pos, "n a three -> (b n) a three", b=batch_size)
        unsqueeze: "f32[1, 1, 3024, 3]" = torch.ops.aten.unsqueeze.default(primals_2, 0);  primals_2 = None
        expand: "f32[49, 1, 3024, 3]" = torch.ops.aten.expand.default(unsqueeze, [49, -1, -1, -1]);  unsqueeze = None
        view: "f32[49, 3024, 3]" = torch.ops.aten.reshape.default(expand, [49, 3024, 3]);  expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:779 in batch_compute_rigid_alignment, code: mask = repeat(mask, "n a -> (b n) a", b=batch_size)
        unsqueeze_1: "b8[1, 1, 3024]" = torch.ops.aten.unsqueeze.default(primals_3, 0)
        expand_1: "b8[49, 1, 3024]" = torch.ops.aten.expand.default(unsqueeze_1, [49, -1, -1]);  unsqueeze_1 = None
        view_1: "b8[49, 3024]" = torch.ops.aten.reshape.default(expand_1, [49, 3024]);  expand_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:788 in batch_compute_rigid_alignment, code: true_coords = true_pos.masked_fill(~mask[..., None], 0.0)
        unsqueeze_2: "b8[49, 3024, 1]" = torch.ops.aten.unsqueeze.default(view_1, 2)
        bitwise_not: "b8[49, 3024, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_2);  unsqueeze_2 = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[49, 3024, 3]" = torch.ops.aten.where.self(bitwise_not, full_default, view);  bitwise_not = view = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:789 in batch_compute_rigid_alignment, code: pred_coords = pred_pos.masked_fill(~mask[..., None], 0.0)
        unsqueeze_3: "b8[49, 3024, 1]" = torch.ops.aten.unsqueeze.default(view_1, 2)
        bitwise_not_1: "b8[49, 3024, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_3);  unsqueeze_3 = None
        where_1: "f32[49, 3024, 3]" = torch.ops.aten.where.self(bitwise_not_1, full_default, primals_1);  bitwise_not_1 = full_default = primals_1 = None
        return (where, where_1, view_1, where, primals_3)
        