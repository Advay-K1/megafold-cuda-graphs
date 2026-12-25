class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[49, 2891, 3]", primals_2: "f32[1, 2891, 3]", primals_3: "b8[49, 2891]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:771 in batch_compute_rigid_alignment, code: true_pos = repeat(true_pos, "n a three -> (b n) a three", b=batch_size)
        unsqueeze: "f32[1, 1, 2891, 3]" = torch.ops.aten.unsqueeze.default(primals_2, 0);  primals_2 = None
        expand: "f32[49, 1, 2891, 3]" = torch.ops.aten.expand.default(unsqueeze, [49, -1, -1, -1]);  unsqueeze = None
        view: "f32[49, 2891, 3]" = torch.ops.aten.reshape.default(expand, [49, 2891, 3]);  expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:788 in batch_compute_rigid_alignment, code: true_coords = true_pos.masked_fill(~mask[..., None], 0.0)
        unsqueeze_1: "b8[49, 2891, 1]" = torch.ops.aten.unsqueeze.default(primals_3, 2)
        bitwise_not: "b8[49, 2891, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_1);  unsqueeze_1 = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[49, 2891, 3]" = torch.ops.aten.where.self(bitwise_not, full_default, view);  view = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:789 in batch_compute_rigid_alignment, code: pred_coords = pred_pos.masked_fill(~mask[..., None], 0.0)
        where_1: "f32[49, 2891, 3]" = torch.ops.aten.where.self(bitwise_not, full_default, primals_1);  bitwise_not = full_default = primals_1 = None
        return (where, where_1, where, primals_3)
        