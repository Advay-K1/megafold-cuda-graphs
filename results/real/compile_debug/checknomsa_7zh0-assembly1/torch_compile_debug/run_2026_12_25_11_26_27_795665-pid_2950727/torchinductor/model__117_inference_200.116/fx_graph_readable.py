class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[49, 3024, 3]", arg1_1: "f32[49, 3024, 3]", arg2_1: "b8[49, 3024]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:733 in batch_compute_rmsd, code: true_coords = true_pos.masked_fill(~mask[..., None], 0.0)
        unsqueeze: "b8[49, 3024, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, 2)
        bitwise_not: "b8[49, 3024, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze);  unsqueeze = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[49, 3024, 3]" = torch.ops.aten.where.self(bitwise_not, full_default, arg1_1);  bitwise_not = full_default = arg1_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:734 in batch_compute_rmsd, code: pred_coords = pred_pos.masked_fill(~mask[..., None], 0.0)
        unsqueeze_1: "b8[49, 3024, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, 2)
        bitwise_not_1: "b8[49, 3024, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_1);  unsqueeze_1 = None
        full_default_1: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "f32[49, 3024, 3]" = torch.ops.aten.where.self(bitwise_not_1, full_default_1, arg0_1);  bitwise_not_1 = full_default_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:737 in batch_compute_rmsd, code: sq_diff = torch.square(true_coords - pred_coords).sum(dim=(-1, -2))  # [b]
        sub: "f32[49, 3024, 3]" = torch.ops.aten.sub.Tensor(where, where_1);  where = where_1 = None
        pow_1: "f32[49, 3024, 3]" = torch.ops.aten.pow.Tensor_Scalar(sub, 2);  sub = None
        sum_1: "f32[49]" = torch.ops.aten.sum.dim_IntList(pow_1, [-1, -2]);  pow_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:740 in batch_compute_rmsd, code: msd = sq_diff / mask.sum(-1)  # [b]
        sum_2: "i64[49]" = torch.ops.aten.sum.dim_IntList(arg2_1, [-1]);  arg2_1 = None
        div: "f32[49]" = torch.ops.aten.div.Tensor(sum_1, sum_2);  sum_1 = sum_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:743 in batch_compute_rmsd, code: msd = torch.nan_to_num(msd, nan=1e8)
        isnan: "b8[49]" = torch.ops.aten.isnan.default(div)
        full_default_2: "f32[]" = torch.ops.aten.full.default([], 100000000.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2: "f32[49]" = torch.ops.aten.where.self(isnan, full_default_2, div);  isnan = full_default_2 = None
        eq: "b8[49]" = torch.ops.aten.eq.Scalar(div, -inf)
        full_default_3: "f32[]" = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_3: "f32[49]" = torch.ops.aten.where.self(eq, full_default_3, where_2);  eq = full_default_3 = where_2 = None
        eq_1: "b8[49]" = torch.ops.aten.eq.Scalar(div, inf);  div = None
        full_default_4: "f32[]" = torch.ops.aten.full.default([], 3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_4: "f32[49]" = torch.ops.aten.where.self(eq_1, full_default_4, where_3);  eq_1 = full_default_4 = where_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:746 in batch_compute_rmsd, code: return torch.sqrt(msd + eps)  # [b]
        add: "f32[49]" = torch.ops.aten.add.Tensor(where_4, 1e-08);  where_4 = None
        sqrt: "f32[49]" = torch.ops.aten.sqrt.default(add);  add = None
        return (sqrt, arg0_1)
        