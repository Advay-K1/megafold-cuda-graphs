class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[49, 2891, 3]", primals_2: "b8[49, 2891]", primals_3: "f32[49, 2891, 3]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:884 in weighted_rigid_align, code: pred_coords = pred_coords * mask[..., None]
        unsqueeze: "b8[49, 2891, 1]" = torch.ops.aten.unsqueeze.default(primals_2, 2)
        mul: "f32[49, 2891, 3]" = torch.ops.aten.mul.Tensor(primals_1, unsqueeze);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:885 in weighted_rigid_align, code: true_coords = true_coords * mask[..., None]
        mul_1: "f32[49, 2891, 3]" = torch.ops.aten.mul.Tensor(primals_3, unsqueeze);  primals_3 = unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:886 in weighted_rigid_align, code: weights = weights * mask
        convert_element_type_default: "f32[49, 2891]" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:889 in weighted_rigid_align, code: weights = rearrange(weights, "b n -> b n 1")
        view: "f32[49, 2891, 1]" = torch.ops.aten.reshape.default(convert_element_type_default, [49, 2891, 1]);  convert_element_type_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:892 in weighted_rigid_align, code: true_centroid = (true_coords * weights).sum(dim=1, keepdim=True) / weights.sum(
        mul_3: "f32[49, 2891, 3]" = torch.ops.aten.mul.Tensor(mul_1, view)
        sum_1: "f32[49, 1, 3]" = torch.ops.aten.sum.dim_IntList(mul_3, [1], True);  mul_3 = None
        sum_2: "f32[49, 1, 1]" = torch.ops.aten.sum.dim_IntList(view, [1], True)
        div: "f32[49, 1, 3]" = torch.ops.aten.div.Tensor(sum_1, sum_2);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:895 in weighted_rigid_align, code: pred_centroid = (pred_coords * weights).sum(dim=1, keepdim=True) / weights.sum(
        mul_4: "f32[49, 2891, 3]" = torch.ops.aten.mul.Tensor(mul, view)
        sum_3: "f32[49, 1, 3]" = torch.ops.aten.sum.dim_IntList(mul_4, [1], True);  mul_4 = None
        div_1: "f32[49, 1, 3]" = torch.ops.aten.div.Tensor(sum_3, sum_2);  sum_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:900 in weighted_rigid_align, code: true_coords_centered = true_coords - true_centroid
        sub: "f32[49, 2891, 3]" = torch.ops.aten.sub.Tensor(mul_1, div);  mul_1 = div = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:901 in weighted_rigid_align, code: pred_coords_centered = pred_coords - pred_centroid
        sub_1: "f32[49, 2891, 3]" = torch.ops.aten.sub.Tensor(mul, div_1);  mul = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:911 in weighted_rigid_align, code: weights * true_coords_centered, pred_coords_centered, "b n i, b n j -> b i j"
        mul_5: "f32[49, 2891, 3]" = torch.ops.aten.mul.Tensor(view, sub);  view = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:910 in weighted_rigid_align, code: cov_matrix = einsum(
        unsqueeze_2: "f32[49, 2891, 3, 1]" = torch.ops.aten.unsqueeze.default(mul_5, 3);  mul_5 = None
        permute: "f32[49, 3, 1, 2891]" = torch.ops.aten.permute.default(unsqueeze_2, [0, 2, 3, 1]);  unsqueeze_2 = None
        unsqueeze_3: "f32[49, 2891, 3, 1]" = torch.ops.aten.unsqueeze.default(sub_1, 3);  sub_1 = None
        permute_2: "f32[49, 3, 2891, 1]" = torch.ops.aten.permute.default(permute, [0, 1, 3, 2]);  permute = None
        view_1: "f32[49, 3, 2891]" = torch.ops.aten.reshape.default(permute_2, [49, 3, 2891]);  permute_2 = None
        view_2: "f32[49, 2891, 3]" = torch.ops.aten.reshape.default(unsqueeze_3, [49, 2891, 3]);  unsqueeze_3 = None
        bmm: "f32[49, 3, 3]" = torch.ops.aten.bmm.default(view_1, view_2);  view_1 = None
        view_3: "f32[49, 3, 1, 3]" = torch.ops.aten.reshape.default(bmm, [49, 3, 1, 3]);  bmm = None
        permute_4: "f32[49, 3, 3, 1]" = torch.ops.aten.permute.default(view_3, [0, 1, 3, 2]);  view_3 = None
        view_4: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(permute_4, [49, 3, 3]);  permute_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:915 in weighted_rigid_align, code: U, S, V = torch.svd(cov_matrix)
        _linalg_svd = torch.ops.aten._linalg_svd.default(view_4);  view_4 = None
        getitem: "f32[49, 3, 3]" = _linalg_svd[0]
        getitem_1: "f32[49, 3]" = _linalg_svd[1]
        getitem_2: "f32[49, 3, 3]" = _linalg_svd[2];  _linalg_svd = None
        permute_5: "f32[49, 3, 3]" = torch.ops.aten.permute.default(getitem_2, [0, 2, 1])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:916 in weighted_rigid_align, code: U_T = U.transpose(-2, -1)
        permute_6: "f32[49, 3, 3]" = torch.ops.aten.permute.default(getitem, [0, 2, 1])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:919 in weighted_rigid_align, code: if (S.abs() <= 1e-15).any() and not (num_points < (dim + 1)):
        abs_1: "f32[49, 3]" = torch.ops.aten.abs.default(getitem_1)
        le: "b8[49, 3]" = torch.ops.aten.le.Scalar(abs_1, 1e-15);  abs_1 = None
        any_1: "b8[]" = torch.ops.aten.any.default(le);  le = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:915 in weighted_rigid_align, code: U, S, V = torch.svd(cov_matrix)
        permute_9: "f32[49, 3, 3]" = torch.ops.aten.permute.default(getitem, [0, 2, 1])
        expand: "f32[49, 3, 3]" = torch.ops.aten.expand.default(permute_9, [49, 3, 3]);  permute_9 = None
        expand_2: "f32[49, 3, 3]" = torch.ops.aten.expand.default(getitem_2, [49, 3, 3])
        expand_5: "f32[49, 3, 3]" = torch.ops.aten.expand.default(getitem_2, [49, 3, 3]);  getitem_2 = None
        expand_6: "f32[49, 3, 3]" = torch.ops.aten.expand.default(getitem, [49, 3, 3]);  getitem = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:910 in weighted_rigid_align, code: cov_matrix = einsum(
        permute_14: "f32[49, 3, 2891]" = torch.ops.aten.permute.default(view_2, [0, 2, 1]);  view_2 = None
        return (any_1, div_1, sub, permute_5, permute_6, primals_2, sum_2, getitem_1, expand, expand_2, expand_5, expand_6, permute_14)
        