class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[49, 3, 3]", arg1_1: "f32[49, 3, 3]", arg2_1: "f32[49, 3481, 3]", arg3_1: "f32[49, 1, 3]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:926 in torch_dynamo_resume_in_weighted_rigid_align_at_919, code: det = torch.det(einsum(V, U_T, "b i j, b j k -> b i k"))
        unsqueeze: "f32[49, 3, 3, 1]" = torch.ops.aten.unsqueeze.default(arg0_1, 3)
        view: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(unsqueeze, [49, 3, 3]);  unsqueeze = None
        unsqueeze_1: "f32[49, 3, 3, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, 3)
        view_1: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(unsqueeze_1, [49, 3, 3]);  unsqueeze_1 = None
        bmm: "f32[49, 3, 3]" = torch.ops.aten.bmm.default(view, view_1);  view = view_1 = None
        view_2: "f32[49, 3, 1, 3]" = torch.ops.aten.reshape.default(bmm, [49, 3, 1, 3]);  bmm = None
        permute_4: "f32[49, 3, 3, 1]" = torch.ops.aten.permute.default(view_2, [0, 1, 3, 2]);  view_2 = None
        view_3: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(permute_4, [49, 3, 3]);  permute_4 = None
        _linalg_det = torch.ops.aten._linalg_det.default(view_3);  view_3 = None
        getitem: "f32[49]" = _linalg_det[0];  _linalg_det = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:937 in torch_dynamo_resume_in_weighted_rigid_align_at_919, code: einsum(rot_matrix, true_coords_centered, "b i j, b n j -> b n i") + pred_centroid
        unsqueeze_20: "f32[49, 3481, 3, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, 3);  arg2_1 = None
        view_12: "f32[49, 3481, 3]" = torch.ops.aten.reshape.default(unsqueeze_20, [49, 3481, 3]);  unsqueeze_20 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:933 in torch_dynamo_resume_in_weighted_rigid_align_at_919, code: rot_matrix = einsum(V, diag, U_T, "b i j, b j k, b k l -> b i l")
        unsqueeze_4: "f32[49, 3, 3, 1]" = torch.ops.aten.unsqueeze.default(arg0_1, 3);  arg0_1 = None
        unsqueeze_5: "f32[49, 3, 3, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 4);  unsqueeze_4 = None
        view_4: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(unsqueeze_5, [49, 3, 3]);  unsqueeze_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:929 in torch_dynamo_resume_in_weighted_rigid_align_at_919, code: diag = torch.eye(dim, dtype=det.dtype, device=det.device)
        iota: "u8[3]" = torch.ops.prims.iota.default(3, start = 0, step = 1, dtype = torch.uint8, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_2: "u8[3, 1]" = torch.ops.aten.unsqueeze.default(iota, -1);  iota = None
        iota_1: "u8[3]" = torch.ops.prims.iota.default(3, start = 0, step = 1, dtype = torch.uint8, device = device(type='cuda', index=0), requires_grad = False)
        eq: "b8[3, 3]" = torch.ops.aten.eq.Tensor(unsqueeze_2, iota_1);  unsqueeze_2 = iota_1 = None
        convert_element_type: "f32[3, 3]" = torch.ops.prims.convert_element_type.default(eq, torch.float32);  eq = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:930 in torch_dynamo_resume_in_weighted_rigid_align_at_919, code: diag = repeat(diag, "i j -> b i j", b=batch_size).clone()
        unsqueeze_3: "f32[1, 3, 3]" = torch.ops.aten.unsqueeze.default(convert_element_type, 0);  convert_element_type = None
        expand: "f32[49, 3, 3]" = torch.ops.aten.expand.default(unsqueeze_3, [49, -1, -1]);  unsqueeze_3 = None
        clone: "f32[49, 3, 3]" = torch.ops.aten.clone.default(expand);  expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:932 in torch_dynamo_resume_in_weighted_rigid_align_at_919, code: diag[:, -1, -1] = det
        select_2: "f32[49, 3]" = torch.ops.aten.select.int(clone, 1, -1);  select_2 = None
        select: "f32[49, 3]" = torch.ops.aten.select.int(clone, 1, -1)
        select_1: "f32[49]" = torch.ops.aten.select.int(select, 1, -1);  select = None
        copy: "f32[49]" = torch.ops.aten.copy.default(select_1, getitem);  select_1 = getitem = None
        
        # No stacktrace found for following nodes
        select_int: "f32[49, 3]" = torch.ops.aten.select.int(clone, 1, -1)
        select_scatter_default: "f32[49, 3]" = torch.ops.aten.select_scatter.default(select_int, copy, 1, -1);  select_int = copy = None
        select_scatter_default_1: "f32[49, 3, 3]" = torch.ops.aten.select_scatter.default(clone, select_scatter_default, 1, -1);  clone = select_scatter_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:933 in torch_dynamo_resume_in_weighted_rigid_align_at_919, code: rot_matrix = einsum(V, diag, U_T, "b i j, b j k, b k l -> b i l")
        unsqueeze_17: "f32[49, 3, 3, 1]" = torch.ops.aten.unsqueeze.default(select_scatter_default_1, 3);  select_scatter_default_1 = None
        unsqueeze_18: "f32[49, 3, 3, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_17, 4);  unsqueeze_17 = None
        permute_13: "f32[49, 1, 1, 3, 3]" = torch.ops.aten.permute.default(unsqueeze_18, [0, 3, 4, 1, 2]);  unsqueeze_18 = None
        permute_14: "f32[49, 3, 1, 3, 1]" = torch.ops.aten.permute.default(permute_13, [0, 3, 2, 4, 1]);  permute_13 = None
        view_6: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(permute_14, [49, 3, 3]);  permute_14 = None
        bmm_1: "f32[49, 3, 3]" = torch.ops.aten.bmm.default(view_4, view_6);  view_4 = view_6 = None
        view_7: "f32[49, 3, 1, 1, 3]" = torch.ops.aten.reshape.default(bmm_1, [49, 3, 1, 1, 3]);  bmm_1 = None
        permute_15: "f32[49, 3, 1, 1, 3]" = torch.ops.aten.permute.default(view_7, [0, 1, 3, 2, 4]);  view_7 = None
        permute_16: "f32[49, 3, 3, 1, 1]" = torch.ops.aten.permute.default(permute_15, [0, 1, 4, 2, 3]);  permute_15 = None
        view_8: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(permute_16, [49, 3, 3]);  permute_16 = None
        unsqueeze_11: "f32[49, 3, 3, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, 3);  arg1_1 = None
        unsqueeze_12: "f32[49, 3, 3, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_11, 4);  unsqueeze_11 = None
        permute_7: "f32[49, 1, 3, 1, 3]" = torch.ops.aten.permute.default(unsqueeze_12, [0, 3, 2, 4, 1]);  unsqueeze_12 = None
        permute_17: "f32[49, 3, 3, 1, 1]" = torch.ops.aten.permute.default(permute_7, [0, 4, 2, 3, 1]);  permute_7 = None
        view_9: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(permute_17, [49, 3, 3]);  permute_17 = None
        bmm_2: "f32[49, 3, 3]" = torch.ops.aten.bmm.default(view_8, view_9);  view_8 = view_9 = None
        view_10: "f32[49, 3, 1, 3, 1]" = torch.ops.aten.reshape.default(bmm_2, [49, 3, 1, 3, 1]);  bmm_2 = None
        permute_18: "f32[49, 3, 3, 1, 1]" = torch.ops.aten.permute.default(view_10, [0, 1, 3, 4, 2]);  view_10 = None
        view_11: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(permute_18, [49, 3, 3]);  permute_18 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:937 in torch_dynamo_resume_in_weighted_rigid_align_at_919, code: einsum(rot_matrix, true_coords_centered, "b i j, b n j -> b n i") + pred_centroid
        unsqueeze_19: "f32[49, 3, 3, 1]" = torch.ops.aten.unsqueeze.default(view_11, 3);  view_11 = None
        permute_19: "f32[49, 1, 3, 3]" = torch.ops.aten.permute.default(unsqueeze_19, [0, 3, 1, 2]);  unsqueeze_19 = None
        permute_22: "f32[49, 3, 3, 1]" = torch.ops.aten.permute.default(permute_19, [0, 3, 2, 1]);  permute_19 = None
        view_13: "f32[49, 3, 3]" = torch.ops.aten.reshape.default(permute_22, [49, 3, 3]);  permute_22 = None
        bmm_3: "f32[49, 3481, 3]" = torch.ops.aten.bmm.default(view_12, view_13);  view_12 = view_13 = None
        view_14: "f32[49, 3481, 1, 3]" = torch.ops.aten.reshape.default(bmm_3, [49, 3481, 1, 3]);  bmm_3 = None
        permute_23: "f32[49, 3481, 3, 1]" = torch.ops.aten.permute.default(view_14, [0, 1, 3, 2]);  view_14 = None
        view_15: "f32[49, 3481, 3]" = torch.ops.aten.reshape.default(permute_23, [49, 3481, 3]);  permute_23 = None
        add: "f32[49, 3481, 3]" = torch.ops.aten.add.Tensor(view_15, arg3_1);  view_15 = arg3_1 = None
        return (add,)
        