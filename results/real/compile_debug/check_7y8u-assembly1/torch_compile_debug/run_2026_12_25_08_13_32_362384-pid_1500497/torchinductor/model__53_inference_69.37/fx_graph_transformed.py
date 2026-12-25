class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[48, 3136, 3]", arg1_1: "b8[1, 3136]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5635 in forward, code: num = reduce(coords * mask[..., None], "b n c -> b c", "sum")
        unsqueeze: "b8[1, 3136, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, 2)
        mul: "f32[48, 3136, 3]" = torch.ops.aten.mul.Tensor(arg0_1, unsqueeze);  unsqueeze = None
        permute: "f32[48, 3, 3136]" = torch.ops.aten.permute.default(mul, [0, 2, 1]);  mul = None
        sum_1: "f32[48, 3]" = torch.ops.aten.sum.dim_IntList(permute, [2]);  permute = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5638 in forward, code: coords_mean = num[..., None, :] / den[..., None, None].clamp(min=1.0)
        unsqueeze_1: "f32[48, 1, 3]" = torch.ops.aten.unsqueeze.default(sum_1, 1);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5636 in forward, code: den = reduce(mask.float(), "b n -> b", "sum")
        convert_element_type: "f32[1, 3136]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32)
        sum_2: "f32[1]" = torch.ops.aten.sum.dim_IntList(convert_element_type, [1]);  convert_element_type = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5638 in forward, code: coords_mean = num[..., None, :] / den[..., None, None].clamp(min=1.0)
        unsqueeze_2: "f32[1, 1]" = torch.ops.aten.unsqueeze.default(sum_2, 1);  sum_2 = None
        unsqueeze_3: "f32[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, 2);  unsqueeze_2 = None
        clamp_min: "f32[1, 1, 1]" = torch.ops.aten.clamp_min.default(unsqueeze_3, 1.0);  unsqueeze_3 = None
        div: "f32[48, 1, 3]" = torch.ops.aten.div.Tensor(unsqueeze_1, clamp_min);  unsqueeze_1 = clamp_min = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5643 in forward, code: (coords - coords_mean) * mask[..., None] if exists(mask) else coords - coords_mean
        sub: "f32[48, 3136, 3]" = torch.ops.aten.sub.Tensor(arg0_1, div);  arg0_1 = div = None
        unsqueeze_4: "b8[1, 3136, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, 2);  arg1_1 = None
        mul_1: "f32[48, 3136, 3]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_4);  sub = unsqueeze_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5655 in forward, code: einsum(centered_coords, rotation_matrix, "b n i, b j i -> b n j") + translation_vector
        unsqueeze_7: "f32[48, 3136, 3, 1]" = torch.ops.aten.unsqueeze.default(mul_1, 3);  mul_1 = None
        view_1: "f32[48, 3136, 3]" = torch.ops.aten.reshape.default(unsqueeze_7, [48, 3136, 3]);  unsqueeze_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5675 in _random_rotation_matrix, code: eye = torch.eye(3, device=self.device)
        iota: "u8[3]" = torch.ops.prims.iota.default(3, start = 0, step = 1, dtype = torch.uint8, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_5: "u8[3, 1]" = torch.ops.aten.unsqueeze.default(iota, -1);  iota = None
        iota_1: "u8[3]" = torch.ops.prims.iota.default(3, start = 0, step = 1, dtype = torch.uint8, device = device(type='cuda', index=0), requires_grad = False)
        eq: "b8[3, 3]" = torch.ops.aten.eq.Tensor(unsqueeze_5, iota_1);  unsqueeze_5 = iota_1 = None
        convert_element_type_1: "f32[3, 3]" = torch.ops.prims.convert_element_type.default(eq, torch.float32);  eq = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5676 in _random_rotation_matrix, code: rotation_matrix = repeat(eye, "i j -> b i j", b=batch_size).clone()
        unsqueeze_6: "f32[1, 3, 3]" = torch.ops.aten.unsqueeze.default(convert_element_type_1, 0);  convert_element_type_1 = None
        expand: "f32[48, 3, 3]" = torch.ops.aten.expand.default(unsqueeze_6, [48, -1, -1]);  unsqueeze_6 = None
        clone: "f32[48, 3, 3]" = torch.ops.aten.clone.default(expand);  expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5678 in _random_rotation_matrix, code: rotation_matrix[:, 0, 0] = cos_angles[:, 0] * cos_angles[:, 1]
        select_4: "f32[48, 3]" = torch.ops.aten.select.int(clone, 1, 0);  select_4 = None
        select_2: "f32[48, 3]" = torch.ops.aten.select.int(clone, 1, 0)
        select_3: "f32[48]" = torch.ops.aten.select.int(select_2, 1, 0);  select_2 = None
        
        # No stacktrace found for following nodes
        inductor_seeds_default: "i64[2]" = torch.ops.prims.inductor_seeds.default(2, device(type='cuda', index=0))
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5668 in _random_rotation_matrix, code: angles = torch.rand((batch_size, 3), device=self.device) * 2 * torch.pi
        inductor_lookup_seed_default: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0)
        inductor_random_default_1: "f32[48, 3]" = torch.ops.prims.inductor_random.default([48, 3], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
        mul_2: "f32[48, 3]" = torch.ops.aten.mul.Tensor(inductor_random_default_1, 2);  inductor_random_default_1 = None
        mul_3: "f32[48, 3]" = torch.ops.aten.mul.Tensor(mul_2, 3.141592653589793);  mul_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5672 in _random_rotation_matrix, code: cos_angles = torch.cos(angles)
        cos: "f32[48, 3]" = torch.ops.aten.cos.default(mul_3)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5678 in _random_rotation_matrix, code: rotation_matrix[:, 0, 0] = cos_angles[:, 0] * cos_angles[:, 1]
        select: "f32[48]" = torch.ops.aten.select.int(cos, 1, 0)
        select_1: "f32[48]" = torch.ops.aten.select.int(cos, 1, 1)
        mul_4: "f32[48]" = torch.ops.aten.mul.Tensor(select, select_1);  select = select_1 = None
        copy: "f32[48]" = torch.ops.aten.copy.default(select_3, mul_4);  select_3 = mul_4 = None
        
        # No stacktrace found for following nodes
        select_int: "f32[48, 3]" = torch.ops.aten.select.int(clone, 1, 0)
        select_scatter_default: "f32[48, 3]" = torch.ops.aten.select_scatter.default(select_int, copy, 1, 0);  select_int = copy = None
        select_scatter_default_1: "f32[48, 3, 3]" = torch.ops.aten.select_scatter.default(clone, select_scatter_default, 1, 0);  clone = select_scatter_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5679 in _random_rotation_matrix, code: rotation_matrix[:, 0, 1] = (
        select_17: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_1, 1, 0);  select_17 = None
        select_15: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_1, 1, 0)
        select_16: "f32[48]" = torch.ops.aten.select.int(select_15, 1, 1);  select_15 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5680 in _random_rotation_matrix, code: cos_angles[:, 0] * sin_angles[:, 1] * sin_angles[:, 2]
        select_7: "f32[48]" = torch.ops.aten.select.int(cos, 1, 0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5671 in _random_rotation_matrix, code: sin_angles = torch.sin(angles)
        sin: "f32[48, 3]" = torch.ops.aten.sin.default(mul_3);  mul_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5680 in _random_rotation_matrix, code: cos_angles[:, 0] * sin_angles[:, 1] * sin_angles[:, 2]
        select_8: "f32[48]" = torch.ops.aten.select.int(sin, 1, 1)
        mul_5: "f32[48]" = torch.ops.aten.mul.Tensor(select_7, select_8);  select_7 = select_8 = None
        select_9: "f32[48]" = torch.ops.aten.select.int(sin, 1, 2)
        mul_6: "f32[48]" = torch.ops.aten.mul.Tensor(mul_5, select_9);  mul_5 = select_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5681 in _random_rotation_matrix, code: - sin_angles[:, 0] * cos_angles[:, 2]
        select_10: "f32[48]" = torch.ops.aten.select.int(sin, 1, 0)
        select_11: "f32[48]" = torch.ops.aten.select.int(cos, 1, 2)
        mul_7: "f32[48]" = torch.ops.aten.mul.Tensor(select_10, select_11);  select_10 = select_11 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5680 in _random_rotation_matrix, code: cos_angles[:, 0] * sin_angles[:, 1] * sin_angles[:, 2]
        sub_1: "f32[48]" = torch.ops.aten.sub.Tensor(mul_6, mul_7);  mul_6 = mul_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5679 in _random_rotation_matrix, code: rotation_matrix[:, 0, 1] = (
        copy_1: "f32[48]" = torch.ops.aten.copy.default(select_16, sub_1);  select_16 = sub_1 = None
        
        # No stacktrace found for following nodes
        select_int_1: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_1, 1, 0)
        select_scatter_default_2: "f32[48, 3]" = torch.ops.aten.select_scatter.default(select_int_1, copy_1, 1, 1);  select_int_1 = copy_1 = None
        select_scatter_default_3: "f32[48, 3, 3]" = torch.ops.aten.select_scatter.default(select_scatter_default_1, select_scatter_default_2, 1, 0);  select_scatter_default_1 = select_scatter_default_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5683 in _random_rotation_matrix, code: rotation_matrix[:, 0, 2] = (
        select_30: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_3, 1, 0);  select_30 = None
        select_28: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_3, 1, 0)
        select_29: "f32[48]" = torch.ops.aten.select.int(select_28, 1, 2);  select_28 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5684 in _random_rotation_matrix, code: cos_angles[:, 0] * sin_angles[:, 1] * cos_angles[:, 2]
        select_20: "f32[48]" = torch.ops.aten.select.int(cos, 1, 0)
        select_21: "f32[48]" = torch.ops.aten.select.int(sin, 1, 1)
        mul_8: "f32[48]" = torch.ops.aten.mul.Tensor(select_20, select_21);  select_20 = select_21 = None
        select_22: "f32[48]" = torch.ops.aten.select.int(cos, 1, 2)
        mul_9: "f32[48]" = torch.ops.aten.mul.Tensor(mul_8, select_22);  mul_8 = select_22 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5685 in _random_rotation_matrix, code: + sin_angles[:, 0] * sin_angles[:, 2]
        select_23: "f32[48]" = torch.ops.aten.select.int(sin, 1, 0)
        select_24: "f32[48]" = torch.ops.aten.select.int(sin, 1, 2)
        mul_10: "f32[48]" = torch.ops.aten.mul.Tensor(select_23, select_24);  select_23 = select_24 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5684 in _random_rotation_matrix, code: cos_angles[:, 0] * sin_angles[:, 1] * cos_angles[:, 2]
        add: "f32[48]" = torch.ops.aten.add.Tensor(mul_9, mul_10);  mul_9 = mul_10 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5683 in _random_rotation_matrix, code: rotation_matrix[:, 0, 2] = (
        copy_2: "f32[48]" = torch.ops.aten.copy.default(select_29, add);  select_29 = add = None
        
        # No stacktrace found for following nodes
        select_int_2: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_3, 1, 0)
        select_scatter_default_4: "f32[48, 3]" = torch.ops.aten.select_scatter.default(select_int_2, copy_2, 1, 2);  select_int_2 = copy_2 = None
        select_scatter_default_5: "f32[48, 3, 3]" = torch.ops.aten.select_scatter.default(select_scatter_default_3, select_scatter_default_4, 1, 0);  select_scatter_default_3 = select_scatter_default_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5687 in _random_rotation_matrix, code: rotation_matrix[:, 1, 0] = sin_angles[:, 0] * cos_angles[:, 1]
        select_40: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_5, 1, 1);  select_40 = None
        select_38: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_5, 1, 1)
        select_39: "f32[48]" = torch.ops.aten.select.int(select_38, 1, 0);  select_38 = None
        select_33: "f32[48]" = torch.ops.aten.select.int(sin, 1, 0)
        select_34: "f32[48]" = torch.ops.aten.select.int(cos, 1, 1)
        mul_11: "f32[48]" = torch.ops.aten.mul.Tensor(select_33, select_34);  select_33 = select_34 = None
        copy_3: "f32[48]" = torch.ops.aten.copy.default(select_39, mul_11);  select_39 = mul_11 = None
        
        # No stacktrace found for following nodes
        select_int_3: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_5, 1, 1)
        select_scatter_default_6: "f32[48, 3]" = torch.ops.aten.select_scatter.default(select_int_3, copy_3, 1, 0);  select_int_3 = copy_3 = None
        select_scatter_default_7: "f32[48, 3, 3]" = torch.ops.aten.select_scatter.default(select_scatter_default_5, select_scatter_default_6, 1, 1);  select_scatter_default_5 = select_scatter_default_6 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5688 in _random_rotation_matrix, code: rotation_matrix[:, 1, 1] = (
        select_53: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_7, 1, 1);  select_53 = None
        select_51: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_7, 1, 1)
        select_52: "f32[48]" = torch.ops.aten.select.int(select_51, 1, 1);  select_51 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5689 in _random_rotation_matrix, code: sin_angles[:, 0] * sin_angles[:, 1] * sin_angles[:, 2]
        select_43: "f32[48]" = torch.ops.aten.select.int(sin, 1, 0)
        select_44: "f32[48]" = torch.ops.aten.select.int(sin, 1, 1)
        mul_12: "f32[48]" = torch.ops.aten.mul.Tensor(select_43, select_44);  select_43 = select_44 = None
        select_45: "f32[48]" = torch.ops.aten.select.int(sin, 1, 2)
        mul_13: "f32[48]" = torch.ops.aten.mul.Tensor(mul_12, select_45);  mul_12 = select_45 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5690 in _random_rotation_matrix, code: + cos_angles[:, 0] * cos_angles[:, 2]
        select_46: "f32[48]" = torch.ops.aten.select.int(cos, 1, 0)
        select_47: "f32[48]" = torch.ops.aten.select.int(cos, 1, 2)
        mul_14: "f32[48]" = torch.ops.aten.mul.Tensor(select_46, select_47);  select_46 = select_47 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5689 in _random_rotation_matrix, code: sin_angles[:, 0] * sin_angles[:, 1] * sin_angles[:, 2]
        add_1: "f32[48]" = torch.ops.aten.add.Tensor(mul_13, mul_14);  mul_13 = mul_14 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5688 in _random_rotation_matrix, code: rotation_matrix[:, 1, 1] = (
        copy_4: "f32[48]" = torch.ops.aten.copy.default(select_52, add_1);  select_52 = add_1 = None
        
        # No stacktrace found for following nodes
        select_int_4: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_7, 1, 1)
        select_scatter_default_8: "f32[48, 3]" = torch.ops.aten.select_scatter.default(select_int_4, copy_4, 1, 1);  select_int_4 = copy_4 = None
        select_scatter_default_9: "f32[48, 3, 3]" = torch.ops.aten.select_scatter.default(select_scatter_default_7, select_scatter_default_8, 1, 1);  select_scatter_default_7 = select_scatter_default_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5692 in _random_rotation_matrix, code: rotation_matrix[:, 1, 2] = (
        select_66: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_9, 1, 1);  select_66 = None
        select_64: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_9, 1, 1)
        select_65: "f32[48]" = torch.ops.aten.select.int(select_64, 1, 2);  select_64 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5693 in _random_rotation_matrix, code: sin_angles[:, 0] * sin_angles[:, 1] * cos_angles[:, 2]
        select_56: "f32[48]" = torch.ops.aten.select.int(sin, 1, 0)
        select_57: "f32[48]" = torch.ops.aten.select.int(sin, 1, 1)
        mul_15: "f32[48]" = torch.ops.aten.mul.Tensor(select_56, select_57);  select_56 = select_57 = None
        select_58: "f32[48]" = torch.ops.aten.select.int(cos, 1, 2)
        mul_16: "f32[48]" = torch.ops.aten.mul.Tensor(mul_15, select_58);  mul_15 = select_58 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5694 in _random_rotation_matrix, code: - cos_angles[:, 0] * sin_angles[:, 2]
        select_59: "f32[48]" = torch.ops.aten.select.int(cos, 1, 0)
        select_60: "f32[48]" = torch.ops.aten.select.int(sin, 1, 2)
        mul_17: "f32[48]" = torch.ops.aten.mul.Tensor(select_59, select_60);  select_59 = select_60 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5693 in _random_rotation_matrix, code: sin_angles[:, 0] * sin_angles[:, 1] * cos_angles[:, 2]
        sub_2: "f32[48]" = torch.ops.aten.sub.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5692 in _random_rotation_matrix, code: rotation_matrix[:, 1, 2] = (
        copy_5: "f32[48]" = torch.ops.aten.copy.default(select_65, sub_2);  select_65 = sub_2 = None
        
        # No stacktrace found for following nodes
        select_int_5: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_9, 1, 1)
        select_scatter_default_10: "f32[48, 3]" = torch.ops.aten.select_scatter.default(select_int_5, copy_5, 1, 2);  select_int_5 = copy_5 = None
        select_scatter_default_11: "f32[48, 3, 3]" = torch.ops.aten.select_scatter.default(select_scatter_default_9, select_scatter_default_10, 1, 1);  select_scatter_default_9 = select_scatter_default_10 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5696 in _random_rotation_matrix, code: rotation_matrix[:, 2, 0] = -sin_angles[:, 1]
        select_75: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_11, 1, 2);  select_75 = None
        select_73: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_11, 1, 2)
        select_74: "f32[48]" = torch.ops.aten.select.int(select_73, 1, 0);  select_73 = None
        select_69: "f32[48]" = torch.ops.aten.select.int(sin, 1, 1)
        neg: "f32[48]" = torch.ops.aten.neg.default(select_69);  select_69 = None
        copy_6: "f32[48]" = torch.ops.aten.copy.default(select_74, neg);  select_74 = neg = None
        
        # No stacktrace found for following nodes
        select_int_6: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_11, 1, 2)
        select_scatter_default_12: "f32[48, 3]" = torch.ops.aten.select_scatter.default(select_int_6, copy_6, 1, 0);  select_int_6 = copy_6 = None
        select_scatter_default_13: "f32[48, 3, 3]" = torch.ops.aten.select_scatter.default(select_scatter_default_11, select_scatter_default_12, 1, 2);  select_scatter_default_11 = select_scatter_default_12 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5697 in _random_rotation_matrix, code: rotation_matrix[:, 2, 1] = cos_angles[:, 1] * sin_angles[:, 2]
        select_85: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_13, 1, 2);  select_85 = None
        select_83: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_13, 1, 2)
        select_84: "f32[48]" = torch.ops.aten.select.int(select_83, 1, 1);  select_83 = None
        select_78: "f32[48]" = torch.ops.aten.select.int(cos, 1, 1)
        select_79: "f32[48]" = torch.ops.aten.select.int(sin, 1, 2);  sin = None
        mul_18: "f32[48]" = torch.ops.aten.mul.Tensor(select_78, select_79);  select_78 = select_79 = None
        copy_7: "f32[48]" = torch.ops.aten.copy.default(select_84, mul_18);  select_84 = mul_18 = None
        
        # No stacktrace found for following nodes
        select_int_7: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_13, 1, 2)
        select_scatter_default_14: "f32[48, 3]" = torch.ops.aten.select_scatter.default(select_int_7, copy_7, 1, 1);  select_int_7 = copy_7 = None
        select_scatter_default_15: "f32[48, 3, 3]" = torch.ops.aten.select_scatter.default(select_scatter_default_13, select_scatter_default_14, 1, 2);  select_scatter_default_13 = select_scatter_default_14 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5698 in _random_rotation_matrix, code: rotation_matrix[:, 2, 2] = cos_angles[:, 1] * cos_angles[:, 2]
        select_95: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_15, 1, 2);  select_95 = None
        select_93: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_15, 1, 2)
        select_94: "f32[48]" = torch.ops.aten.select.int(select_93, 1, 2);  select_93 = None
        select_88: "f32[48]" = torch.ops.aten.select.int(cos, 1, 1)
        select_89: "f32[48]" = torch.ops.aten.select.int(cos, 1, 2);  cos = None
        mul_19: "f32[48]" = torch.ops.aten.mul.Tensor(select_88, select_89);  select_88 = select_89 = None
        copy_8: "f32[48]" = torch.ops.aten.copy.default(select_94, mul_19);  select_94 = mul_19 = None
        
        # No stacktrace found for following nodes
        select_int_8: "f32[48, 3]" = torch.ops.aten.select.int(select_scatter_default_15, 1, 2)
        select_scatter_default_16: "f32[48, 3]" = torch.ops.aten.select_scatter.default(select_int_8, copy_8, 1, 2);  select_int_8 = copy_8 = None
        select_scatter_default_17: "f32[48, 3, 3]" = torch.ops.aten.select_scatter.default(select_scatter_default_15, select_scatter_default_16, 1, 2);  select_scatter_default_15 = select_scatter_default_16 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5655 in forward, code: einsum(centered_coords, rotation_matrix, "b n i, b j i -> b n j") + translation_vector
        unsqueeze_12: "f32[48, 3, 3, 1]" = torch.ops.aten.unsqueeze.default(select_scatter_default_17, 3);  select_scatter_default_17 = None
        permute_8: "f32[48, 1, 3, 3]" = torch.ops.aten.permute.default(unsqueeze_12, [0, 3, 1, 2]);  unsqueeze_12 = None
        permute_9: "f32[48, 3, 3, 1]" = torch.ops.aten.permute.default(permute_8, [0, 3, 2, 1]);  permute_8 = None
        view_3: "f32[48, 3, 3]" = torch.ops.aten.reshape.default(permute_9, [48, 3, 3]);  permute_9 = None
        bmm: "f32[48, 3136, 3]" = torch.ops.aten.bmm.default(view_1, view_3);  view_1 = view_3 = None
        view_4: "f32[48, 3136, 1, 3]" = torch.ops.aten.reshape.default(bmm, [48, 3136, 1, 3]);  bmm = None
        permute_10: "f32[48, 3136, 3, 1]" = torch.ops.aten.permute.default(view_4, [0, 1, 3, 2]);  view_4 = None
        view_5: "f32[48, 3136, 3]" = torch.ops.aten.reshape.default(permute_10, [48, 3136, 3]);  permute_10 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5710 in _random_translation_vector, code: translation_vector = torch.randn((batch_size, 3), device=self.device) * self.trans_scale
        inductor_lookup_seed_default_1: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 1);  inductor_seeds_default = None
        inductor_random_default: "f32[48, 3]" = torch.ops.prims.inductor_random.default([48, 3], inductor_lookup_seed_default_1, 'randn');  inductor_lookup_seed_default_1 = None
        mul_20: "f32[48, 3]" = torch.ops.aten.mul.Tensor(inductor_random_default, 1.0);  inductor_random_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5651 in forward, code: translation_vector = rearrange(translation_vector, "b c -> b 1 c")
        view: "f32[48, 1, 3]" = torch.ops.aten.reshape.default(mul_20, [48, 1, 3]);  mul_20 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5655 in forward, code: einsum(centered_coords, rotation_matrix, "b n i, b j i -> b n j") + translation_vector
        add_2: "f32[48, 3136, 3]" = torch.ops.aten.add.Tensor(view_5, view);  view_5 = view = None
        return (add_2,)
        