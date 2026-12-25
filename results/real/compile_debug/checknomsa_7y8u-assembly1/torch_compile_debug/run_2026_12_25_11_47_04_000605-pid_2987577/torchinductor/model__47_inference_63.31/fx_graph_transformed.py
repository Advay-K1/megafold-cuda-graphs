class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1, 3136, 3]", arg1_1: "b8[1, 3136]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3092 in forward, code: aug_atom_pos = repeat(atom_pos_ground_truth, "b ... -> (b a) ...", a=num_augs)
        unsqueeze: "f32[1, 1, 3136, 3]" = torch.ops.aten.unsqueeze.default(arg0_1, 1);  arg0_1 = None
        expand: "f32[1, 49, 3136, 3]" = torch.ops.aten.expand.default(unsqueeze, [-1, 49, -1, -1]);  unsqueeze = None
        view: "f32[49, 3136, 3]" = torch.ops.aten.reshape.default(expand, [49, 3136, 3]);  expand = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3096 in forward, code: num = reduce(aug_atom_pos * atom_mask[..., None], "b n c -> b c", "sum")
        unsqueeze_1: "b8[1, 3136, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, 2)
        mul: "f32[49, 3136, 3]" = torch.ops.aten.mul.Tensor(view, unsqueeze_1);  unsqueeze_1 = None
        permute: "f32[49, 3, 3136]" = torch.ops.aten.permute.default(mul, [0, 2, 1]);  mul = None
        sum_1: "f32[49, 3]" = torch.ops.aten.sum.dim_IntList(permute, [2]);  permute = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3098 in forward, code: aug_atom_pos_mean = num[..., None, :] / den[..., None, None].clamp(min=1.0)
        unsqueeze_2: "f32[49, 1, 3]" = torch.ops.aten.unsqueeze.default(sum_1, 1);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3097 in forward, code: den = reduce(atom_mask.float(), "b n -> b", "sum")
        convert_element_type: "f32[1, 3136]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32)
        sum_2: "f32[1]" = torch.ops.aten.sum.dim_IntList(convert_element_type, [1]);  convert_element_type = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3098 in forward, code: aug_atom_pos_mean = num[..., None, :] / den[..., None, None].clamp(min=1.0)
        unsqueeze_3: "f32[1, 1]" = torch.ops.aten.unsqueeze.default(sum_2, 1);  sum_2 = None
        unsqueeze_4: "f32[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_3, 2);  unsqueeze_3 = None
        clamp_min: "f32[1, 1, 1]" = torch.ops.aten.clamp_min.default(unsqueeze_4, 1.0);  unsqueeze_4 = None
        div: "f32[49, 1, 3]" = torch.ops.aten.div.Tensor(unsqueeze_2, clamp_min);  unsqueeze_2 = clamp_min = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3100 in forward, code: aug_atom_pos = (aug_atom_pos - aug_atom_pos_mean) * atom_mask[..., None]
        sub: "f32[49, 3136, 3]" = torch.ops.aten.sub.Tensor(view, div);  view = div = None
        unsqueeze_5: "b8[1, 3136, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, 2);  arg1_1 = None
        mul_1: "f32[49, 3136, 3]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_5);  sub = unsqueeze_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3108 in forward, code: fa_atom_pos, aug_atom_pos = aug_atom_pos[:1], aug_atom_pos[1:]
        slice_1: "f32[1, 3136, 3]" = torch.ops.aten.slice.Tensor(mul_1, 0, 0, 1)
        slice_2: "f32[48, 3136, 3]" = torch.ops.aten.slice.Tensor(mul_1, 0, 1, 9223372036854775807);  mul_1 = None
        return (slice_1, slice_2)
        