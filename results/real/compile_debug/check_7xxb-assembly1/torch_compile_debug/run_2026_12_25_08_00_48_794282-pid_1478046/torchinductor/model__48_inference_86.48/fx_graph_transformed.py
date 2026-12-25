class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1, 2891, 3]", arg1_1: "b8[1, 2891]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/frame_averaging_pytorch/frame_averaging.py:92 in forward, code: frame_average_mask = rearrange(frame_average_mask, '... -> ... 1')
        view: "b8[1, 2891, 1]" = torch.ops.aten.reshape.default(arg1_1, [1, 2891, 1]);  arg1_1 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/frame_averaging_pytorch/frame_averaging.py:93 in forward, code: points = points * frame_average_mask
        mul: "f32[1, 2891, 3]" = torch.ops.aten.mul.Tensor(arg0_1, view);  arg0_1 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/frame_averaging_pytorch/frame_averaging.py:102 in forward, code: num = reduce(points, 'b n d -> b 1 d', 'sum')
        permute: "f32[1, 3, 2891]" = torch.ops.aten.permute.default(mul, [0, 2, 1])
        sum_1: "f32[1, 3]" = torch.ops.aten.sum.dim_IntList(permute, [2]);  permute = None
        view_1: "f32[1, 1, 3]" = torch.ops.aten.reshape.default(sum_1, [1, 1, 3]);  sum_1 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/frame_averaging_pytorch/frame_averaging.py:103 in forward, code: den = reduce(frame_average_mask.float(), 'b n 1 -> b 1 1', 'sum')
        convert_element_type: "f32[1, 2891, 1]" = torch.ops.prims.convert_element_type.default(view, torch.float32)
        view_2: "f32[1, 2891]" = torch.ops.aten.reshape.default(convert_element_type, [1, 2891]);  convert_element_type = None
        sum_2: "f32[1]" = torch.ops.aten.sum.dim_IntList(view_2, [1]);  view_2 = None
        view_3: "f32[1, 1, 1]" = torch.ops.aten.reshape.default(sum_2, [1, 1, 1]);  sum_2 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/frame_averaging_pytorch/frame_averaging.py:104 in forward, code: centroid = num / den.clamp(min = 1)
        clamp_min: "f32[1, 1, 1]" = torch.ops.aten.clamp_min.default(view_3, 1);  view_3 = None
        div: "f32[1, 1, 3]" = torch.ops.aten.div.Tensor(view_1, clamp_min);  view_1 = clamp_min = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/frame_averaging_pytorch/frame_averaging.py:108 in forward, code: centered_points = points - centroid
        sub: "f32[1, 2891, 3]" = torch.ops.aten.sub.Tensor(mul, div);  mul = div = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/frame_averaging_pytorch/frame_averaging.py:111 in forward, code: centered_points = centered_points * frame_average_mask
        mul_1: "f32[1, 2891, 3]" = torch.ops.aten.mul.Tensor(sub, view);  sub = view = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/frame_averaging_pytorch/frame_averaging.py:113 in forward, code: covariance = einsum(centered_points, centered_points, 'b n d, b n e -> b d e')
        unsqueeze: "f32[1, 2891, 3, 1]" = torch.ops.aten.unsqueeze.default(mul_1, 3)
        permute_1: "f32[1, 3, 1, 2891]" = torch.ops.aten.permute.default(unsqueeze, [0, 2, 3, 1]);  unsqueeze = None
        permute_3: "f32[3, 2891, 1, 1]" = torch.ops.aten.permute.default(permute_1, [1, 3, 0, 2]);  permute_1 = None
        view_4: "f32[1, 3, 2891]" = torch.ops.aten.reshape.default(permute_3, [1, 3, 2891]);  permute_3 = None
        squeeze_dim: "f32[3, 2891]" = torch.ops.aten.squeeze.dim(view_4, 0);  view_4 = None
        unsqueeze_1: "f32[1, 2891, 3, 1]" = torch.ops.aten.unsqueeze.default(mul_1, 3)
        permute_2: "f32[1, 1, 3, 2891]" = torch.ops.aten.permute.default(unsqueeze_1, [0, 3, 2, 1]);  unsqueeze_1 = None
        permute_4: "f32[2891, 1, 3, 1]" = torch.ops.aten.permute.default(permute_2, [3, 0, 2, 1]);  permute_2 = None
        view_5: "f32[1, 2891, 3]" = torch.ops.aten.reshape.default(permute_4, [1, 2891, 3]);  permute_4 = None
        squeeze_dim_1: "f32[2891, 3]" = torch.ops.aten.squeeze.dim(view_5, 0);  view_5 = None
        mm_default: "f32[3, 3]" = torch.ops.aten.mm.default(squeeze_dim, squeeze_dim_1);  squeeze_dim = squeeze_dim_1 = None
        unsqueeze_default: "f32[1, 3, 3]" = torch.ops.aten.unsqueeze.default(mm_default, 0);  mm_default = None
        view_6: "f32[3, 1, 1, 3]" = torch.ops.aten.reshape.default(unsqueeze_default, [3, 1, 1, 3]);  unsqueeze_default = None
        permute_5: "f32[1, 3, 3, 1]" = torch.ops.aten.permute.default(view_6, [2, 0, 3, 1]);  view_6 = None
        view_7: "f32[1, 3, 3]" = torch.ops.aten.reshape.default(permute_5, [1, 3, 3]);  permute_5 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/frame_averaging_pytorch/frame_averaging.py:115 in forward, code: _, eigenvectors = torch.linalg.eigh(covariance)
        _linalg_eigh = torch.ops.aten._linalg_eigh.default(view_7);  view_7 = None
        getitem_1: "f32[1, 3, 3]" = _linalg_eigh[1];  _linalg_eigh = None
        return (mul_1, getitem_1)
        