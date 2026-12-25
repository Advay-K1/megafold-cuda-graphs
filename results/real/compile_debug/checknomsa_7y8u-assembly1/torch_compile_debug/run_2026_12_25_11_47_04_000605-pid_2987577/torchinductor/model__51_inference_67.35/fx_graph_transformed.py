class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1, 1, 3, 3]", arg1_1: "f32[1, 3136, 3]"):
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_backends.py:288 in einsum, code: return self.torch.einsum(pattern, *x)
        unsqueeze_1: "f32[1, 3136, 3, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, 3);  arg1_1 = None
        unsqueeze_2: "f32[1, 3136, 3, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 4);  unsqueeze_1 = None
        permute_1: "f32[1, 1, 3136, 1, 3]" = torch.ops.aten.permute.default(unsqueeze_2, [0, 3, 1, 4, 2]);  unsqueeze_2 = None
        permute_2: "f32[1, 1, 3136, 3, 1]" = torch.ops.aten.permute.default(permute_1, [0, 1, 2, 4, 3]);  permute_1 = None
        view: "f32[1, 3136, 3]" = torch.ops.aten.reshape.default(permute_2, [1, 3136, 3]);  permute_2 = None
        squeeze_dim: "f32[3136, 3]" = torch.ops.aten.squeeze.dim(view, 0);  view = None
        unsqueeze: "f32[1, 1, 3, 3, 1]" = torch.ops.aten.unsqueeze.default(arg0_1, 4);  arg0_1 = None
        permute: "f32[1, 1, 1, 3, 3]" = torch.ops.aten.permute.default(unsqueeze, [0, 1, 4, 3, 2]);  unsqueeze = None
        permute_3: "f32[3, 3, 1, 1, 1]" = torch.ops.aten.permute.default(permute, [4, 3, 0, 1, 2]);  permute = None
        view_1: "f32[1, 3, 3]" = torch.ops.aten.reshape.default(permute_3, [1, 3, 3]);  permute_3 = None
        squeeze_dim_1: "f32[3, 3]" = torch.ops.aten.squeeze.dim(view_1, 0);  view_1 = None
        mm_default: "f32[3136, 3]" = torch.ops.aten.mm.default(squeeze_dim, squeeze_dim_1);  squeeze_dim = squeeze_dim_1 = None
        unsqueeze_default: "f32[1, 3136, 3]" = torch.ops.aten.unsqueeze.default(mm_default, 0);  mm_default = None
        view_2: "f32[1, 1, 3136, 1, 3]" = torch.ops.aten.reshape.default(unsqueeze_default, [1, 1, 3136, 1, 3]);  unsqueeze_default = None
        permute_4: "f32[1, 1, 3136, 3, 1]" = torch.ops.aten.permute.default(view_2, [0, 1, 2, 4, 3]);  view_2 = None
        view_3: "f32[1, 1, 3136, 3]" = torch.ops.aten.reshape.default(permute_4, [1, 1, 3136, 3]);  permute_4 = None
        return (view_3,)
        