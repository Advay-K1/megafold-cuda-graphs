class GraphModule(torch.nn.Module):
    def forward(self, view: "f32[384, 417]", argmax: "i64[1, 384, 384]", tangents_1: "f32[1, 384, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:6298 in torch_dynamo_resume_in_forward_at_6275, code: # pairformer stack
        eq: "b8[1, 384, 384]" = torch.ops.aten.eq.Scalar(argmax, -1)
        unsqueeze_5: "b8[1, 384, 384, 1]" = torch.ops.aten.unsqueeze.default(eq, -1);  eq = None
        full_default_2: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[1, 384, 384, 128]" = torch.ops.aten.where.self(unsqueeze_5, full_default_2, tangents_1);  unsqueeze_5 = full_default_2 = None
        full_default_3: "f32[16, 128]" = torch.ops.aten.full.default([16, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index_put: "f32[16, 128]" = torch.ops.aten.index_put_.default(full_default_3, [argmax], where, True);  full_default_3 = argmax = where = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:242 in forward, code: out = single_i[..., None, :] + single_j[:, None, ...]
        sum_3: "f32[1, 384, 1, 128]" = torch.ops.aten.sum.dim_IntList(tangents_1, [2], True)
        sum_4: "f32[1, 1, 384, 128]" = torch.ops.aten.sum.dim_IntList(tangents_1, [1], True)
        squeeze: "f32[1, 384, 128]" = torch.ops.aten.squeeze.dim(sum_4, 1);  sum_4 = None
        squeeze_1: "f32[1, 384, 128]" = torch.ops.aten.squeeze.dim(sum_3, 2);  sum_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:240 in forward, code: single_i, single_j = self.proj(t).chunk(2, dim=-1)
        cat_2: "f32[1, 384, 256]" = torch.ops.aten.cat.default([squeeze_1, squeeze], 2);  squeeze_1 = squeeze = None
        view_8: "f32[384, 256]" = torch.ops.aten.reshape.default(cat_2, [384, 256]);  cat_2 = None
        permute_2: "f32[256, 384]" = torch.ops.aten.permute.default(view_8, [1, 0]);  view_8 = None
        mm_1: "f32[256, 417]" = torch.ops.aten.mm.default(permute_2, view);  permute_2 = view = None
        return (mm_1, None, tangents_1, None, None, None, index_put)
        