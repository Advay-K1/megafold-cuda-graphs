class GraphModule(torch.nn.Module):
    def forward(self, primals_3: "f32[1, 64, 384, 384]", amax: "f32[1, 1, 384, 384]", log: "f32[1, 1, 384, 384]", convert_element_type_2: "f32[]", unsqueeze_8: "i64[1, 1, 384, 384]", tangents_1: "f32[]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1911 in calculate_distogram_loss, code: distogram_loss = F.cross_entropy(
        div_1: "f32[]" = torch.ops.aten.div.Tensor(tangents_1, convert_element_type_2);  tangents_1 = convert_element_type_2 = None
        ne_3: "b8[1, 1, 384, 384]" = torch.ops.aten.ne.Scalar(unsqueeze_8, -1)
        full_default_4: "i64[]" = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_4: "i64[1, 1, 384, 384]" = torch.ops.aten.where.self(ne_3, unsqueeze_8, full_default_4);  unsqueeze_8 = full_default_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9568 in forward, code: ) = self.run_trunk(
        iota_default: "i64[64]" = torch.ops.prims.iota.default(64, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        view_default: "i64[1, 64, 1, 1]" = torch.ops.aten.reshape.default(iota_default, [1, 64, 1, 1]);  iota_default = None
        expand_default: "i64[1, 64, 384, 384]" = torch.ops.aten.expand.default(where_4, [1, 64, 384, 384]);  where_4 = None
        eq_tensor: "b8[1, 64, 384, 384]" = torch.ops.aten.eq.Tensor(expand_default, view_default);  expand_default = view_default = None
        scalar_tensor_default: "f32[]" = torch.ops.aten.scalar_tensor.default(0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0))
        scalar_tensor_default_1: "f32[]" = torch.ops.aten.scalar_tensor.default(-1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0))
        where_self: "f32[1, 64, 384, 384]" = torch.ops.aten.where.self(eq_tensor, scalar_tensor_default_1, scalar_tensor_default);  eq_tensor = scalar_tensor_default_1 = scalar_tensor_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1911 in calculate_distogram_loss, code: distogram_loss = F.cross_entropy(
        full_default_5: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_5: "f32[1, 1, 384, 384]" = torch.ops.aten.where.self(ne_3, div_1, full_default_5);  ne_3 = div_1 = full_default_5 = None
        mul_1: "f32[1, 64, 384, 384]" = torch.ops.aten.mul.Tensor(where_self, where_5);  where_self = where_5 = None
        clone: "f32[1, 64, 384, 384]" = torch.ops.aten.clone.default(primals_3, memory_format = torch.contiguous_format);  primals_3 = None
        sub: "f32[1, 64, 384, 384]" = torch.ops.aten.sub.Tensor(clone, amax);  clone = amax = None
        sub_1: "f32[1, 64, 384, 384]" = torch.ops.aten.sub.Tensor(sub, log);  sub = log = None
        exp_1: "f32[1, 64, 384, 384]" = torch.ops.aten.exp.default(sub_1);  sub_1 = None
        sum_6: "f32[1, 1, 384, 384]" = torch.ops.aten.sum.dim_IntList(mul_1, [1], True)
        mul_2: "f32[1, 64, 384, 384]" = torch.ops.aten.mul.Tensor(exp_1, sum_6);  exp_1 = sum_6 = None
        sub_2: "f32[1, 64, 384, 384]" = torch.ops.aten.sub.Tensor(mul_1, mul_2);  mul_1 = mul_2 = None
        return (None, None, sub_2, None, None, None, None)
        