class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[128, 139]", primals_2: "i64[1, 384, 5]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1567 in forward, code: res_idx, token_idx, asym_id, entity_id, sym_id = additional_molecule_feats.unbind(dim=-1) # each is (b, n)
        unbind = torch.ops.aten.unbind.int(primals_2, -1);  primals_2 = None
        getitem: "i64[1, 384]" = unbind[0]
        getitem_1: "i64[1, 384]" = unbind[1]
        getitem_2: "i64[1, 384]" = unbind[2]
        getitem_3: "i64[1, 384]" = unbind[3]
        getitem_4: "i64[1, 384]" = unbind[4];  unbind = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1569 in forward, code: diff_res_idx = res_idx.unsqueeze(-1) - res_idx.unsqueeze(-2) # (b, n, n)
        unsqueeze: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(getitem, -1)
        unsqueeze_1: "i64[1, 1, 384]" = torch.ops.aten.unsqueeze.default(getitem, -2);  getitem = None
        sub: "i64[1, 384, 384]" = torch.ops.aten.sub.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1570 in forward, code: diff_token_idx = token_idx.unsqueeze(-1) - token_idx.unsqueeze(-2) # (b, n, n)
        unsqueeze_2: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(getitem_1, -1)
        unsqueeze_3: "i64[1, 1, 384]" = torch.ops.aten.unsqueeze.default(getitem_1, -2);  getitem_1 = None
        sub_1: "i64[1, 384, 384]" = torch.ops.aten.sub.Tensor(unsqueeze_2, unsqueeze_3);  unsqueeze_2 = unsqueeze_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1571 in forward, code: diff_sym_id = sym_id.unsqueeze(-1) - sym_id.unsqueeze(-2) # (b, n, n)
        unsqueeze_4: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(getitem_4, -1)
        unsqueeze_5: "i64[1, 1, 384]" = torch.ops.aten.unsqueeze.default(getitem_4, -2);  getitem_4 = None
        sub_2: "i64[1, 384, 384]" = torch.ops.aten.sub.Tensor(unsqueeze_4, unsqueeze_5);  unsqueeze_4 = unsqueeze_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1574 in forward, code: mask_same_chain = (asym_id.unsqueeze(-1) - asym_id.unsqueeze(-2)) == 0 # (b, n, n)
        unsqueeze_6: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(getitem_2, -1)
        unsqueeze_7: "i64[1, 1, 384]" = torch.ops.aten.unsqueeze.default(getitem_2, -2);  getitem_2 = None
        sub_3: "i64[1, 384, 384]" = torch.ops.aten.sub.Tensor(unsqueeze_6, unsqueeze_7);  unsqueeze_6 = unsqueeze_7 = None
        eq: "b8[1, 384, 384]" = torch.ops.aten.eq.Scalar(sub_3, 0);  sub_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1575 in forward, code: mask_same_res = diff_res_idx == 0 # (b, n, n)
        eq_1: "b8[1, 384, 384]" = torch.ops.aten.eq.Scalar(sub, 0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1576 in forward, code: mask_same_entity = (entity_id.unsqueeze(-1) - entity_id.unsqueeze(-2)).unsqueeze(-1) == 0 # (b, n, n, 1)
        unsqueeze_8: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(getitem_3, -1)
        unsqueeze_9: "i64[1, 1, 384]" = torch.ops.aten.unsqueeze.default(getitem_3, -2);  getitem_3 = None
        sub_4: "i64[1, 384, 384]" = torch.ops.aten.sub.Tensor(unsqueeze_8, unsqueeze_9);  unsqueeze_8 = unsqueeze_9 = None
        unsqueeze_10: "i64[1, 384, 384, 1]" = torch.ops.aten.unsqueeze.default(sub_4, -1);  sub_4 = None
        eq_2: "b8[1, 384, 384, 1]" = torch.ops.aten.eq.Scalar(unsqueeze_10, 0);  unsqueeze_10 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1580 in forward, code: torch.clip(diff_res_idx + self.r_max, 0, 2 * self.r_max),
        add: "i64[1, 384, 384]" = torch.ops.aten.add.Tensor(sub, 32);  sub = None
        clamp_min: "i64[1, 384, 384]" = torch.ops.aten.clamp_min.default(add, 0);  add = None
        clamp_max: "i64[1, 384, 384]" = torch.ops.aten.clamp_max.default(clamp_min, 64);  clamp_min = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1578 in forward, code: d_res = torch.where(
        full_default: "i64[]" = torch.ops.aten.full.default([], 65, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "i64[1, 384, 384]" = torch.ops.aten.where.self(eq, clamp_max, full_default);  clamp_max = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1585 in forward, code: mask_same_chain * mask_same_res,
        mul: "b8[1, 384, 384]" = torch.ops.aten.mul.Tensor(eq, eq_1);  eq = eq_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1586 in forward, code: torch.clip(diff_token_idx + self.r_max, 0, 2 * self.r_max),
        add_1: "i64[1, 384, 384]" = torch.ops.aten.add.Tensor(sub_1, 32);  sub_1 = None
        clamp_min_1: "i64[1, 384, 384]" = torch.ops.aten.clamp_min.default(add_1, 0);  add_1 = None
        clamp_max_1: "i64[1, 384, 384]" = torch.ops.aten.clamp_max.default(clamp_min_1, 64);  clamp_min_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1584 in forward, code: d_token = torch.where(
        where_1: "i64[1, 384, 384]" = torch.ops.aten.where.self(mul, clamp_max_1, full_default);  mul = clamp_max_1 = full_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1591 in forward, code: mask_same_entity.squeeze(-1),  # NOTE: Protenix (and now AF3's source code) reports this is the correct implementation
        squeeze: "b8[1, 384, 384]" = torch.ops.aten.squeeze.dim(eq_2, -1)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1592 in forward, code: torch.clip(diff_sym_id + self.s_max, 0, 2 * self.s_max),
        add_2: "i64[1, 384, 384]" = torch.ops.aten.add.Tensor(sub_2, 2);  sub_2 = None
        clamp_min_2: "i64[1, 384, 384]" = torch.ops.aten.clamp_min.default(add_2, 0);  add_2 = None
        clamp_max_2: "i64[1, 384, 384]" = torch.ops.aten.clamp_max.default(clamp_min_2, 4);  clamp_min_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1590 in forward, code: d_chain = torch.where(
        full_default_2: "i64[]" = torch.ops.aten.full.default([], 5, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2: "i64[1, 384, 384]" = torch.ops.aten.where.self(squeeze, clamp_max_2, full_default_2);  squeeze = clamp_max_2 = full_default_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1602 in forward, code: r_arange = torch.arange(2 * self.r_max + 2, device=device)
        iota: "i64[66]" = torch.ops.prims.iota.default(66, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1603 in forward, code: s_arange = torch.arange(2 * self.s_max + 2, device=device)
        iota_1: "i64[6]" = torch.ops.prims.iota.default(6, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1597 in onehot, code: dist_from_bins = x.unsqueeze(-1) - bins
        unsqueeze_11: "i64[1, 384, 384, 1]" = torch.ops.aten.unsqueeze.default(where, -1);  where = None
        sub_5: "i64[1, 384, 384, 66]" = torch.ops.aten.sub.Tensor(unsqueeze_11, iota);  unsqueeze_11 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1598 in onehot, code: indices = dist_from_bins.abs().min(dim=-1, keepdim=True).indices
        abs_1: "i64[1, 384, 384, 66]" = torch.ops.aten.abs.default(sub_5);  sub_5 = None
        min_1 = torch.ops.aten.min.dim(abs_1, -1, True);  abs_1 = None
        getitem_6: "i64[1, 384, 384, 1]" = min_1[1];  min_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1599 in onehot, code: one_hots = F.one_hot(indices.long(), num_classes=len(bins))
        unsqueeze_12: "i64[1, 384, 384, 1, 1]" = torch.ops.aten.unsqueeze.default(getitem_6, -1);  getitem_6 = None
        eq_3: "b8[1, 384, 384, 1, 66]" = torch.ops.aten.eq.Tensor(unsqueeze_12, iota);  unsqueeze_12 = None
        convert_element_type: "i64[1, 384, 384, 1, 66]" = torch.ops.prims.convert_element_type.default(eq_3, torch.int64);  eq_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1600 in onehot, code: return one_hots.type(dtype)
        convert_element_type_1: "f32[1, 384, 384, 1, 66]" = torch.ops.prims.convert_element_type.default(convert_element_type, torch.float32);  convert_element_type = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1597 in onehot, code: dist_from_bins = x.unsqueeze(-1) - bins
        unsqueeze_13: "i64[1, 384, 384, 1]" = torch.ops.aten.unsqueeze.default(where_1, -1);  where_1 = None
        sub_6: "i64[1, 384, 384, 66]" = torch.ops.aten.sub.Tensor(unsqueeze_13, iota);  unsqueeze_13 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1598 in onehot, code: indices = dist_from_bins.abs().min(dim=-1, keepdim=True).indices
        abs_2: "i64[1, 384, 384, 66]" = torch.ops.aten.abs.default(sub_6);  sub_6 = None
        min_2 = torch.ops.aten.min.dim(abs_2, -1, True);  abs_2 = None
        getitem_8: "i64[1, 384, 384, 1]" = min_2[1];  min_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1599 in onehot, code: one_hots = F.one_hot(indices.long(), num_classes=len(bins))
        unsqueeze_14: "i64[1, 384, 384, 1, 1]" = torch.ops.aten.unsqueeze.default(getitem_8, -1);  getitem_8 = None
        eq_4: "b8[1, 384, 384, 1, 66]" = torch.ops.aten.eq.Tensor(unsqueeze_14, iota);  unsqueeze_14 = iota = None
        convert_element_type_2: "i64[1, 384, 384, 1, 66]" = torch.ops.prims.convert_element_type.default(eq_4, torch.int64);  eq_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1600 in onehot, code: return one_hots.type(dtype)
        convert_element_type_3: "f32[1, 384, 384, 1, 66]" = torch.ops.prims.convert_element_type.default(convert_element_type_2, torch.float32);  convert_element_type_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1597 in onehot, code: dist_from_bins = x.unsqueeze(-1) - bins
        unsqueeze_15: "i64[1, 384, 384, 1]" = torch.ops.aten.unsqueeze.default(where_2, -1);  where_2 = None
        sub_7: "i64[1, 384, 384, 6]" = torch.ops.aten.sub.Tensor(unsqueeze_15, iota_1);  unsqueeze_15 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1598 in onehot, code: indices = dist_from_bins.abs().min(dim=-1, keepdim=True).indices
        abs_3: "i64[1, 384, 384, 6]" = torch.ops.aten.abs.default(sub_7);  sub_7 = None
        min_3 = torch.ops.aten.min.dim(abs_3, -1, True);  abs_3 = None
        getitem_10: "i64[1, 384, 384, 1]" = min_3[1];  min_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1599 in onehot, code: one_hots = F.one_hot(indices.long(), num_classes=len(bins))
        unsqueeze_16: "i64[1, 384, 384, 1, 1]" = torch.ops.aten.unsqueeze.default(getitem_10, -1);  getitem_10 = None
        eq_5: "b8[1, 384, 384, 1, 6]" = torch.ops.aten.eq.Tensor(unsqueeze_16, iota_1);  unsqueeze_16 = iota_1 = None
        convert_element_type_4: "i64[1, 384, 384, 1, 6]" = torch.ops.prims.convert_element_type.default(eq_5, torch.int64);  eq_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1600 in onehot, code: return one_hots.type(dtype)
        convert_element_type_5: "f32[1, 384, 384, 1, 6]" = torch.ops.prims.convert_element_type.default(convert_element_type_4, torch.float32);  convert_element_type_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1609 in forward, code: out, _ = pack((a_rel_pos, a_rel_token, mask_same_entity, a_rel_chain), "b i j *")
        view: "f32[1, 384, 384, 66]" = torch.ops.aten.reshape.default(convert_element_type_1, [1, 384, 384, -1]);  convert_element_type_1 = None
        view_1: "f32[1, 384, 384, 66]" = torch.ops.aten.reshape.default(convert_element_type_3, [1, 384, 384, -1]);  convert_element_type_3 = None
        view_3: "f32[1, 384, 384, 6]" = torch.ops.aten.reshape.default(convert_element_type_5, [1, 384, 384, -1]);  convert_element_type_5 = None
        cat: "f32[1, 384, 384, 139]" = torch.ops.aten.cat.default([view, view_1, eq_2, view_3], 3);  view = view_1 = eq_2 = view_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1611 in forward, code: return self.out_embedder(out)
        convert_element_type_6: "bf16[1, 384, 384, 139]" = torch.ops.prims.convert_element_type.default(cat, torch.bfloat16);  cat = None
        convert_element_type_7: "bf16[128, 139]" = torch.ops.prims.convert_element_type.default(primals_1, torch.bfloat16);  primals_1 = None
        permute: "bf16[139, 128]" = torch.ops.aten.permute.default(convert_element_type_7, [1, 0]);  convert_element_type_7 = None
        view_4: "bf16[147456, 139]" = torch.ops.aten.reshape.default(convert_element_type_6, [147456, 139]);  convert_element_type_6 = None
        mm: "bf16[147456, 128]" = torch.ops.aten.mm.default(view_4, permute);  permute = None
        view_5: "bf16[1, 384, 384, 128]" = torch.ops.aten.reshape.default(mm, [1, 384, 384, 128]);  mm = None
        return (view_5, view_4)
        