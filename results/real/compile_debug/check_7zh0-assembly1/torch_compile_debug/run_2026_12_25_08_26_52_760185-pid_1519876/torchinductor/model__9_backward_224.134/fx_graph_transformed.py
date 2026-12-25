class GraphModule(torch.nn.Module):
    def forward(self, cat_2: "b8[1, 112, 54]", where: "bf16[1, 4, 112, 27, 54]", amax: "f32[1, 4, 112, 27, 1]", sum_1: "f32[1, 4, 112, 27, 1]", bmm_1: "bf16[448, 27, 64]", view_14: "bf16[3024, 128]", addmm: "bf16[3024, 256]", view_16: "bf16[3024, 256]", permute_15: "bf16[128, 256]", permute_17: "bf16[256, 128]", permute_23: "bf16[448, 54, 27]", permute_24: "bf16[448, 64, 54]", permute_30: "bf16[448, 64, 27]", permute_31: "bf16[448, 54, 64]", tangents_1: "bf16[1, 3024, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:252 in torch_dynamo_resume_in_forward_at_224, code: return self.to_out(out)
        view_18: "bf16[3024, 128]" = torch.ops.aten.reshape.default(tangents_1, [3024, 128]);  tangents_1 = None
        permute_13: "bf16[128, 3024]" = torch.ops.aten.permute.default(view_18, [1, 0])
        mm_1: "bf16[128, 256]" = torch.ops.aten.mm.default(permute_13, view_16);  permute_13 = view_16 = None
        mm_2: "bf16[3024, 256]" = torch.ops.aten.mm.default(view_18, permute_15);  view_18 = permute_15 = None
        view_19: "bf16[1, 3024, 256]" = torch.ops.aten.reshape.default(mm_2, [1, 3024, 256]);  mm_2 = None
        convert_element_type_19: "f32[128, 256]" = torch.ops.prims.convert_element_type.default(mm_1, torch.float32);  mm_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:426 in local_attn, code: out = einsum(attn, v, "... i j, ... j d -> ... i d")
        view_10: "bf16[4, 112, 27, 1, 1, 64]" = torch.ops.aten.reshape.default(bmm_1, [4, 112, 27, 1, 1, 64]);  bmm_1 = None
        permute_9: "bf16[1, 4, 112, 27, 64, 1]" = torch.ops.aten.permute.default(view_10, [4, 0, 1, 2, 5, 3]);  view_10 = None
        view_11: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.reshape.default(permute_9, [1, 4, 112, 27, 64]);  permute_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:430 in local_attn, code: out = rearrange(out, "b h n w d -> b h (n w) d")
        view_12: "bf16[1, 4, 3024, 64]" = torch.ops.aten.reshape.default(view_11, [1, 4, 3024, 64]);  view_11 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_10: "bf16[1, 3024, 4, 64]" = torch.ops.aten.permute.default(view_12, [0, 2, 1, 3]);  view_12 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        clone_1: "bf16[1, 3024, 4, 64]" = torch.ops.aten.clone.default(permute_10, memory_format = torch.contiguous_format);  permute_10 = None
        view_13: "bf16[1, 3024, 256]" = torch.ops.aten.reshape.default(clone_1, [1, 3024, 256]);  clone_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:248 in torch_dynamo_resume_in_forward_at_224, code: out = out * gates.sigmoid()
        mul_2: "bf16[1, 3024, 256]" = torch.ops.aten.mul.Tensor(view_19, view_13);  view_13 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:247 in torch_dynamo_resume_in_forward_at_224, code: gates = self.to_gates(seq)
        view_15: "bf16[1, 3024, 256]" = torch.ops.aten.reshape.default(addmm, [1, 3024, 256]);  addmm = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:248 in torch_dynamo_resume_in_forward_at_224, code: out = out * gates.sigmoid()
        sigmoid: "bf16[1, 3024, 256]" = torch.ops.aten.sigmoid.default(view_15);  view_15 = None
        mul_3: "bf16[1, 3024, 256]" = torch.ops.aten.mul.Tensor(view_19, sigmoid);  view_19 = None
        convert_element_type_20: "f32[1, 3024, 256]" = torch.ops.prims.convert_element_type.default(mul_2, torch.float32);  mul_2 = None
        convert_element_type_21: "f32[1, 3024, 256]" = torch.ops.prims.convert_element_type.default(sigmoid, torch.float32);  sigmoid = None
        sub_1: "f32[1, 3024, 256]" = torch.ops.aten.sub.Tensor(1, convert_element_type_21)
        mul_4: "f32[1, 3024, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_21, sub_1);  convert_element_type_21 = sub_1 = None
        mul_5: "f32[1, 3024, 256]" = torch.ops.aten.mul.Tensor(convert_element_type_20, mul_4);  convert_element_type_20 = mul_4 = None
        convert_element_type_22: "bf16[1, 3024, 256]" = torch.ops.prims.convert_element_type.default(mul_5, torch.bfloat16);  mul_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:247 in torch_dynamo_resume_in_forward_at_224, code: gates = self.to_gates(seq)
        view_20: "bf16[3024, 256]" = torch.ops.aten.reshape.default(convert_element_type_22, [3024, 256]);  convert_element_type_22 = None
        mm_3: "bf16[3024, 128]" = torch.ops.aten.mm.default(view_20, permute_17);  permute_17 = None
        permute_18: "bf16[256, 3024]" = torch.ops.aten.permute.default(view_20, [1, 0])
        mm_4: "bf16[256, 128]" = torch.ops.aten.mm.default(permute_18, view_14);  permute_18 = view_14 = None
        sum_2: "f32[1, 256]" = torch.ops.aten.sum.dim_IntList(view_20, [0], True, dtype = torch.float32);  view_20 = None
        view_21: "f32[256]" = torch.ops.aten.reshape.default(sum_2, [256]);  sum_2 = None
        view_22: "bf16[1, 3024, 128]" = torch.ops.aten.reshape.default(mm_3, [1, 3024, 128]);  mm_3 = None
        convert_element_type_29: "f32[256, 128]" = torch.ops.prims.convert_element_type.default(mm_4, torch.float32);  mm_4 = None
        convert_element_type_30: "f32[1, 3024, 128]" = torch.ops.prims.convert_element_type.default(view_22, torch.float32);  view_22 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        view_23: "bf16[1, 3024, 4, 64]" = torch.ops.aten.reshape.default(mul_3, [1, 3024, 4, 64]);  mul_3 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_21: "bf16[1, 4, 3024, 64]" = torch.ops.aten.permute.default(view_23, [0, 2, 1, 3]);  view_23 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:430 in local_attn, code: out = rearrange(out, "b h n w d -> b h (n w) d")
        view_24: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.reshape.default(permute_21, [1, 4, 112, 27, 64]);  permute_21 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:426 in local_attn, code: out = einsum(attn, v, "... i j, ... j d -> ... i d")
        view_25: "bf16[1, 4, 112, 27, 64, 1]" = torch.ops.aten.reshape.default(view_24, [1, 4, 112, 27, 64, 1]);  view_24 = None
        permute_22: "bf16[4, 112, 27, 1, 1, 64]" = torch.ops.aten.permute.default(view_25, [1, 2, 3, 5, 0, 4]);  view_25 = None
        clone_2: "bf16[4, 112, 27, 1, 1, 64]" = torch.ops.aten.clone.default(permute_22, memory_format = torch.contiguous_format);  permute_22 = None
        view_26: "bf16[448, 27, 64]" = torch.ops.aten.reshape.default(clone_2, [448, 27, 64]);  clone_2 = None
        bmm_2: "bf16[448, 54, 64]" = torch.ops.aten.bmm.default(permute_23, view_26);  permute_23 = None
        bmm_3: "bf16[448, 27, 54]" = torch.ops.aten.bmm.default(view_26, permute_24);  view_26 = permute_24 = None
        view_27: "bf16[4, 112, 54, 1, 64, 1]" = torch.ops.aten.reshape.default(bmm_2, [4, 112, 54, 1, 64, 1]);  bmm_2 = None
        permute_25: "bf16[1, 4, 112, 1, 64, 54]" = torch.ops.aten.permute.default(view_27, [3, 0, 1, 5, 4, 2]);  view_27 = None
        view_28: "bf16[4, 112, 27, 54, 1, 1]" = torch.ops.aten.reshape.default(bmm_3, [4, 112, 27, 54, 1, 1]);  bmm_3 = None
        permute_26: "bf16[1, 4, 112, 27, 1, 54]" = torch.ops.aten.permute.default(view_28, [4, 0, 1, 2, 5, 3]);  view_28 = None
        permute_27: "bf16[1, 4, 112, 54, 64, 1]" = torch.ops.aten.permute.default(permute_25, [0, 1, 2, 5, 4, 3]);  permute_25 = None
        squeeze: "bf16[1, 4, 112, 54, 64]" = torch.ops.aten.squeeze.dim(permute_27, 5);  permute_27 = None
        permute_28: "bf16[1, 4, 112, 27, 54, 1]" = torch.ops.aten.permute.default(permute_26, [0, 1, 2, 3, 5, 4]);  permute_26 = None
        squeeze_1: "bf16[1, 4, 112, 27, 54]" = torch.ops.aten.squeeze.dim(permute_28, 5);  permute_28 = None
        convert_element_type_35: "f32[1, 4, 112, 27, 54]" = torch.ops.prims.convert_element_type.default(squeeze_1, torch.float32);  squeeze_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:422 in local_attn, code: attn = sim.softmax(dim=-1)
        convert_element_type_2: "f32[1, 4, 112, 27, 54]" = torch.ops.prims.convert_element_type.default(where, torch.float32);  where = None
        sub: "f32[1, 4, 112, 27, 54]" = torch.ops.aten.sub.Tensor(convert_element_type_2, amax);  convert_element_type_2 = amax = None
        exp: "f32[1, 4, 112, 27, 54]" = torch.ops.aten.exp.default(sub);  sub = None
        div: "f32[1, 4, 112, 27, 54]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        mul_6: "f32[1, 4, 112, 27, 54]" = torch.ops.aten.mul.Tensor(convert_element_type_35, div);  convert_element_type_35 = None
        sum_3: "f32[1, 4, 112, 27, 1]" = torch.ops.aten.sum.dim_IntList(mul_6, [-1], True)
        neg: "f32[1, 4, 112, 27, 54]" = torch.ops.aten.neg.default(div);  div = None
        fma: "f32[1, 4, 112, 27, 54]" = torch.ops.prims.fma.default(neg, sum_3, mul_6);  neg = sum_3 = mul_6 = None
        convert_element_type_36: "bf16[1, 4, 112, 27, 54]" = torch.ops.prims.convert_element_type.default(fma, torch.bfloat16);  fma = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:418 in local_attn, code: sim = sim.masked_fill(~mask[:, None, :, None, :], max_neg_value(sim))
        full_default_2: "bf16[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        unsqueeze_2: "b8[1, 1, 112, 54]" = torch.ops.aten.unsqueeze.default(cat_2, 1);  cat_2 = None
        unsqueeze_3: "b8[1, 1, 112, 1, 54]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, 3);  unsqueeze_2 = None
        bitwise_not: "b8[1, 1, 112, 1, 54]" = torch.ops.aten.bitwise_not.default(unsqueeze_3);  unsqueeze_3 = None
        where_1: "bf16[1, 4, 112, 27, 54]" = torch.ops.aten.where.self(bitwise_not, full_default_2, convert_element_type_36);  bitwise_not = full_default_2 = convert_element_type_36 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:393 in local_attn, code: sim = einsum(q, k, "... i d, ... j d -> ... i j")
        view_29: "bf16[1, 4, 112, 27, 54, 1]" = torch.ops.aten.reshape.default(where_1, [1, 4, 112, 27, 54, 1])
        permute_29: "bf16[4, 112, 27, 1, 1, 54]" = torch.ops.aten.permute.default(view_29, [1, 2, 3, 5, 0, 4]);  view_29 = None
        view_30: "bf16[448, 27, 54]" = torch.ops.aten.reshape.default(permute_29, [448, 27, 54]);  permute_29 = None
        bmm_4: "bf16[448, 64, 54]" = torch.ops.aten.bmm.default(permute_30, view_30);  permute_30 = None
        bmm_5: "bf16[448, 27, 64]" = torch.ops.aten.bmm.default(view_30, permute_31);  view_30 = permute_31 = None
        view_31: "bf16[4, 112, 64, 1, 54, 1]" = torch.ops.aten.reshape.default(bmm_4, [4, 112, 64, 1, 54, 1]);  bmm_4 = None
        permute_32: "bf16[1, 4, 112, 1, 54, 64]" = torch.ops.aten.permute.default(view_31, [3, 0, 1, 5, 4, 2]);  view_31 = None
        view_32: "bf16[4, 112, 27, 64, 1, 1]" = torch.ops.aten.reshape.default(bmm_5, [4, 112, 27, 64, 1, 1]);  bmm_5 = None
        permute_33: "bf16[1, 4, 112, 27, 1, 64]" = torch.ops.aten.permute.default(view_32, [4, 0, 1, 2, 5, 3]);  view_32 = None
        permute_34: "bf16[1, 4, 112, 54, 64, 1]" = torch.ops.aten.permute.default(permute_32, [0, 1, 2, 4, 5, 3]);  permute_32 = None
        squeeze_2: "bf16[1, 4, 112, 54, 64]" = torch.ops.aten.squeeze.dim(permute_34, 5);  permute_34 = None
        permute_35: "bf16[1, 4, 112, 27, 64, 1]" = torch.ops.aten.permute.default(permute_33, [0, 1, 2, 3, 5, 4]);  permute_33 = None
        squeeze_3: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.squeeze.dim(permute_35, 5);  permute_35 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:370 in local_attn, code: q = q * scale
        mul_7: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.mul.Tensor(squeeze_3, 0.125);  squeeze_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:356 in <genexpr>, code: k, v = tuple(torch.cat((t[..., :-1, :, :], t[..., 1:, :, :]), dim=-2) for t in (k, v))
        slice_7: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.slice.Tensor(squeeze, 3, 0, 27)
        slice_8: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.slice.Tensor(squeeze, 3, 27, 54);  squeeze = None
        full_default_3: "bf16[1, 4, 113, 27, 64]" = torch.ops.aten.full.default([1, 4, 113, 27, 64], 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # No stacktrace found for following nodes
        slice_scatter_default: "bf16[1, 4, 113, 27, 64]" = torch.ops.aten.slice_scatter.default(full_default_3, slice_8, 2, 1, 9223372036854775807);  slice_8 = None
        slice_scatter_default_1: "bf16[1, 4, 113, 27, 64]" = torch.ops.aten.slice_scatter.default(full_default_3, slice_7, 2, 0, -1);  slice_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:356 in <genexpr>, code: k, v = tuple(torch.cat((t[..., :-1, :, :], t[..., 1:, :, :]), dim=-2) for t in (k, v))
        add_1: "bf16[1, 4, 113, 27, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default, slice_scatter_default_1);  slice_scatter_default = slice_scatter_default_1 = None
        slice_9: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.slice.Tensor(squeeze_2, 3, 0, 27)
        slice_10: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.slice.Tensor(squeeze_2, 3, 27, 54);  squeeze_2 = None
        
        # No stacktrace found for following nodes
        slice_scatter_default_2: "bf16[1, 4, 113, 27, 64]" = torch.ops.aten.slice_scatter.default(full_default_3, slice_10, 2, 1, 9223372036854775807);  slice_10 = None
        slice_scatter_default_3: "bf16[1, 4, 113, 27, 64]" = torch.ops.aten.slice_scatter.default(full_default_3, slice_9, 2, 0, -1);  full_default_3 = slice_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:356 in <genexpr>, code: k, v = tuple(torch.cat((t[..., :-1, :, :], t[..., 1:, :, :]), dim=-2) for t in (k, v))
        add_2: "bf16[1, 4, 113, 27, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_2, slice_scatter_default_3);  slice_scatter_default_2 = slice_scatter_default_3 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_3: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.constant_pad_nd.default(add_1, [0, 0, 0, 0, -1, 0]);  add_1 = None
        constant_pad_nd_4: "bf16[1, 4, 112, 27, 64]" = torch.ops.aten.constant_pad_nd.default(add_2, [0, 0, 0, 0, -1, 0]);  add_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:347 in <genexpr>, code: q, k, v = tuple(rearrange(t, "b h (n w) d -> b h n w d", w=window_size) for t in (q, k, v))
        view_33: "bf16[1, 4, 3024, 64]" = torch.ops.aten.reshape.default(constant_pad_nd_3, [1, 4, 3024, 64]);  constant_pad_nd_3 = None
        view_34: "bf16[1, 4, 3024, 64]" = torch.ops.aten.reshape.default(constant_pad_nd_4, [1, 4, 3024, 64]);  constant_pad_nd_4 = None
        view_35: "bf16[1, 4, 3024, 64]" = torch.ops.aten.reshape.default(mul_7, [1, 4, 3024, 64]);  mul_7 = None
        return (view_35, where_1, view_34, view_33, convert_element_type_29, view_21, convert_element_type_30, convert_element_type_19)
        