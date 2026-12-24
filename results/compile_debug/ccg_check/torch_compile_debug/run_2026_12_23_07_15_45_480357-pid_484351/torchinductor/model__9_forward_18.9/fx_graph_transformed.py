class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[1, 4, 3481, 64]", primals_2: "bf16[1, 4, 129, 27, 54]", primals_3: "bf16[1, 4, 3481, 64]", primals_4: "bf16[1, 4, 3481, 64]", primals_5: "f32[256, 128]", primals_6: "f32[256]", primals_7: "f32[1, 3481, 128]", primals_8: "f32[128, 256]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:333 in local_attn, code: mask = torch.ones((batch, seq_len), device=device, dtype=torch.bool)
        full_default: "b8[1, 3481]" = torch.ops.aten.full.default([1, 3481], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "bf16[1, 4, 3483, 64]" = torch.ops.aten.constant_pad_nd.default(primals_1, [0, 0, 0, 2], 0.0);  primals_1 = None
        constant_pad_nd_1: "bf16[1, 4, 3483, 64]" = torch.ops.aten.constant_pad_nd.default(primals_3, [0, 0, 0, 2], 0.0);  primals_3 = None
        constant_pad_nd_2: "bf16[1, 4, 3483, 64]" = torch.ops.aten.constant_pad_nd.default(primals_4, [0, 0, 0, 2], 0.0);  primals_4 = None
        constant_pad_nd_3: "b8[1, 3483]" = torch.ops.aten.constant_pad_nd.default(full_default, [0, 2], 0.0);  full_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:347 in <genexpr>, code: q, k, v = tuple(rearrange(t, "b h (n w) d -> b h n w d", w=window_size) for t in (q, k, v))
        view: "bf16[1, 4, 129, 27, 64]" = torch.ops.aten.reshape.default(constant_pad_nd, [1, 4, 129, 27, 64]);  constant_pad_nd = None
        view_1: "bf16[1, 4, 129, 27, 64]" = torch.ops.aten.reshape.default(constant_pad_nd_1, [1, 4, 129, 27, 64]);  constant_pad_nd_1 = None
        view_2: "bf16[1, 4, 129, 27, 64]" = torch.ops.aten.reshape.default(constant_pad_nd_2, [1, 4, 129, 27, 64]);  constant_pad_nd_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:348 in local_attn, code: mask = rearrange(mask, "b (n w) -> b n w", w=window_size)
        view_3: "b8[1, 129, 27]" = torch.ops.aten.reshape.default(constant_pad_nd_3, [1, 129, 27]);  constant_pad_nd_3 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_4: "bf16[1, 4, 130, 27, 64]" = torch.ops.aten.constant_pad_nd.default(view_1, [0, 0, 0, 0, 1, 0], 0.0);  view_1 = None
        constant_pad_nd_5: "bf16[1, 4, 130, 27, 64]" = torch.ops.aten.constant_pad_nd.default(view_2, [0, 0, 0, 0, 1, 0], 0.0);  view_2 = None
        constant_pad_nd_6: "b8[1, 130, 27]" = torch.ops.aten.constant_pad_nd.default(view_3, [0, 0, 1, 0], 0.0);  view_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:356 in <genexpr>, code: k, v = tuple(torch.cat((t[..., :-1, :, :], t[..., 1:, :, :]), dim=-2) for t in (k, v))
        slice_1: "bf16[1, 4, 129, 27, 64]" = torch.ops.aten.slice.Tensor(constant_pad_nd_4, 2, 0, -1)
        slice_2: "bf16[1, 4, 129, 27, 64]" = torch.ops.aten.slice.Tensor(constant_pad_nd_4, 2, 1, 9223372036854775807);  constant_pad_nd_4 = None
        cat: "bf16[1, 4, 129, 54, 64]" = torch.ops.aten.cat.default([slice_1, slice_2], -2);  slice_1 = slice_2 = None
        slice_3: "bf16[1, 4, 129, 27, 64]" = torch.ops.aten.slice.Tensor(constant_pad_nd_5, 2, 0, -1)
        slice_4: "bf16[1, 4, 129, 27, 64]" = torch.ops.aten.slice.Tensor(constant_pad_nd_5, 2, 1, 9223372036854775807);  constant_pad_nd_5 = None
        cat_1: "bf16[1, 4, 129, 54, 64]" = torch.ops.aten.cat.default([slice_3, slice_4], -2);  slice_3 = slice_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:357 in local_attn, code: mask = torch.cat((mask[..., :-1, :], mask[..., 1:, :]), dim=-1)
        slice_5: "b8[1, 129, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_6, 1, 0, -1)
        slice_6: "b8[1, 129, 27]" = torch.ops.aten.slice.Tensor(constant_pad_nd_6, 1, 1, 9223372036854775807);  constant_pad_nd_6 = None
        cat_2: "b8[1, 129, 54]" = torch.ops.aten.cat.default([slice_5, slice_6], -1);  slice_5 = slice_6 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:370 in local_attn, code: q = q * scale
        mul: "bf16[1, 4, 129, 27, 64]" = torch.ops.aten.mul.Tensor(view, 0.125);  view = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:393 in local_attn, code: sim = einsum(q, k, "... i d, ... j d -> ... i j")
        unsqueeze: "bf16[1, 4, 129, 27, 64, 1]" = torch.ops.aten.unsqueeze.default(mul, 5);  mul = None
        permute: "bf16[1, 4, 129, 27, 1, 64]" = torch.ops.aten.permute.default(unsqueeze, [0, 1, 2, 3, 5, 4]);  unsqueeze = None
        unsqueeze_1: "bf16[1, 4, 129, 54, 64, 1]" = torch.ops.aten.unsqueeze.default(cat, 5);  cat = None
        permute_1: "bf16[1, 4, 129, 1, 54, 64]" = torch.ops.aten.permute.default(unsqueeze_1, [0, 1, 2, 5, 3, 4]);  unsqueeze_1 = None
        permute_2: "bf16[4, 129, 27, 64, 1, 1]" = torch.ops.aten.permute.default(permute, [1, 2, 3, 5, 0, 4]);  permute = None
        view_4: "bf16[516, 27, 64]" = torch.ops.aten.reshape.default(permute_2, [516, 27, 64]);  permute_2 = None
        permute_3: "bf16[4, 129, 64, 1, 54, 1]" = torch.ops.aten.permute.default(permute_1, [1, 2, 5, 0, 4, 3]);  permute_1 = None
        view_5: "bf16[516, 64, 54]" = torch.ops.aten.reshape.default(permute_3, [516, 64, 54]);  permute_3 = None
        constant_pad_nd_default_2: "bf16[516, 32, 64]" = torch.ops.aten.constant_pad_nd.default(view_4, [0, 0, 0, 5, 0, 0])
        constant_pad_nd_default_3: "bf16[516, 64, 56]" = torch.ops.aten.constant_pad_nd.default(view_5, [0, 2, 0, 0, 0, 0])
        bmm_default_1: "bf16[516, 32, 56]" = torch.ops.aten.bmm.default(constant_pad_nd_default_2, constant_pad_nd_default_3);  constant_pad_nd_default_2 = constant_pad_nd_default_3 = None
        slice_tensor_2: "bf16[516, 27, 56]" = torch.ops.aten.slice.Tensor(bmm_default_1, 1, 0, -5);  bmm_default_1 = None
        slice_tensor_3: "bf16[516, 27, 54]" = torch.ops.aten.slice.Tensor(slice_tensor_2, 2, 0, -2);  slice_tensor_2 = None
        view_6: "bf16[4, 129, 27, 1, 1, 54]" = torch.ops.aten.reshape.default(slice_tensor_3, [4, 129, 27, 1, 1, 54]);  slice_tensor_3 = None
        permute_4: "bf16[1, 4, 129, 27, 54, 1]" = torch.ops.aten.permute.default(view_6, [4, 0, 1, 2, 5, 3]);  view_6 = None
        view_7: "bf16[1, 4, 129, 27, 54]" = torch.ops.aten.reshape.default(permute_4, [1, 4, 129, 27, 54]);  permute_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:400 in local_attn, code: sim = sim + attn_bias
        add: "bf16[1, 4, 129, 27, 54]" = torch.ops.aten.add.Tensor(view_7, primals_2);  view_7 = primals_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:418 in local_attn, code: sim = sim.masked_fill(~mask[:, None, :, None, :], max_neg_value(sim))
        unsqueeze_2: "b8[1, 1, 129, 54]" = torch.ops.aten.unsqueeze.default(cat_2, 1)
        unsqueeze_3: "b8[1, 1, 129, 1, 54]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, 3);  unsqueeze_2 = None
        bitwise_not: "b8[1, 1, 129, 1, 54]" = torch.ops.aten.bitwise_not.default(unsqueeze_3);  unsqueeze_3 = None
        full_default_1: "bf16[]" = torch.ops.aten.full.default([], -3.3895313892515355e+38, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "bf16[1, 4, 129, 27, 54]" = torch.ops.aten.where.self(bitwise_not, full_default_1, add);  bitwise_not = full_default_1 = add = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:422 in local_attn, code: attn = sim.softmax(dim=-1)
        convert_element_type_2: "f32[1, 4, 129, 27, 54]" = torch.ops.prims.convert_element_type.default(where, torch.float32)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:224 in forward, code: before = get_mem()
        prepare_softmax_online_default = torch.ops.prims.prepare_softmax_online.default(convert_element_type_2, -1)
        getitem: "f32[1, 4, 129, 27, 1]" = prepare_softmax_online_default[0]
        getitem_1: "f32[1, 4, 129, 27, 1]" = prepare_softmax_online_default[1];  prepare_softmax_online_default = None
        sub_tensor: "f32[1, 4, 129, 27, 54]" = torch.ops.aten.sub.Tensor(convert_element_type_2, getitem);  convert_element_type_2 = None
        exp_default: "f32[1, 4, 129, 27, 54]" = torch.ops.aten.exp.default(sub_tensor);  sub_tensor = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:422 in local_attn, code: attn = sim.softmax(dim=-1)
        div: "f32[1, 4, 129, 27, 54]" = torch.ops.aten.div.Tensor(exp_default, getitem_1);  exp_default = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:426 in local_attn, code: out = einsum(attn, v, "... i j, ... j d -> ... i d")
        convert_element_type_3: "bf16[1, 4, 129, 27, 54]" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        unsqueeze_4: "bf16[1, 4, 129, 27, 54, 1]" = torch.ops.aten.unsqueeze.default(convert_element_type_3, 5);  convert_element_type_3 = None
        permute_5: "bf16[1, 4, 129, 27, 1, 54]" = torch.ops.aten.permute.default(unsqueeze_4, [0, 1, 2, 3, 5, 4]);  unsqueeze_4 = None
        unsqueeze_5: "bf16[1, 4, 129, 54, 64, 1]" = torch.ops.aten.unsqueeze.default(cat_1, 5);  cat_1 = None
        permute_6: "bf16[1, 4, 129, 1, 64, 54]" = torch.ops.aten.permute.default(unsqueeze_5, [0, 1, 2, 5, 4, 3]);  unsqueeze_5 = None
        permute_7: "bf16[4, 129, 27, 54, 1, 1]" = torch.ops.aten.permute.default(permute_5, [1, 2, 3, 5, 0, 4]);  permute_5 = None
        view_8: "bf16[516, 27, 54]" = torch.ops.aten.reshape.default(permute_7, [516, 27, 54]);  permute_7 = None
        permute_8: "bf16[4, 129, 54, 1, 64, 1]" = torch.ops.aten.permute.default(permute_6, [1, 2, 5, 0, 4, 3]);  permute_6 = None
        view_9: "bf16[516, 54, 64]" = torch.ops.aten.reshape.default(permute_8, [516, 54, 64]);  permute_8 = None
        bmm_1: "bf16[516, 27, 64]" = torch.ops.aten.bmm.default(view_8, view_9)
        view_10: "bf16[4, 129, 27, 1, 1, 64]" = torch.ops.aten.reshape.default(bmm_1, [4, 129, 27, 1, 1, 64]);  bmm_1 = None
        permute_9: "bf16[1, 4, 129, 27, 64, 1]" = torch.ops.aten.permute.default(view_10, [4, 0, 1, 2, 5, 3]);  view_10 = None
        view_11: "bf16[1, 4, 129, 27, 64]" = torch.ops.aten.reshape.default(permute_9, [1, 4, 129, 27, 64]);  permute_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:430 in local_attn, code: out = rearrange(out, "b h n w d -> b h (n w) d")
        view_12: "bf16[1, 4, 3483, 64]" = torch.ops.aten.reshape.default(view_11, [1, 4, 3483, 64]);  view_11 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:434 in local_attn, code: out = out[..., :seq_len, :]
        slice_7: "bf16[1, 4, 3481, 64]" = torch.ops.aten.slice.Tensor(view_12, 2, 0, 3481);  view_12 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:45 in transpose, code: return x.permute(axes)
        permute_10: "bf16[1, 3481, 4, 64]" = torch.ops.aten.permute.default(slice_7, [0, 2, 1, 3]);  slice_7 = None
        
        # File: /u/akadam2/venvs/megafold/lib/python3.12/site-packages/einops/_torch_specific.py:73 in reshape, code: return x.reshape(shape)
        clone: "bf16[1, 3481, 4, 64]" = torch.ops.aten.clone.default(permute_10, memory_format = torch.contiguous_format);  permute_10 = None
        view_13: "bf16[1, 3481, 256]" = torch.ops.aten.reshape.default(clone, [1, 3481, 256]);  clone = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:247 in torch_dynamo_resume_in_forward_at_224, code: gates = self.to_gates(seq)
        convert_element_type_6: "bf16[1, 3481, 128]" = torch.ops.prims.convert_element_type.default(primals_7, torch.bfloat16);  primals_7 = None
        convert_element_type_7: "bf16[256, 128]" = torch.ops.prims.convert_element_type.default(primals_5, torch.bfloat16);  primals_5 = None
        convert_element_type_8: "bf16[256]" = torch.ops.prims.convert_element_type.default(primals_6, torch.bfloat16);  primals_6 = None
        view_14: "bf16[3481, 128]" = torch.ops.aten.reshape.default(convert_element_type_6, [3481, 128]);  convert_element_type_6 = None
        permute_11: "bf16[128, 256]" = torch.ops.aten.permute.default(convert_element_type_7, [1, 0]);  convert_element_type_7 = None
        addmm: "bf16[3481, 256]" = torch.ops.aten.addmm.default(convert_element_type_8, view_14, permute_11);  convert_element_type_8 = None
        view_15: "bf16[1, 3481, 256]" = torch.ops.aten.reshape.default(addmm, [1, 3481, 256])
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:248 in torch_dynamo_resume_in_forward_at_224, code: out = out * gates.sigmoid()
        sigmoid: "bf16[1, 3481, 256]" = torch.ops.aten.sigmoid.default(view_15);  view_15 = None
        mul_1: "bf16[1, 3481, 256]" = torch.ops.aten.mul.Tensor(view_13, sigmoid);  sigmoid = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:252 in torch_dynamo_resume_in_forward_at_224, code: return self.to_out(out)
        convert_element_type_12: "bf16[128, 256]" = torch.ops.prims.convert_element_type.default(primals_8, torch.bfloat16);  primals_8 = None
        permute_12: "bf16[256, 128]" = torch.ops.aten.permute.default(convert_element_type_12, [1, 0]);  convert_element_type_12 = None
        view_16: "bf16[3481, 256]" = torch.ops.aten.reshape.default(mul_1, [3481, 256]);  mul_1 = None
        mm: "bf16[3481, 128]" = torch.ops.aten.mm.default(view_16, permute_12)
        view_17: "bf16[1, 3481, 128]" = torch.ops.aten.reshape.default(mm, [1, 3481, 128]);  mm = None
        permute_15: "bf16[128, 256]" = torch.ops.aten.permute.default(permute_12, [1, 0]);  permute_12 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:247 in torch_dynamo_resume_in_forward_at_224, code: gates = self.to_gates(seq)
        permute_17: "bf16[256, 128]" = torch.ops.aten.permute.default(permute_11, [1, 0]);  permute_11 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:426 in local_attn, code: out = einsum(attn, v, "... i j, ... j d -> ... i d")
        permute_23: "bf16[516, 54, 27]" = torch.ops.aten.permute.default(view_8, [0, 2, 1]);  view_8 = None
        permute_24: "bf16[516, 64, 54]" = torch.ops.aten.permute.default(view_9, [0, 2, 1]);  view_9 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/attention.py:393 in local_attn, code: sim = einsum(q, k, "... i d, ... j d -> ... i j")
        permute_30: "bf16[516, 64, 27]" = torch.ops.aten.permute.default(view_4, [0, 2, 1]);  view_4 = None
        permute_31: "bf16[516, 54, 64]" = torch.ops.aten.permute.default(view_5, [0, 2, 1]);  view_5 = None
        return (view_17, cat_2, where, getitem, getitem_1, view_13, view_14, addmm, view_16, permute_15, permute_17, permute_23, permute_24, permute_30, permute_31)
        