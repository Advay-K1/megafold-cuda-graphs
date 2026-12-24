class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[1, 384, 12]", arg1_1: "b8[1, 384, 12]", arg2_1: "i64[]", arg3_1: "i64[1, 3482]", arg4_1: "b8[1, 384]", arg5_1: "b8[1, 3481]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:634 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: ~output_mask[(...,) + (None,) * (output.dim() - output_mask.dim())],
        bitwise_not_1: "b8[1, 3481]" = torch.ops.aten.bitwise_not.default(arg5_1);  arg5_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:633 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output = output.masked_fill(
        full_default: "b8[]" = torch.ops.aten.full.default([], False, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:222 in pack_one, code: packed, ps = pack([t], pattern)
        view_2: "b8[1, 384, 1]" = torch.ops.aten.reshape.default(arg4_1, [1, 384, 1]);  arg4_1 = None
        clone_1: "b8[1, 384, 1]" = torch.ops.aten.clone.default(view_2);  view_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:603 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: indices = indices.masked_fill(~mask, max_len)  # scatter to sink position for padding
        bitwise_not: "b8[1, 384, 12]" = torch.ops.aten.bitwise_not.default(arg1_1);  arg1_1 = None
        where: "i64[1, 384, 12]" = torch.ops.aten.where.self(bitwise_not, arg2_1, arg0_1);  bitwise_not = arg2_1 = arg0_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:604 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: indices = rearrange(indices, "b n w -> b (n w)")
        view: "i64[1, 4608]" = torch.ops.aten.reshape.default(where, [1, 4608]);  where = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:608 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: seq_arange = torch.arange(seq, device=device)
        iota: "i64[384]" = torch.ops.prims.iota.default(384, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:609 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: seq_arange = repeat(seq_arange, "n -> b (n w)", b=batch, w=window_size)
        unsqueeze: "i64[1, 384]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        unsqueeze_1: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        expand: "i64[1, 384, 12]" = torch.ops.aten.expand.default(unsqueeze_1, [1, -1, 12]);  unsqueeze_1 = None
        clone: "i64[1, 384, 12]" = torch.ops.aten.clone.default(expand, memory_format = torch.contiguous_format);  expand = None
        view_1: "i64[1, 4608]" = torch.ops.aten.reshape.default(clone, [1, 4608]);  clone = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:613 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output_indices = output_indices.scatter(1, indices, seq_arange)
        scatter: "i64[1, 3482]" = torch.ops.aten.scatter.src(arg3_1, 1, view, view_1);  arg3_1 = view = view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:617 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output_indices = output_indices[:, :-1]
        slice_1: "i64[1, 3481]" = torch.ops.aten.slice.Tensor(scatter, 1, 0, -1);  scatter = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:624 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output_indices = repeat(output_indices, "b m -> b m d", d=feats.shape[-1])
        unsqueeze_2: "i64[1, 3481, 1]" = torch.ops.aten.unsqueeze.default(slice_1, 2);  slice_1 = None
        expand_1: "i64[1, 3481, 1]" = torch.ops.aten.expand.default(unsqueeze_2, [-1, -1, 1]);  unsqueeze_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:625 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output = feats.gather(1, output_indices)
        gather: "b8[1, 3481, 1]" = torch.ops.aten.gather.default(clone_1, 1, expand_1);  clone_1 = expand_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:231 in unpack_one, code: (unpacked,) = unpack(to_unpack, ps, default(unpack_pattern, pattern))
        view_3: "b8[1, 3481]" = torch.ops.aten.reshape.default(gather, [1, 3481]);  gather = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:633 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output = output.masked_fill(
        where_1: "b8[1, 3481]" = torch.ops.aten.where.self(bitwise_not_1, full_default, view_3);  bitwise_not_1 = full_default = view_3 = None
        return (where_1,)
        