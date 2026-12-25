class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[1, 384, 14]", primals_2: "b8[1, 384, 14]", primals_3: "i64[]", primals_4: "i64[1, 2892]", primals_5: "f32[1, 384, 128]", primals_6: "b8[1, 2891]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:603 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: indices = indices.masked_fill(~mask, max_len)  # scatter to sink position for padding
        bitwise_not: "b8[1, 384, 14]" = torch.ops.aten.bitwise_not.default(primals_2);  primals_2 = None
        where: "i64[1, 384, 14]" = torch.ops.aten.where.self(bitwise_not, primals_3, primals_1);  bitwise_not = primals_3 = primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:604 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: indices = rearrange(indices, "b n w -> b (n w)")
        view: "i64[1, 5376]" = torch.ops.aten.reshape.default(where, [1, 5376]);  where = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:608 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: seq_arange = torch.arange(seq, device=device)
        iota: "i64[384]" = torch.ops.prims.iota.default(384, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:609 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: seq_arange = repeat(seq_arange, "n -> b (n w)", b=batch, w=window_size)
        unsqueeze: "i64[1, 384]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        unsqueeze_1: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        expand: "i64[1, 384, 14]" = torch.ops.aten.expand.default(unsqueeze_1, [1, -1, 14]);  unsqueeze_1 = None
        clone: "i64[1, 384, 14]" = torch.ops.aten.clone.default(expand, memory_format = torch.contiguous_format);  expand = None
        view_1: "i64[1, 5376]" = torch.ops.aten.reshape.default(clone, [1, 5376]);  clone = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:613 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output_indices = output_indices.scatter(1, indices, seq_arange)
        scatter: "i64[1, 2892]" = torch.ops.aten.scatter.src(primals_4, 1, view, view_1);  primals_4 = view = view_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:617 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output_indices = output_indices[:, :-1]
        slice_1: "i64[1, 2891]" = torch.ops.aten.slice.Tensor(scatter, 1, 0, -1)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:624 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output_indices = repeat(output_indices, "b m -> b m d", d=feats.shape[-1])
        unsqueeze_2: "i64[1, 2891, 1]" = torch.ops.aten.unsqueeze.default(slice_1, 2);  slice_1 = None
        expand_1: "i64[1, 2891, 128]" = torch.ops.aten.expand.default(unsqueeze_2, [-1, -1, 128]);  unsqueeze_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:625 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output = feats.gather(1, output_indices)
        gather: "f32[1, 2891, 128]" = torch.ops.aten.gather.default(primals_5, 1, expand_1);  primals_5 = expand_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:634 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: ~output_mask[(...,) + (None,) * (output.dim() - output_mask.dim())],
        unsqueeze_3: "b8[1, 2891, 1]" = torch.ops.aten.unsqueeze.default(primals_6, 2)
        bitwise_not_1: "b8[1, 2891, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_3);  unsqueeze_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:633 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output = output.masked_fill(
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "f32[1, 2891, 128]" = torch.ops.aten.where.self(bitwise_not_1, full_default, gather);  bitwise_not_1 = full_default = gather = None
        return (where_1, primals_6, scatter)
        