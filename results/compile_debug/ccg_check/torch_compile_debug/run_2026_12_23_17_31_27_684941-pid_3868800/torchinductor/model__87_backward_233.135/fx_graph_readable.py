class GraphModule(torch.nn.Module):
    def forward(self, primals_6: "b8[1, 3481]", scatter: "i64[1, 3482]", tangents_1: "f32[1, 3481, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:634 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: ~output_mask[(...,) + (None,) * (output.dim() - output_mask.dim())],
        unsqueeze_3: "b8[1, 3481, 1]" = torch.ops.aten.unsqueeze.default(primals_6, 2);  primals_6 = None
        bitwise_not_1: "b8[1, 3481, 1]" = torch.ops.aten.bitwise_not.default(unsqueeze_3);  unsqueeze_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:633 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output = output.masked_fill(
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2: "f32[1, 3481, 128]" = torch.ops.aten.where.self(bitwise_not_1, full_default, tangents_1);  bitwise_not_1 = full_default = tangents_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:625 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output = feats.gather(1, output_indices)
        full_default_2: "f32[1, 384, 128]" = torch.ops.aten.full.default([1, 384, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:617 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output_indices = output_indices[:, :-1]
        slice_1: "i64[1, 3481]" = torch.ops.aten.slice.Tensor(scatter, 1, 0, -1);  scatter = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:624 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output_indices = repeat(output_indices, "b m -> b m d", d=feats.shape[-1])
        unsqueeze_2: "i64[1, 3481, 1]" = torch.ops.aten.unsqueeze.default(slice_1, 2);  slice_1 = None
        expand_1: "i64[1, 3481, 128]" = torch.ops.aten.expand.default(unsqueeze_2, [-1, -1, 128]);  unsqueeze_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:625 in torch_dynamo_resume_in_batch_repeat_interleave_at_601, code: output = feats.gather(1, output_indices)
        scatter_add: "f32[1, 384, 128]" = torch.ops.aten.scatter_add.default(full_default_2, 1, expand_1, where_2);  full_default_2 = expand_1 = where_2 = None
        return (None, None, None, None, scatter_add, None)
        