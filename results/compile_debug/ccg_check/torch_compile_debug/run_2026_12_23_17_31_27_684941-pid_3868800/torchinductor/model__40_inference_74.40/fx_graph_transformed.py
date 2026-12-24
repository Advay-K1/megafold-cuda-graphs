class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[1]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:599 in torch_dynamo_resume_in_batch_repeat_interleave_at_597, code: max_len = total_lens.amax()
        amax: "i64[]" = torch.ops.aten.amax.default(arg0_1);  arg0_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:601 in torch_dynamo_resume_in_batch_repeat_interleave_at_597, code: output_indices = torch.zeros((batch, max_len + 1), device=device, dtype=torch.long)
        add: "i64[]" = torch.ops.aten.add.Tensor(amax, 1)
        return (add, amax)
        