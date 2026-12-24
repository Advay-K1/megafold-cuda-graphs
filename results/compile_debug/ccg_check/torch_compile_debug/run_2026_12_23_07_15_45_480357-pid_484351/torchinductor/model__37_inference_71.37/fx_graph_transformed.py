class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[1, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:596 in torch_dynamo_resume_in_batch_repeat_interleave_at_583, code: total_lens = lens.clamp(min=0).sum(dim=-1)
        clamp_min: "i64[1, 384]" = torch.ops.aten.clamp_min.default(arg0_1, 0)
        sum_1: "i64[1]" = torch.ops.aten.sum.dim_IntList(clamp_min, [-1]);  clamp_min = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:588 in torch_dynamo_resume_in_batch_repeat_interleave_at_583, code: arange = torch.arange(window_size, device=device)
        iota: "i64[12]" = torch.ops.prims.iota.default(12, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:592 in torch_dynamo_resume_in_batch_repeat_interleave_at_583, code: indices = arange[None, None, :] + offsets[..., None]
        unsqueeze: "i64[1, 12]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        unsqueeze_1: "i64[1, 1, 12]" = torch.ops.aten.unsqueeze.default(unsqueeze, 1);  unsqueeze = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:256 in exclusive_cumsum, code: return t.cumsum(dim=dim) - t
        cumsum: "i64[1, 384]" = torch.ops.aten.cumsum.default(arg0_1, -1)
        sub: "i64[1, 384]" = torch.ops.aten.sub.Tensor(cumsum, arg0_1);  cumsum = arg0_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:592 in torch_dynamo_resume_in_batch_repeat_interleave_at_583, code: indices = arange[None, None, :] + offsets[..., None]
        unsqueeze_2: "i64[1, 384, 1]" = torch.ops.aten.unsqueeze.default(sub, 2);  sub = None
        add: "i64[1, 384, 12]" = torch.ops.aten.add.Tensor(unsqueeze_1, unsqueeze_2);  unsqueeze_1 = unsqueeze_2 = None
        return (sum_1, add)
        