class <lambda>(torch.nn.Module):
    def forward(self):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2507 in torch_dynamo_resume_in_forward_at_2505, code: indices = torch.arange(seq_len, device=device)
        iota: "i64[384]" = torch.ops.prims.iota.default(384, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2508 in torch_dynamo_resume_in_forward_at_2505, code: indices = repeat(indices, "n -> b n", b=batch_size)
        unsqueeze: "i64[1, 384]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        expand: "i64[1, 384]" = torch.ops.aten.expand.default(unsqueeze, [1, -1]);  unsqueeze = None
        return (expand,)
        