class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[13, 384]", primals_2: "i64[13]", primals_3: "f32[384, 384]", primals_4: "f32[384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1587 in segment_sum, code: out = torch.zeros(
        full_default: "f32[1, 384]" = torch.ops.aten.full.default([1, 384], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1592 in segment_sum, code: ).index_add_(0, dst_idx, src)
        index_put: "f32[1, 384]" = torch.ops.aten.index_put_.default(full_default, [primals_2], primals_1, True);  full_default = primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1606 in forward, code: return self.pooled_transform(segment_sum(x, dst_idx, dst_size))
        permute: "f32[384, 384]" = torch.ops.aten.permute.default(primals_3, [1, 0])
        addmm: "f32[1, 384]" = torch.ops.aten.addmm.default(primals_4, index_put, permute);  primals_4 = permute = None
        return (addmm, primals_2, primals_3, index_put)
        