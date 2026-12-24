class GraphModule(torch.nn.Module):
    def forward(self, primals_2: "i64[10]", primals_3: "f32[384, 384]", index_put: "f32[1, 384]", tangents_1: "f32[1, 384]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1606 in forward, code: return self.pooled_transform(segment_sum(x, dst_idx, dst_size))
        permute: "f32[384, 384]" = torch.ops.aten.permute.default(primals_3, [1, 0]);  primals_3 = None
        permute_1: "f32[384, 384]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        mm: "f32[1, 384]" = torch.ops.aten.mm.default(tangents_1, permute_1);  permute_1 = None
        permute_2: "f32[384, 1]" = torch.ops.aten.permute.default(tangents_1, [1, 0])
        mm_1: "f32[384, 384]" = torch.ops.aten.mm.default(permute_2, index_put);  permute_2 = index_put = None
        sum_1: "f32[1, 384]" = torch.ops.aten.sum.dim_IntList(tangents_1, [0], True);  tangents_1 = None
        view: "f32[384]" = torch.ops.aten.reshape.default(sum_1, [384]);  sum_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1592 in segment_sum, code: ).index_add_(0, dst_idx, src)
        index: "f32[10, 384]" = torch.ops.aten.index.Tensor(mm, [primals_2]);  mm = primals_2 = None
        expand: "f32[10, 384]" = torch.ops.aten.expand.default(index, [10, 384]);  index = None
        return (expand, None, mm_1, view)
        