class GraphModule(torch.nn.Module):
    def forward(self, view_4: "bf16[147456, 139]", tangents_1: "bf16[1, 384, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:1611 in forward, code: return self.out_embedder(out)
        view_6: "bf16[147456, 128]" = torch.ops.aten.reshape.default(tangents_1, [147456, 128]);  tangents_1 = None
        permute_1: "bf16[128, 147456]" = torch.ops.aten.permute.default(view_6, [1, 0]);  view_6 = None
        mm_1: "bf16[128, 139]" = torch.ops.aten.mm.default(permute_1, view_4);  permute_1 = view_4 = None
        convert_element_type_12: "f32[128, 139]" = torch.ops.prims.convert_element_type.default(mm_1, torch.float32);  mm_1 = None
        return (convert_element_type_12, None)
        