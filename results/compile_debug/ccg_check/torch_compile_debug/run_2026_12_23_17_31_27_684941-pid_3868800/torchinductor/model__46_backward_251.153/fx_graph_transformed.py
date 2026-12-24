class GraphModule(torch.nn.Module):
    def forward(self, tangents_1: "f32[1, 384, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1221 in new_func, code: v.to(dtype=dtype)
        convert_element_type_1: "bf16[1, 384, 384, 128]" = torch.ops.prims.convert_element_type.default(tangents_1, torch.bfloat16);  tangents_1 = None
        return (None, None, None, None, None, None, convert_element_type_1)
        