class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 3024, 3]", primals_2: "f32[1, 3024, 128]", primals_3: "f32[1, 112, 27, 54, 16]", primals_4: "f32[1, 384, 384]", primals_5: "f32[1, 384, 417]", primals_6: "f32[1, 384, 384, 128]", primals_7: "bf16[1, 384, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:1221 in new_func, code: v.to(dtype=dtype)
        convert_element_type: "f32[1, 384, 384, 128]" = torch.ops.prims.convert_element_type.default(primals_7, torch.float32);  primals_7 = None
        return (primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, convert_element_type)
        