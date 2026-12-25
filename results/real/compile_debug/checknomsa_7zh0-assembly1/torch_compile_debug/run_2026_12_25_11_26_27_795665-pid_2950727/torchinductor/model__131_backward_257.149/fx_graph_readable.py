class GraphModule(torch.nn.Module):
    def forward(self, tangents_1: "f32[1, 384, 384]", tangents_2: "f32[1, 384, 384, 128]"):
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd_3: "f32[1, 384, 384]" = torch.ops.aten.constant_pad_nd.default(tangents_1, [0, 0, 0, 0]);  tangents_1 = None
        constant_pad_nd_4: "f32[1, 384, 384, 128]" = torch.ops.aten.constant_pad_nd.default(tangents_2, [0, 0, 0, 0, 0, 0]);  tangents_2 = None
        return (constant_pad_nd_3, constant_pad_nd_4, None)
        