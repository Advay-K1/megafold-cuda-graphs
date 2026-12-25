class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384]", primals_2: "f32[1, 384, 384, 128]", primals_3: "b8[1, 384]"):
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/functional.py:5418 in pad, code: return torch._C._nn.pad(input, pad, mode, value)
        constant_pad_nd: "f32[1, 384, 384, 128]" = torch.ops.aten.constant_pad_nd.default(primals_2, [0, 0, 0, 0, 0, 0], 0.0);  primals_2 = None
        constant_pad_nd_1: "f32[1, 384, 384]" = torch.ops.aten.constant_pad_nd.default(primals_1, [0, 0, 0, 0], 0.0);  primals_1 = None
        constant_pad_nd_2: "b8[1, 384]" = torch.ops.aten.constant_pad_nd.default(primals_3, [0, 0], 0.0);  primals_3 = None
        return (constant_pad_nd_1, constant_pad_nd, constant_pad_nd_2)
        