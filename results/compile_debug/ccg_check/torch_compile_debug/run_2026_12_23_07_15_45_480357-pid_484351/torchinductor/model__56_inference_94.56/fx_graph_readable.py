class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[49]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3000 in karras_loss_weight, code: return (sigma**2 + self.sigma_data**2) * (sigma * self.sigma_data) ** -2
        pow_1: "f32[49]" = torch.ops.aten.pow.Tensor_Scalar(arg0_1, 2)
        add: "f32[49]" = torch.ops.aten.add.Tensor(pow_1, 256);  pow_1 = None
        mul: "f32[49]" = torch.ops.aten.mul.Tensor(arg0_1, 16);  arg0_1 = None
        pow_2: "f32[49]" = torch.ops.aten.pow.Tensor_Scalar(mul, -2);  mul = None
        mul_1: "f32[49]" = torch.ops.aten.mul.Tensor(add, pow_2);  add = pow_2 = None
        return (mul_1,)
        