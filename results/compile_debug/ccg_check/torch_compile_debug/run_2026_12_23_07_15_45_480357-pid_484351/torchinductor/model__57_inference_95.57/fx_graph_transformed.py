class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[4, 3481, 3]", arg1_1: "f32[4]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2808 in preconditioned_network_forward, code: padded_sigma = rearrange(sigma, "b -> b 1 1")
        view: "f32[4, 1, 1]" = torch.ops.aten.reshape.default(arg1_1, [4, 1, 1]);  arg1_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2769 in c_in, code: return 1 * (sigma**2 + self.sigma_data**2) ** -0.5
        pow_1: "f32[4, 1, 1]" = torch.ops.aten.pow.Tensor_Scalar(view, 2)
        add: "f32[4, 1, 1]" = torch.ops.aten.add.Tensor(pow_1, 256);  pow_1 = None
        pow_2: "f32[4, 1, 1]" = torch.ops.aten.pow.Tensor_Scalar(add, -0.5);  add = None
        mul: "f32[4, 1, 1]" = torch.ops.aten.mul.Tensor(pow_2, 1);  pow_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2811 in preconditioned_network_forward, code: self.c_in(padded_sigma) * noised_atom_pos,
        mul_1: "f32[4, 3481, 3]" = torch.ops.aten.mul.Tensor(mul, arg0_1);  mul = arg0_1 = None
        return (mul_1, view)
        