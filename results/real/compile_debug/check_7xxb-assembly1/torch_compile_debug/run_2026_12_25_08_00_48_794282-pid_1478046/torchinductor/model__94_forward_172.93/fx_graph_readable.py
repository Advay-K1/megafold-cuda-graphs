class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 1, 1]", primals_2: "f32[1, 2891, 3]", primals_3: "f32[1, 2891, 3]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2753 in c_skip, code: return (self.sigma_data**2) / (sigma**2 + self.sigma_data**2)
        pow_1: "f32[1, 1, 1]" = torch.ops.aten.pow.Tensor_Scalar(primals_1, 2)
        add: "f32[1, 1, 1]" = torch.ops.aten.add.Tensor(pow_1, 256);  pow_1 = None
        reciprocal: "f32[1, 1, 1]" = torch.ops.aten.reciprocal.default(add)
        mul: "f32[1, 1, 1]" = torch.ops.aten.mul.Tensor(reciprocal, 256);  reciprocal = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2817 in torch_dynamo_resume_in_preconditioned_network_forward_at_2810, code: out = self.c_skip(padded_sigma) * noised_atom_pos + self.c_out(padded_sigma) * net_out
        mul_1: "f32[1, 2891, 3]" = torch.ops.aten.mul.Tensor(mul, primals_2);  mul = primals_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2761 in c_out, code: return sigma * self.sigma_data * (self.sigma_data**2 + sigma**2) ** -0.5
        mul_2: "f32[1, 1, 1]" = torch.ops.aten.mul.Tensor(primals_1, 16)
        pow_3: "f32[1, 1, 1]" = torch.ops.aten.pow.Tensor_Scalar(add, -0.5);  add = None
        mul_3: "f32[1, 1, 1]" = torch.ops.aten.mul.Tensor(mul_2, pow_3);  mul_2 = pow_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2817 in torch_dynamo_resume_in_preconditioned_network_forward_at_2810, code: out = self.c_skip(padded_sigma) * noised_atom_pos + self.c_out(padded_sigma) * net_out
        mul_4: "f32[1, 2891, 3]" = torch.ops.aten.mul.Tensor(mul_3, primals_3);  mul_3 = primals_3 = None
        add_2: "f32[1, 2891, 3]" = torch.ops.aten.add.Tensor(mul_1, mul_4);  mul_1 = mul_4 = None
        return (add_2, primals_1)
        