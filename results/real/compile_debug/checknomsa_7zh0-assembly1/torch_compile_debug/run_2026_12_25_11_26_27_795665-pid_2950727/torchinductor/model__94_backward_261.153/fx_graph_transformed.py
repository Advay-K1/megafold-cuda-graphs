class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 1, 1]", tangents_1: "f32[1, 3024, 3]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2753 in c_skip, code: return (self.sigma_data**2) / (sigma**2 + self.sigma_data**2)
        pow_1: "f32[1, 1, 1]" = torch.ops.aten.pow.Tensor_Scalar(primals_1, 2)
        add: "f32[1, 1, 1]" = torch.ops.aten.add.Tensor(pow_1, 256);  pow_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2761 in c_out, code: return sigma * self.sigma_data * (self.sigma_data**2 + sigma**2) ** -0.5
        mul_2: "f32[1, 1, 1]" = torch.ops.aten.mul.Tensor(primals_1, 16);  primals_1 = None
        pow_3: "f32[1, 1, 1]" = torch.ops.aten.pow.Tensor_Scalar(add, -0.5);  add = None
        mul_3: "f32[1, 1, 1]" = torch.ops.aten.mul.Tensor(mul_2, pow_3);  mul_2 = pow_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:2817 in torch_dynamo_resume_in_preconditioned_network_forward_at_2810, code: out = self.c_skip(padded_sigma) * noised_atom_pos + self.c_out(padded_sigma) * net_out
        mul_5: "f32[1, 3024, 3]" = torch.ops.aten.mul.Tensor(tangents_1, mul_3);  tangents_1 = mul_3 = None
        return (None, None, mul_5)
        