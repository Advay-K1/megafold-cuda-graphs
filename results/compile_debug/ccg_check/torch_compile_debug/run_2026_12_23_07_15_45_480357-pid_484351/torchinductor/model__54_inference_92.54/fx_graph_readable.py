class <lambda>(torch.nn.Module):
    def forward(self):
        # No stacktrace found for following nodes
        inductor_seeds_default: "i64[1]" = torch.ops.prims.inductor_seeds.default(1, device(type='cuda', index=0))
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3019 in noise_distribution, code: self.P_mean + self.P_std * torch.randn((batch_size,), device=self.device)
        inductor_lookup_seed_default: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
        inductor_random_default: "f32[49]" = torch.ops.prims.inductor_random.default([49], inductor_lookup_seed_default, 'randn');  inductor_lookup_seed_default = None
        mul: "f32[49]" = torch.ops.aten.mul.Tensor(inductor_random_default, 1.2);  inductor_random_default = None
        add: "f32[49]" = torch.ops.aten.add.Tensor(mul, -1.2);  mul = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3020 in noise_distribution, code: ).exp() * self.sigma_data
        exp: "f32[49]" = torch.ops.aten.exp.default(add);  add = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:3018 in noise_distribution, code: return (
        mul_1: "f32[49]" = torch.ops.aten.mul.Tensor(exp, 16);  exp = None
        return (mul_1,)
        