class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 64, 384, 384]", primals_2: "b8[1, 384]", primals_3: "f32[1, 64, 384, 384]", primals_4: "f32[1, 50, 3481]", primals_5: "f32[1, 2, 3481]", primals_6: "f32[1]", primals_7: "f32[]", primals_8: "f32[]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2415 in calculate_confidence_loss, code: pae_loss = (pae_logits * 0.0).mean()
        mul: "f32[1, 64, 384, 384]" = torch.ops.aten.mul.Tensor(primals_3, 0.0);  primals_3 = None
        mean: "f32[]" = torch.ops.aten.mean.default(mul);  mul = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2429 in calculate_confidence_loss, code: pde_loss = (pde_logits * 0.0).mean()
        mul_1: "f32[1, 64, 384, 384]" = torch.ops.aten.mul.Tensor(primals_1, 0.0);  primals_1 = None
        mean_1: "f32[]" = torch.ops.aten.mean.default(mul_1);  mul_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2439 in calculate_confidence_loss, code: plddt_loss = (plddt_logits * 0.0).mean()
        mul_2: "f32[1, 50, 3481]" = torch.ops.aten.mul.Tensor(primals_4, 0.0);  primals_4 = None
        mean_2: "f32[]" = torch.ops.aten.mean.default(mul_2);  mul_2 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2453 in calculate_confidence_loss, code: resolved_loss = (resolved_logits * 0.0).mean()
        mul_3: "f32[1, 2, 3481]" = torch.ops.aten.mul.Tensor(primals_5, 0.0);  primals_5 = None
        mean_3: "f32[]" = torch.ops.aten.mean.default(mul_3);  mul_3 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2478 in <genexpr>, code: sum((affinity_logits[i][j] * 0.0) for j in range(len(affinity_logits[i])))
        select: "f32[]" = torch.ops.aten.select.int(primals_6, 0, 0);  primals_6 = None
        mul_4: "f32[]" = torch.ops.aten.mul.Tensor(select, 0.0);  select = None
        add: "f32[]" = torch.ops.aten.add.Tensor(mul_4, 0);  mul_4 = None
        div: "f32[]" = torch.ops.aten.div.Tensor(add, 1);  add = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2477 in calculate_confidence_loss, code: affinity_loss = sum(
        add_1: "f32[]" = torch.ops.aten.add.Tensor(div, 0);  div = None
        div_1: "f32[]" = torch.ops.aten.div.Tensor(add_1, 1);  add_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2483 in calculate_confidence_loss, code: confidence_loss = pae_loss + pde_loss + plddt_loss + resolved_loss + affinity_loss
        add_2: "f32[]" = torch.ops.aten.add.Tensor(mean, mean_1);  mean = mean_1 = None
        add_3: "f32[]" = torch.ops.aten.add.Tensor(add_2, mean_2);  add_2 = mean_2 = None
        add_4: "f32[]" = torch.ops.aten.add.Tensor(add_3, mean_3);  add_3 = mean_3 = None
        add_5: "f32[]" = torch.ops.aten.add.Tensor(add_4, div_1);  add_4 = div_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2657 in torch_dynamo_resume_in_forward_at_2571, code: distogram_loss * self.distogram_weight
        mul_5: "f32[]" = torch.ops.aten.mul.Tensor(primals_7, 0.03);  primals_7 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2658 in torch_dynamo_resume_in_forward_at_2571, code: + diffusion_loss * self.diffusion_weight
        mul_6: "f32[]" = torch.ops.aten.mul.Tensor(primals_8, 4.0);  primals_8 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2657 in torch_dynamo_resume_in_forward_at_2571, code: distogram_loss * self.distogram_weight
        add_6: "f32[]" = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2659 in torch_dynamo_resume_in_forward_at_2571, code: + confidence_loss * self.confidence_weight
        mul_7: "f32[]" = torch.ops.aten.mul.Tensor(add_5, 0.0001);  add_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2657 in torch_dynamo_resume_in_forward_at_2571, code: distogram_loss * self.distogram_weight
        add_7: "f32[]" = torch.ops.aten.add.Tensor(add_6, mul_7);  add_6 = mul_7 = None
        return (add_7,)
        