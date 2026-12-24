class GraphModule(torch.nn.Module):
    def forward(self, tangents_1: "f32[]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2659 in torch_dynamo_resume_in_forward_at_2571, code: + confidence_loss * self.confidence_weight
        mul_8: "f32[]" = torch.ops.aten.mul.Tensor(tangents_1, 0.0001)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2658 in torch_dynamo_resume_in_forward_at_2571, code: + diffusion_loss * self.diffusion_weight
        mul_9: "f32[]" = torch.ops.aten.mul.Tensor(tangents_1, 4.0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2657 in torch_dynamo_resume_in_forward_at_2571, code: distogram_loss * self.distogram_weight
        mul_10: "f32[]" = torch.ops.aten.mul.Tensor(tangents_1, 0.03);  tangents_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2477 in calculate_confidence_loss, code: affinity_loss = sum(
        div_2: "f32[]" = torch.ops.aten.div.Tensor(mul_8, 1)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2478 in <genexpr>, code: sum((affinity_logits[i][j] * 0.0) for j in range(len(affinity_logits[i])))
        div_3: "f32[]" = torch.ops.aten.div.Tensor(div_2, 1);  div_2 = None
        mul_11: "f32[]" = torch.ops.aten.mul.Tensor(div_3, 0.0);  div_3 = None
        full_default: "f32[1]" = torch.ops.aten.full.default([1], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # No stacktrace found for following nodes
        select_scatter_default: "f32[1]" = torch.ops.aten.select_scatter.default(full_default, mul_11, 0, 0);  full_default = mul_11 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2453 in calculate_confidence_loss, code: resolved_loss = (resolved_logits * 0.0).mean()
        expand: "f32[1, 2, 3481]" = torch.ops.aten.expand.default(mul_8, [1, 2, 3481])
        div_4: "f32[1, 2, 3481]" = torch.ops.aten.div.Scalar(expand, 6962);  expand = None
        mul_12: "f32[1, 2, 3481]" = torch.ops.aten.mul.Tensor(div_4, 0.0);  div_4 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2439 in calculate_confidence_loss, code: plddt_loss = (plddt_logits * 0.0).mean()
        expand_1: "f32[1, 50, 3481]" = torch.ops.aten.expand.default(mul_8, [1, 50, 3481])
        div_5: "f32[1, 50, 3481]" = torch.ops.aten.div.Scalar(expand_1, 174050);  expand_1 = None
        mul_13: "f32[1, 50, 3481]" = torch.ops.aten.mul.Tensor(div_5, 0.0);  div_5 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2429 in calculate_confidence_loss, code: pde_loss = (pde_logits * 0.0).mean()
        expand_2: "f32[1, 64, 384, 384]" = torch.ops.aten.expand.default(mul_8, [1, 64, 384, 384]);  mul_8 = None
        div_6: "f32[1, 64, 384, 384]" = torch.ops.aten.div.Scalar(expand_2, 9437184);  expand_2 = None
        mul_14: "f32[1, 64, 384, 384]" = torch.ops.aten.mul.Tensor(div_6, 0.0)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/utils/model_utils.py:2415 in calculate_confidence_loss, code: pae_loss = (pae_logits * 0.0).mean()
        mul_15: "f32[1, 64, 384, 384]" = torch.ops.aten.mul.Tensor(div_6, 0.0);  div_6 = None
        return (mul_14, None, mul_15, mul_13, mul_12, select_scatter_default, mul_10, mul_9)
        