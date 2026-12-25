class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[49, 175]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:5439 in torch_dynamo_resume_in_permute_atoms_at_5437, code: (is_res_permuted.sum(dim=-1) > 0).float().mean().item()
        sum_1: "f32[49]" = torch.ops.aten.sum.dim_IntList(arg0_1, [-1]);  arg0_1 = None
        gt: "b8[49]" = torch.ops.aten.gt.Scalar(sum_1, 0);  sum_1 = None
        convert_element_type: "f32[49]" = torch.ops.prims.convert_element_type.default(gt, torch.float32);  gt = None
        mean: "f32[]" = torch.ops.aten.mean.default(convert_element_type);  convert_element_type = None
        return (mean,)
        