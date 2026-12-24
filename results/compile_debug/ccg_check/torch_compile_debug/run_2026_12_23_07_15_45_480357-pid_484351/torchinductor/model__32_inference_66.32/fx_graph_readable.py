class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "bf16[147456, 128]", arg1_1: "bf16[128, 128]", arg2_1: "bf16[147456, 128]", arg3_1: "bf16[147456]", arg4_1: "bf16[147456]", arg5_1: "bf16[128]", arg6_1: "bf16[128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:402 in torch_dynamo_resume_in_layernorm_linear_forward_at_400, code: _second_forward_kernel[grid](
        triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 32, constant_args_idx = 28, grid = [(2304, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'a_ptr': arg0_1, 'b_ptr': arg1_1, 'c_ptr': arg2_1, 'WEIGHT': arg5_1, 'BIAS': arg6_1, 'Mean_ptr': arg3_1, 'RSTD_ptr': arg4_1}, tensors_to_clone = ['c_ptr']);  arg0_1 = arg1_1 = arg5_1 = arg6_1 = arg3_1 = arg4_1 = None
        getitem: "bf16[147456, 128]" = triton_kernel_wrapper_functional_proxy['c_ptr'];  triton_kernel_wrapper_functional_proxy = None
        copy_: "bf16[147456, 128]" = torch.ops.aten.copy_.default(arg2_1, getitem);  arg2_1 = copy_ = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:508 in forward, code: c, X, linear_weight, Mean, RSTD = layernorm_linear_forward(X, linear_weight, linear_bias, WEIGHT, BIAS, has_layernorm_bias, has_linear_bias, supported_configs[0])
        view_1: "bf16[1, 384, 384, 128]" = torch.ops.aten.view.default(getitem, [1, 384, 384, 128]);  getitem = None
        return (view_1,)
        