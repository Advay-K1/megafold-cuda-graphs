class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "bf16[1, 384, 384, 128]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:379 in layernorm_linear_forward, code: a = a.view(-1, shape[-1]) # change [*, seq_len, dim] into [M, K]
        view: "bf16[147456, 128]" = torch.ops.aten.view.default(arg0_1, [-1, 128]);  arg0_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:386 in layernorm_linear_forward, code: c = torch.empty((M, N), dtype=a.dtype, device=a.device)
        empty: "bf16[147456, 128]" = torch.ops.aten.empty.memory_format([147456, 128], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:387 in layernorm_linear_forward, code: Mean = torch.empty((M, ), dtype=a.dtype, device=a.device)
        empty_1: "bf16[147456]" = torch.ops.aten.empty.memory_format([147456], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:388 in layernorm_linear_forward, code: RSTD = torch.empty((M, ), dtype=a.dtype, device=a.device)
        empty_2: "bf16[147456]" = torch.ops.aten.empty.memory_format([147456], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedLayernormLinear/fused_layernorm_linear.py:392 in layernorm_linear_forward, code: _first_forward_kernel[(M, )](
        triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 31, constant_args_idx = 27, grid = [(147456, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'X_ptr': view, 'Mean_ptr': empty_1, 'RSTD_ptr': empty_2}, tensors_to_clone = ['Mean_ptr', 'RSTD_ptr']);  empty_1 = empty_2 = None
        getitem: "bf16[147456]" = triton_kernel_wrapper_functional_proxy['Mean_ptr']
        getitem_1: "bf16[147456]" = triton_kernel_wrapper_functional_proxy['RSTD_ptr'];  triton_kernel_wrapper_functional_proxy = None
        return (view, empty, getitem, getitem_1)
        