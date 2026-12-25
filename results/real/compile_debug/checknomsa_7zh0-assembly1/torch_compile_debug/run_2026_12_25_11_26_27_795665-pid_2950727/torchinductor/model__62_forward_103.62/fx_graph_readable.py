class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[1, 384, 384, 512]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:91 in swiglu_forward, code: x = x.view(-1, D)
        view: "f32[147456, 512]" = torch.ops.aten.view.default(primals_1, [-1, 512]);  primals_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:94 in swiglu_forward, code: y = torch.empty((M, dim_out), device=x.device, dtype=x.dtype)
        empty: "f32[147456, 256]" = torch.ops.aten.empty.memory_format([147456, 256], dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/FusedTransition/fused_transition.py:97 in swiglu_forward, code: _swiglu_forward_kernel[(M,)](
        triton_kernel_wrapper_functional_proxy = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 66, constant_args_idx = 62, grid = [(147456, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'x_ptr': view, 'y_ptr': empty}, tensors_to_clone = ['y_ptr']);  empty = None
        getitem: "f32[147456, 256]" = triton_kernel_wrapper_functional_proxy['y_ptr'];  triton_kernel_wrapper_functional_proxy = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/modules/container.py:253 in forward, code: input = module(input)
        view_4: "f32[1, 384, 384, 256]" = torch.ops.aten.view.default(getitem, [1, 384, 384, 256]);  getitem = None
        return (view_4, view)
        