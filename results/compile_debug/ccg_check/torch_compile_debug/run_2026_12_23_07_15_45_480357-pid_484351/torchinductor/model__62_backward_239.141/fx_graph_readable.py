class GraphModule(torch.nn.Module):
    def forward(self, view: "f32[147456, 512]", tangents_1: "f32[1, 384, 384, 256]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:153 in _swiglu_backward, code: dy = dy.view(-1, D)
        view_2: "f32[147456, 256]" = torch.ops.aten.view.default(tangents_1, [-1, 256]);  tangents_1 = None
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:155 in _swiglu_backward, code: dx = torch.empty_like(x)
        empty_1: "f32[147456, 512]" = torch.ops.aten.empty.memory_format([147456, 512], dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/profiling/profile_step.py:157 in _swiglu_backward, code: _swiglu_backward_kernel[(M,)](dy, x, dx, dy.stride(0), D=D, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
        triton_kernel_wrapper_functional_proxy_1 = torch.ops.higher_order.triton_kernel_wrapper_functional(kernel_idx = 61, constant_args_idx = 57, grid = [(147456, 1, 1)], tma_descriptor_metadata = {}, kwargs = {'dy_ptr': view_2, 'x_ptr': view, 'dx_ptr': empty_1}, tensors_to_clone = ['dx_ptr']);  view_2 = view = empty_1 = None
        getitem_1: "f32[147456, 512]" = triton_kernel_wrapper_functional_proxy_1['dx_ptr'];  triton_kernel_wrapper_functional_proxy_1 = None
        
        # File: /sw/user/python/miniforge3-pytorch-2.10.0/lib/python3.12/site-packages/torch/nn/modules/container.py:253 in forward, code: input = module(input)
        view_5: "f32[1, 384, 384, 512]" = torch.ops.aten.view.default(getitem_1, [1, 384, 384, 512]);  getitem_1 = None
        return (view_5,)
        