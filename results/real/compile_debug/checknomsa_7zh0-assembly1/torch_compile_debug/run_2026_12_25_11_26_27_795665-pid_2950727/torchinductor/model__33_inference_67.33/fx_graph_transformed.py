class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[1, 384, 5]"):
        # File: /u/akadam2/MegaFold-CUDA-Graphs/MegaFold/megafold/model/megafold.py:9599 in torch_dynamo_resume_in_forward_at_9568, code: res_idx, _, chain_idx, _, _ = additional_molecule_feats.unbind(dim=-1)
        unbind = torch.ops.aten.unbind.int(arg0_1, -1);  arg0_1 = None
        getitem: "i64[1, 384]" = unbind[0]
        getitem_2: "i64[1, 384]" = unbind[2];  unbind = None
        return (getitem_2, getitem)
        