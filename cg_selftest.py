"""Correctness self-test of profiling/cuda_graphs.py on a real (small) MegaFold PairformerStack, on GPU.

T1  dropout off: graphed (k=1, k=2 blocks per graph, and per-sublayer checkpoint interception) vs. eager
    torch.utils.checkpoint: outputs, input grads and parameter grads must match (two steps, so replays are tested;
    three "recycle" forwards before the backward, like MegaFold's trunk).
T2  dropout on (p=0.25 row/col dropout as in MegaFold): the recompute inside the backward graph must reproduce the
    forward graph's output exactly (same dropout masks), and two different steps must draw different masks.
T3  multiple calls with grad before one backward (MegaFold's diffusion module runs on 13 chunks per step): the
    last recycle calls the stack on 3 differently-scaled inputs and sums the losses.
Exit code 1 if any check fails.
"""

import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

os.environ.setdefault("MASTER_ADDR", "localhost")
os.environ.setdefault("MASTER_PORT", str(29500 + random.randint(0, 1000)))
dist.init_process_group("nccl", rank=0, world_size=1)
torch.cuda.set_device(0)
torch.set_float32_matmul_precision("high")

import megafold.model.megafold as mf_mod  # noqa: E402
from megafold.distributed.parallel_info import setup_2d_parallel_groups  # noqa: E402

import cuda_graphs as cg  # noqa: E402

setup_2d_parallel_groups(data_parallel_size=1, sequence_parallel_size=1)
N, DEPTH = 96, 4
fails = []


def make_stack(dropout):
    torch.manual_seed(0)
    st = mf_mod.PairformerStack(depth=DEPTH, checkpoint=True, dropout_row_prob=0.25).cuda().train()
    for m in st.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.25 if dropout else 0.0
    # zero-initialised output projections would make some grads trivially zero: perturb all params
    with torch.no_grad():
        for p in st.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return st


def inputs(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    s = torch.randn(1, N, 384, device="cuda", generator=g, requires_grad=True)
    p = torch.randn(1, N, N, 128, device="cuda", generator=g, requires_grad=True)
    mask = torch.ones(1, N, dtype=torch.bool, device="cuda")
    mask[:, -7:] = False
    return s, p, mask


def step(st, seed, recycles=3, multi=1):
    s, p, mask = inputs(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for r in range(recycles):
            s_in = s if r == 0 else s + 0.1 * s_out.detach()
            p_in = p if r == 0 else p + 0.1 * p_out.detach()
            if r < recycles - 1 or multi == 1:
                s_out, p_out = st(single_repr=s_in, pairwise_repr=p_in, mask=mask, use_optimized_evo="triton")
                loss = (s_out.float() ** 2).mean() + (p_out.float() ** 2).mean()
            else:  # several grad calls of the same stack before one backward
                loss = 0.0
                for m in range(multi):
                    so, po = st(single_repr=s_in * (1 - 0.3 * m), pairwise_repr=p_in * (1 + 0.2 * m), mask=mask,
                                use_optimized_evo="triton")
                    loss = loss + (so.float() ** 2).mean() + (po.float() ** 2).mean() * (1 + m)
                    if m == 0:
                        s_out, p_out = so, po
    for q in st.parameters():
        q.grad = None
    loss.backward()
    grads = {n: q.grad.detach().clone() for n, q in st.named_parameters() if q.grad is not None}
    return loss.item(), s_out.detach().float().clone(), s.grad.clone(), p.grad.clone(), grads


def rel(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-12)).item()


def compare(tag, ref, got, tol=2e-2):
    l0, o0, gs0, gp0, g0 = ref
    l1, o1, gs1, gp1, g1 = got
    worst = max(((rel(g1[n], g0[n]), n) for n in g0), default=(0, ""))
    r = dict(loss=abs(l1 - l0) / abs(l0), out=rel(o1, o0), gs=rel(gs1, gs0), gp=rel(gp1, gp0), param=worst[0])
    missing = set(g0) - set(g1)
    ok = all(v < tol for v in r.values()) and not missing
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: " + " ".join(f"{k}={v:.2e}" for k, v in r.items())
          + f" worst_param={worst[1]} missing={len(missing)}", flush=True)
    if not ok:
        fails.append(tag)


# ---- T1 ---------------------------------------------------------------------------------------------------
st = make_stack(dropout=False)
ref = [step(st, 11), step(st, 12)]
noise = step(st, 11)
compare("eager vs eager (noise floor)", ref[0], noise)

for k in (1, 2):
    st_g = make_stack(dropout=False)
    graphs = cg.Graphs()
    cg.install_pairformer_blocks(st_g, graphs, k)
    got = [step(st_g, 11), step(st_g, 12), step(st_g, 11)]
    compare(f"pairformer k={k} step1 (capture)", ref[0], got[0])
    compare(f"pairformer k={k} step2 (replay)", ref[1], got[1])
    compare(f"pairformer k={k} step3 (replay)", ref[0], got[2])
    print("   stats:", dict(cg.STATS), flush=True)
    cg.STATS.clear()

orig_ckpt = mf_mod.checkpoint


class _M(torch.nn.Module):
    pass


st_g = make_stack(dropout=False)
model = _M()
model.pairformer = st_g
graphs = cg.Graphs()
cg.install_checkpoint_interceptor(mf_mod, model, graphs, {"pairformer"})
got = [step(st_g, 11), step(st_g, 12)]
compare("ckpt-interceptor (sublayer) step1", ref[0], got[0])
compare("ckpt-interceptor (sublayer) step2", ref[1], got[1])
print("   stats:", dict(cg.STATS), flush=True)
cg.STATS.clear()
mf_mod.checkpoint = orig_ckpt

# ---- T3: multiple grad calls per step ------------------------------------------------------------------
ref3 = [step(st, 11, multi=3), step(st, 12, multi=3)]
for k in (1, 2):
    st_g = make_stack(dropout=False)
    graphs = cg.Graphs()
    cg.install_pairformer_blocks(st_g, graphs, k)
    got = [step(st_g, 11, multi=3), step(st_g, 12, multi=3)]
    compare(f"multi-call x3 pairformer k={k} step1", ref3[0], got[0])
    compare(f"multi-call x3 pairformer k={k} step2", ref3[1], got[1])
    print("   stats:", dict(cg.STATS), flush=True)
    cg.STATS.clear()
st_g = make_stack(dropout=False)
model = _M()
model.pairformer = st_g
graphs = cg.Graphs()
cg.install_checkpoint_interceptor(mf_mod, model, graphs, {"pairformer"})
got = [step(st_g, 11, multi=3), step(st_g, 12, multi=3)]
compare("multi-call x3 ckpt-interceptor step1", ref3[0], got[0])
compare("multi-call x3 ckpt-interceptor step2", ref3[1], got[1])
print("   stats:", dict(cg.STATS), flush=True)
cg.STATS.clear()
mf_mod.checkpoint = orig_ckpt

# ---- T2 ---------------------------------------------------------------------------------------------------
st_d = make_stack(dropout=True)
graphs = cg.Graphs(check=True)
cg.install_pairformer_blocks(st_d, graphs, 1)
outs = []
for sd in (11, 11):
    step(st_d, sd, recycles=1)
    errs = []
    for u in graphs.units.values():
        if u.ok and u.recompute_out is not None:
            for a, b in zip(u.recompute_out, [u.out_kind[i][1] for i in u.diff_idx]):
                errs.append((a.float() - b.float()).abs().max().item())
    outs.append(st_d.layers[0])
    m = max(errs)
    ok = m == 0.0
    print(f"[{'PASS' if ok else 'FAIL'}] dropout: recompute (B graph) == forward (F graph) output, max|diff|={m:.3e}"
          f" over {len(errs)} tensors", flush=True)
    if not ok:
        fails.append("dropout recompute")
# different steps must give different masks: same inputs, two steps -> outputs differ
a = step(st_d, 11, recycles=1)[1]
b = step(st_d, 11, recycles=1)[1]
d = rel(a, b)
ok = d > 1e-3
print(f"[{'PASS' if ok else 'FAIL'}] dropout masks change between steps: rel diff of outputs={d:.3e}", flush=True)
if not ok:
    fails.append("dropout masks static")

print("SELFTEST", "FAILED: " + ", ".join(fails) if fails else "PASSED", flush=True)
dist.destroy_process_group()
sys.exit(1 if fails else 0)
