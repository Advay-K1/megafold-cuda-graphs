"""Profile ONE MegaFold training step on a single GPU, for Nsight Systems.

The step mirrors `megafold/trainer.py` for configs/megafold_1x1.yaml:
    loss, breakdown = model(**batch, dtype=bf16, return_loss_breakdown=True, call_confidence_head=False)
    loss.backward(); clip_grad_norm_(10.0); Adam(lr=1e-4).step(); zero_grad()

--mode eager    : stock trainer path (use_torch_compile=False, the 1x1 config default)
--mode compile  : trainer's use_torch_compile=True path, i.e. torch.compile(model) (dynamic=False)

Inputs: a fixed synthetic protein-like example (bs=1, --seq-len tokens, ~9 atoms/token, --msa-depth MSA rows,
--num-templates templates), collated with the repo's own collate function, so every step is shape-stable.

The number of recycling iterations is random in training (randint(1, 4)); here it is pinned with --recycles
(only the last recycle is differentiated, earlier ones are forward-only because of detach_when_recycling).

Section attribution (--sections):
  forward : NVTX push/pop range "fwd:<section>#<occurrence>" around every top-level child module of MegaFold and
            every child of the DiffusionModule (forward pre/post hooks).
  backward: an NVTX mark "bwd:<section>" from a gradient hook on the section's outputs; it fires on the autograd
            thread right before that section's backward kernels are launched. Each backward launch is attributed
            to the latest mark on its thread (activation-checkpoint recompute lands in the owning section).
  The hooks are wrapped in torch.compiler.disable, so under torch.compile they become graph breaks at section
  boundaries; that is why the compile run is also done without --sections to give the unperturbed totals.

Profiling: with --profile, the step with index --warmup is wrapped in cudaProfilerStart/Stop (use
`nsys --capture-range=cudaProfilerApi`). NVTX ranges phase:forward / phase:backward / phase:clip_grad /
phase:optimizer / phase:zero_grad delimit the phases. Afterwards --timed untraced steps measure step time.
"""

import argparse
import collections
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # megafold resolves data/ccd_data relative to the repo root

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["eager", "compile"], required=True)
parser.add_argument("--config", default="configs/megafold_1x1.yaml")
parser.add_argument("--seq-len", type=int, default=384)
parser.add_argument("--msa-depth", type=int, default=512)
parser.add_argument("--num-templates", type=int, default=4)
parser.add_argument("--recycles", type=int, default=4)
parser.add_argument("--warmup", type=int, default=2, help="steps before the profiled one (first compiles)")
parser.add_argument("--timed", type=int, default=3, help="untraced steps after the profiled one, for step time")
parser.add_argument("--profile", action="store_true", help="cudaProfilerStart/Stop around step --warmup")
parser.add_argument("--sections", action="store_true", help="NVTX section ranges/marks (see module doc)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--cg-pf-k", type=int, default=0,
                    help="CUDA graphs on the Pairformer stack, K blocks per graph (0 = off). eager mode only")
parser.add_argument("--cg-stacks", default="",
                    help="CUDA graphs per checkpointed sublayer for these stacks, comma list of "
                         "pairformer,msa,template,diffusion,distogram (pairformer ignored if --cg-pf-k>0)")
parser.add_argument("--cg-check", action="store_true",
                    help="correctness check: dropout off, compare loss/grads of eager vs CUDA-graph steps, exit")
parser.add_argument("--batch-file", default="",
                    help="real batch saved by real_data.py (torch.save of BatchedAtomInput.dict()); "
                         "overrides the synthetic example and --seq-len/--msa-depth/--num-templates")
parser.add_argument("--out", required=True)
args = parser.parse_args()

import torch  # noqa: E402
import torch.cuda.nvtx as nvtx  # noqa: E402
import torch.distributed as dist  # noqa: E402

torch.set_float32_matmul_precision("high")  # same as train.py
torch._dynamo.config.cache_size_limit = 256
torch._dynamo.config.accumulated_cache_size_limit = 4096

os.environ.setdefault("MASTER_ADDR", "localhost")
os.environ.setdefault("MASTER_PORT", str(29500 + random.randint(0, 1000)))
dist.init_process_group("nccl", rank=0, world_size=1)
torch.cuda.set_device(0)

import megafold.model.megafold as mf_mod  # noqa: E402
from megafold.configs import MegaFoldConfig  # noqa: E402
from megafold.distributed.parallel_info import get_parallel_info, setup_2d_parallel_groups  # noqa: E402
from megafold.inputs import (  # noqa: E402
    CONSTRAINT_DIMS,
    CONSTRAINTS_MASK_VALUE,
    DEFAULT_NUM_MOLECULE_MODS,
    IS_MOLECULE_TYPES,
    AtomInput,
    collate_inputs_to_batched_atom_input,
)
from megafold.utils.model_utils import exclusive_cumsum  # noqa: E402

setup_2d_parallel_groups(data_parallel_size=1, sequence_parallel_size=1)


# ---- pin the recycle count (the only random.randint call in megafold.py is the recycle draw) ----------------
class _RandomShim:
    def __init__(self, n):
        self._n = n

    def randint(self, a, b):
        return self._n

    def __getattr__(self, k):
        return getattr(random, k)


mf_mod.random = _RandomShim(args.recycles)

# ---- torch.compile compatibility (runtime patches, source tree untouched) ---------------------------------
if args.mode == "compile":
    # 1) EvoSP scatter/gather are identities with one SP rank, but they go through a custom autograd.Function
    #    that returns its input (a view); torch.compile rejects the later in-place update of that view.
    _orig_scatter, _orig_gather = mf_mod.scatter, mf_mod.gather

    def _scatter(input, dim=-1):
        return input if get_parallel_info()["sp_size"] == 1 else _orig_scatter(input, dim)

    def _gather(input, dim=-1):
        return input if get_parallel_info()["sp_size"] == 1 else _orig_gather(input, dim)

    mf_mod.scatter, mf_mod.gather = _scatter, _gather

    # 2) FusedSwiGLU backward writes dx into the saved forward input (in-place on another autograd.Function's
    #    output), which AOTAutograd forbids. Same kernel, same bytes moved, but writes into a fresh dx buffer.
    import triton
    import triton.language as tl

    import megafold.model.FusedTransition.fused_transition as ft

    @triton.jit
    def _swiglu_backward_kernel(dy_ptr, x_ptr, dx_ptr, stride, D: tl.constexpr, BLOCK_SIZE: tl.constexpr):
        row_idx = tl.program_id(axis=0).to(tl.int64)
        dy_ptr += row_idx * stride
        a_ptr = x_ptr + row_idx * stride * 2
        b_ptr = x_ptr + row_idx * stride * 2 + stride
        da_ptr = dx_ptr + row_idx * stride * 2
        db_ptr = dx_ptr + row_idx * stride * 2 + stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < D
        dy_row = tl.load(dy_ptr + col_offsets, mask=mask, other=0.0)
        a_row = tl.load(a_ptr + col_offsets, mask=mask, other=0.0)
        b_row = tl.load(b_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
        sig_b = tl.sigmoid(b_row)
        silu_b = b_row * sig_b
        da_row = dy_row * silu_b
        db_row = dy_row * (silu_b * (1 - sig_b) + sig_b) * a_row
        tl.store(da_ptr + col_offsets, da_row, mask=mask)
        tl.store(db_ptr + col_offsets, db_row, mask=mask)

    def _swiglu_backward(x, dy):
        ori_shape = dy.shape
        D = ori_shape[-1]
        dy = dy.view(-1, D)
        M = dy.shape[0]
        dx = torch.empty_like(x)
        BLOCK_SIZE, num_warps = ft.calculate_settings(D)
        _swiglu_backward_kernel[(M,)](dy, x, dx, dy.stride(0), D=D, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)
        return dx.view(ori_shape[:-1] + (D * 2,))

    ft.swiglu_backward = _swiglu_backward


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_example(n: int, msa_depth: int, num_templates: int, dim_atom_inputs: int) -> AtomInput:
    """A single-chain, protein-like example with n tokens (~9 atoms/token, like a real crop)."""
    g = torch.Generator().manual_seed(1234)
    molecule_atom_lens = torch.randint(6, 13, (n,), generator=g)
    m = int(molecule_atom_lens.sum())
    offsets = exclusive_cumsum(molecule_atom_lens)
    is_molecule_types = torch.zeros(n, IS_MOLECULE_TYPES, dtype=torch.bool)
    is_molecule_types[:, 0] = True  # protein
    idx = torch.arange(n)
    zeros = torch.zeros(n, dtype=torch.long)
    additional_molecule_feats = torch.stack([idx, idx, zeros, zeros, zeros], dim=-1)
    token_bonds = torch.zeros(n, n, dtype=torch.bool)
    token_bonds[idx[:-1], idx[1:]] = True
    token_bonds[idx[1:], idx[:-1]] = True
    center = offsets + molecule_atom_lens // 2
    return AtomInput(
        atom_inputs=torch.randn(m, dim_atom_inputs, generator=g),
        atompair_inputs=torch.randn(m, m, 5, generator=g),
        molecule_ids=torch.randint(0, 20, (n,), generator=g),
        token_bonds=token_bonds,
        molecule_atom_lens=molecule_atom_lens,
        additional_molecule_feats=additional_molecule_feats,
        additional_msa_feats=torch.randn(msa_depth, n, 2, generator=g),
        additional_token_feats=torch.randn(n, 33, generator=g),
        is_molecule_types=is_molecule_types,
        is_molecule_mod=torch.zeros(n, DEFAULT_NUM_MOLECULE_MODS, dtype=torch.bool),
        templates=torch.randn(num_templates, n, n, 108, generator=g),
        template_mask=torch.ones(num_templates, dtype=torch.bool),
        msa=torch.randn(msa_depth, n, 32, generator=g),
        msa_mask=torch.ones(msa_depth, dtype=torch.bool),
        atom_pos=torch.randn(m, 3, generator=g) * 10.0,
        molecule_atom_indices=center,
        distogram_atom_indices=center,
        resolved_labels=torch.ones(m, dtype=torch.long),
        chains=torch.tensor([0, -1]),
        atom_ids=torch.randint(0, 47, (m,), generator=g),  # config: num_atom_embeds=47
        atompair_ids=torch.randint(0, 11, (m, m), generator=g),  # config: num_atompair_embeds=11
        token_constraints=torch.full((n, n, sum(CONSTRAINT_DIMS.values())), CONSTRAINTS_MASK_VALUE),
    )


seed_all(args.seed)
cfg = MegaFoldConfig.from_yaml_file(args.config, ["model"])
model = cfg.create_instance().cuda().train()
num_params = sum(p.numel() for p in model.parameters())

EXAMPLE = {}
if args.batch_file:
    _saved = torch.load(args.batch_file, weights_only=False)
    EXAMPLE = _saved["info"]
    batch_dict = _saved["batch"]
else:
    batch_dict = collate_inputs_to_batched_atom_input(
        [make_example(args.seq_len, args.msa_depth, args.num_templates, cfg.dim_atom_inputs)],
        atoms_per_window=model.atoms_per_window,
    ).dict()
batch_kwargs = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch_dict.items()}
num_atoms = int(batch_kwargs["molecule_atom_lens"].sum())
# report the shapes actually fed to the model (real batches differ from the synthetic defaults)
args.seq_len = int(batch_kwargs["is_molecule_types"].shape[1])
args.msa_depth = int(batch_kwargs["msa"].shape[1]) if batch_kwargs.get("msa") is not None else 0
args.num_templates = (int(batch_kwargs["templates"].shape[1])
                      if batch_kwargs.get("templates") is not None else 0)
print(f"[input] {'real ' + EXAMPLE.get('file_id', '?') if args.batch_file else 'synthetic'}: "
      f"tokens={args.seq_len} atoms={num_atoms} msa_rows={args.msa_depth} templates={args.num_templates}",
      flush=True)

# ---- section instrumentation ------------------------------------------------------------------------------
OCC = collections.Counter()


def _iter_tensors(o):
    if torch.is_tensor(o):
        yield o
    elif isinstance(o, (tuple, list)):
        for x in o:
            yield from _iter_tensors(x)
    elif isinstance(o, dict):
        for x in o.values():
            yield from _iter_tensors(x)


def _make_hooks(name):
    @torch.compiler.disable
    def pre(mod, a):
        k = OCC[name]
        OCC[name] += 1
        nvtx.range_push(f"fwd:{name}#{k}")

    def _grad_hook(grad):
        nvtx.mark(f"bwd:{name}")

    @torch.compiler.disable
    def post(mod, a, out):
        nvtx.range_pop()
        if torch.is_grad_enabled():
            for t in _iter_tensors(out):
                if t.requires_grad and t.grad_fn is not None:
                    t.register_hook(_grad_hook)

    return pre, post


SECTIONS = []
if args.sections:
    seen = set()
    targets = [(n, m) for n, m in model.named_children()]
    targets += [(f"diffusion_module.{n}", m) for n, m in model.diffusion_module.named_children()]
    for n, m in targets:
        if id(m) in seen:
            continue
        seen.add(id(m))
        pre, post = _make_hooks(n)
        m.register_forward_pre_hook(pre)
        m.register_forward_hook(post)
        SECTIONS.append(n)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
# dynamic=False: with automatic-dynamic shapes Dynamo 2.10 crashes tracing MegaFold's user-defined Triton
# launches once a dim turns symbolic. Inputs are fixed, so static graphs are the natural setting anyway.
compiled = torch.compile(model, dynamic=False) if args.mode == "compile" else model

# ---- selective CUDA graphs ----------------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cuda_graphs as cg  # noqa: E402

CG_ON = args.cg_pf_k > 0 or bool(args.cg_stacks)
graphs = None
if CG_ON:
    graphs = cg.Graphs()
    if args.cg_pf_k > 0:
        nseg = cg.install_pairformer_blocks(model.pairformer, graphs, args.cg_pf_k)
        print(f"[cg] pairformer: {nseg} graphed units of {args.cg_pf_k} block(s)", flush=True)
    stacks = {x for x in args.cg_stacks.split(",") if x}
    if stacks:
        cg.install_checkpoint_interceptor(mf_mod, model, graphs, stacks)
        print(f"[cg] per-sublayer graphs for stacks: {sorted(stacks)}", flush=True)


def train_step():
    nvtx.range_push("phase:forward")
    loss, breakdown = compiled(
        **batch_kwargs,
        num_recycling_steps=args.recycles,
        dtype=torch.bfloat16,
        return_loss_breakdown=True,
        call_confidence_head=False,  # trainer calls it only every confidence_head_interval (=10) steps
    )
    nvtx.range_pop()
    nvtx.range_push("phase:backward")
    loss.backward()
    nvtx.range_pop()
    nvtx.range_push("phase:clip_grad")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    nvtx.range_pop()
    nvtx.range_push("phase:optimizer")
    optimizer.step()
    nvtx.range_pop()
    nvtx.range_push("phase:zero_grad")
    optimizer.zero_grad(set_to_none=True)
    nvtx.range_pop()
    return loss.detach()


if args.cg_check:
    assert CG_ON
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    def grads_of_step(seed, use_cg):
        graphs.enabled = use_cg
        seed_all(seed)
        loss, _ = compiled(**batch_kwargs, num_recycling_steps=args.recycles, dtype=torch.bfloat16,
                           return_loss_breakdown=True, call_confidence_head=False)
        loss.backward()
        # snapshots on the host: four fp32 copies of 509M grads do not fit next to the graphed model
        g = {n: p.grad.detach().float().cpu() for n, p in model.named_parameters() if p.grad is not None}
        optimizer.zero_grad(set_to_none=True)
        return float(loss), g

    def cmp(tag, a, b):
        la, ga = a
        lb, gb = b
        rel = {n: ((gb[n] - ga[n]).norm() / (ga[n].norm() + 1e-12)).item() for n in ga if n in gb}
        missing = sorted(set(ga) ^ set(gb))
        tot = (torch.sqrt(sum(((gb[n] - ga[n]) ** 2).sum() for n in rel)) /
               torch.sqrt(sum((ga[n] ** 2).sum() for n in rel))).item()
        worst = sorted(rel.items(), key=lambda kv: -kv[1])[:5]
        print(f"[check] {tag}: loss {la:.6f} vs {lb:.6f} (rel {abs(la - lb) / abs(la):.2e}); global grad rel "
              f"diff {tot:.2e}; params compared {len(rel)}, mismatched-presence {len(missing)}; worst: "
              + ", ".join(f"{n}={v:.1e}" for n, v in worst), flush=True)
        return dict(loss_a=la, loss_b=lb, global_rel=tot, worst=worst, missing=missing[:20])

    ref = grads_of_step(1000, False)
    ref2 = grads_of_step(1000, False)
    cg1 = grads_of_step(1000, True)   # captures
    cg2 = grads_of_step(1000, True)   # replays
    M = args.mode
    rep = dict(mode=M, noise_floor=cmp(f"{M} vs {M}", ref, ref2),
               capture_step=cmp(f"{M} vs {M}+CG (capture step)", ref, cg1),
               replay_step=cmp(f"{M} vs {M}+CG (replay step)", ref, cg2), stats=dict(cg.STATS), log=cg.LOG)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    dist.destroy_process_group()
    sys.exit(0)

step_times, losses, occ_profiled = [], [], {}
total = args.warmup + 1 + args.timed
for step in range(total):
    seed_all(args.seed + step)
    OCC.clear()
    is_prof = args.profile and step == args.warmup
    torch.cuda.synchronize()
    if is_prof:
        torch.cuda.profiler.start()
        nvtx.range_push("step")
    t0 = time.perf_counter()
    loss = train_step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if is_prof:
        nvtx.range_pop()
        torch.cuda.profiler.stop()
        occ_profiled = dict(OCC)
    step_times.append(dt)
    losses.append(float(loss))
    tag = " (profiled)" if is_prof else ""
    print(f"[{args.mode}] step {step:3d}  {dt * 1e3:9.1f} ms  loss {float(loss):.5f}{tag}", flush=True)
    if step == 0:
        torch.cuda.reset_peak_memory_stats()

timed = step_times[args.warmup + 1:]
result = dict(
    mode=args.mode,
    sections=args.sections,
    section_list=SECTIONS,
    section_calls_in_profiled_step=occ_profiled,
    seq_len=args.seq_len,
    num_atoms=num_atoms,
    msa_depth=args.msa_depth,
    num_templates=args.num_templates,
    example=EXAMPLE or "synthetic",
    recycles=args.recycles,
    batch_size=1,
    confidence_head=False,
    num_params=num_params,
    warmup=args.warmup,
    first_step_s=step_times[0],
    profiled_step_ms=step_times[args.warmup] * 1e3,
    untraced_step_ms_mean=statistics.mean(timed) * 1e3 if timed else None,
    untraced_step_ms_min=min(timed) * 1e3 if timed else None,
    step_ms_all=[t * 1e3 for t in step_times],
    losses=losses,
    peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30,
    gpu=torch.cuda.get_device_name(0),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    triton=__import__("triton").__version__,
    host=os.uname().nodename,
    slurm_job=os.environ.get("SLURM_JOB_ID"),
    cg_pf_k=args.cg_pf_k,
    cg_stacks=args.cg_stacks,
    cg_stats=dict(cg.STATS),
    cg_log=cg.LOG[:50],
    max_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(result, indent=2))
print(json.dumps({k: v for k, v in result.items() if k not in ("step_ms_all", "losses")}, indent=2))
dist.destroy_process_group()
