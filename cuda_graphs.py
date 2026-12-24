"""Selective CUDA graphs for MegaFold training (eager PyTorch), at activation-checkpoint granularity.

Why a custom scheme rather than torch.cuda.make_graphed_callables / torch.compile(mode="reduce-overhead"):
MegaFold trains with activation checkpointing on every Pairformer / MSA / template / diffusion-transformer
sublayer (memory would not fit otherwise) and uses dropout inside those layers. make_graphed_callables keeps all
activations of the graphed region alive (no checkpointing), and naively capturing a checkpointed region would
replay a *different* dropout mask in the recompute than in the forward.

Scheme ("graphed activation checkpointing"). Every graphed unit U (a group of layers, f: tensors -> tensors) has
  F_U : CUDA graph of f under no_grad                                                  (forward, every recycle)
  B_U : CUDA graph of [recompute f with grad ; autograd.grad(outputs -> inputs, params)]   (backward)
i.e. exactly the work torch.utils.checkpoint does, but each is one cudaGraphLaunch instead of one launch per
kernel. The forward saves only U's inputs (copied into B_U's static input buffers), like checkpointing does.
Dropout: U owns a private graph-safe philox state (Generator.clone_state()) registered with both graphs; the
forward records that state's offset before replaying F_U and B_U is replayed from the same offset, so the
recompute regenerates the same dropout masks (verified by cg_selftest.py).
Parameter gradients come out of B_U in static buffers and are handed to .grad (aliased when .grad is None, added
otherwise), so clip_grad_norm_ and the optimizer see them as usual.

Memory safety: all graphs share one memory pool, which holds ONLY graph temporaries (dead at the end of every
replay, so any graph may reuse any other graph's temporaries). Everything that must outlive a replay lives outside
the pool: static inputs, F outputs, B input-grads / param-grads (preallocated from the warm-up run and written by a
copy at the end of each graph). (v1 kept outputs in the pool; backward replays in reverse capture order, so outputs
of later-captured graphs were clobbered by temporaries of earlier-captured ones.) Outputs that leave a stack are
cloned (escape guard), because the next call of the same unit (next recycle) rewrites its static output.
Every replay bumps the version counter of the unit's outputs:
if any autograd node saved an output of an earlier replay, backward fails loudly instead of silently reading
overwritten data.

Multiple calls with grad per step (MegaFold runs the diffusion module on 13 chunks of noise samples per step, so
every diffusion-transformer unit is used 13x before the backward): inputs are saved per call like non-reentrant
checkpointing does -- ordinary tensors by reference (+ version check at backward), inputs that are another unit's
static output buffer by copy (freed with the autograd graph). Right before each B replay the saved inputs are copied
into B's input buffers (non-grad buffers are shared between units and skip unchanged sources).

torch.compile: every graphed loop (pairformer-block front-end, and each selected stack's checkpoint loop) is
wrapped in torch.compiler.disable, so with a compiled model the graphed regions run as CUDA-graph replays of the
eager layers and everything else is compiled by Inductor.

Front-ends:
  * install_pairformer_blocks : replaces PairformerStack.to_checkpointed_layers on the instance; one unit = k
    consecutive Pairformer blocks (pairwise block + single attention-with-pair-bias + single transition each).
  * install_checkpoint_interceptor : replaces megafold.model.megafold.checkpoint (the per-sublayer non-reentrant
    checkpoint used by every stack); one unit = one checkpointed sublayer of the selected stacks
    (pairformer / msa / template / diffusion / distogram). This is the finest granularity.
A unit whose capture fails (CPU sync, unsupported op, ...) permanently falls back to the original eager path.
"""

from __future__ import annotations

import collections
import time
import weakref

import torch
from torch.autograd.graph import increment_version
from torch.utils._pytree import tree_flatten, tree_unflatten

STATS = collections.Counter()
LOG = []
_CAPTURING = [False]


def _log(msg):
    LOG.append(msg)
    print(f"[cg] {msg}", flush=True)


class _Inputs:
    """Static input buffers. A tensor that is the held output of an earlier unit is used in place (zero copy).
    Units that receive the same tensor object at capture share one buffer, refreshed once per source tensor
    (object identity via weakref + version counter), not once per unit."""

    def __init__(self, zero_copy=True):
        self.zero_copy = zero_copy
        self.static_outs = {}  # data_ptr -> held static output tensor of some unit
        self.static_storages = set()  # storage data_ptrs of static outputs (catches views too)
        self.by_src = {}  # (data_ptr, shape, dtype) at capture -> buffer
        self.last_src = {}  # id(buffer) -> (weakref(src), src._version)

    def buffer_for(self, x):
        held = self.static_outs.get(x.data_ptr()) if self.zero_copy else None
        if held is not None and held.shape == x.shape and held.dtype == x.dtype and held.stride() == x.stride():
            return held
        # share a buffer only with units that saw the very same (still alive) tensor object at capture
        key = (x.data_ptr(), tuple(x.shape), x.dtype)
        ent = self.by_src.get(key)
        if ent is not None and ent[1]() is x:
            return ent[0]
        buf = torch.empty_like(x, memory_format=torch.contiguous_format)
        self.by_src[key] = (buf, weakref.ref(x))
        return buf

    def is_static(self, x):
        return x.untyped_storage().data_ptr() in self.static_storages

    def refresh(self, buf, x):
        if x.data_ptr() == buf.data_ptr():
            return  # x aliases the buffer (output of the previous graphed unit)
        last = self.last_src.get(id(buf))
        if last is not None and last[0]() is x and last[1] == x._version:
            return
        with torch.no_grad():
            buf.copy_(x)
        STATS["input_copies"] += 1
        self.last_src[id(buf)] = (weakref.ref(x), x._version)


class _SharedBufs:
    """Backward-side scratch shared by all units with the same shapes: B input leaves, grad-output buffers, input-grad
    outputs. Safe because B replays are serialized and each buffer is filled right before / drained (cloned) right
    after its unit's replay. Saves one pairwise-sized tensor per unit per role."""

    def __init__(self):
        self.bufs = {}

    def get(self, role, idx, like, leaf=False):
        key = (role, idx, tuple(like.shape), like.dtype)
        b = self.bufs.get(key)
        if b is None:
            b = torch.empty_like(like, memory_format=torch.contiguous_format)
            if leaf:
                b.requires_grad_(True)
            self.bufs[key] = b
            STATS["shared_buf_MiB"] += b.numel() * b.element_size() >> 20
        return b


class GraphedUnit:
    def __init__(self, name, params, pool, inputs: _Inputs, inputs_B: _Inputs, shared: _SharedBufs, check=False):
        self.name, self.pool, self.inputs, self.inputs_B, self.check = name, pool, inputs, inputs_B, check
        self.shared = shared
        self.params = [p for p in params if p.requires_grad]
        self.ok = None  # None: not captured yet; True: captured; False: failed -> eager fallback
        self.calls = 0

    def capture(self, fn, xs):
        """Capture F and B for fn(*xs). Called in forward context (autocast state inherited)."""
        t0 = time.perf_counter()
        gen = torch.cuda.default_generators[torch.cuda.current_device()]
        orig_state = gen.graphsafe_get_state()
        try:
            self.rng = gen.clone_state()
            self.req = [x.requires_grad and x.is_floating_point() for x in xs]
            self.in_F = [self.inputs.buffer_for(x) for x in xs]
            for b, x in zip(self.in_F, xs):
                self.inputs.refresh(b, x)  # (raw copy_ here bumped versions other units had recorded)
            # B inputs: private leaf buffers for differentiable inputs, shared (outside-pool) buffers otherwise
            self.in_B = [self.shared.get("in_B", i, x, leaf=True) if r
                         else self.inputs_B.buffer_for(x) for i, (x, r) in enumerate(zip(xs, self.req))]
            with torch.no_grad():
                for bB, x, r in zip(self.in_B, xs, self.req):
                    if r:
                        bB.copy_(x)
                    else:
                        self.inputs_B.refresh(bB, x)
            in_B_ids = {id(b) for b in self.in_B}
            wrt = [b for b, r in zip(self.in_B, self.req) if r] + self.params
            self.has_B = len(wrt) > 0

            # ---- warm-up on a side stream (Triton JIT, cuBLAS workspaces, lazy inits) + output structure ----
            _CAPTURING[0] = True
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            gen.graphsafe_set_state(self.rng)
            with torch.cuda.stream(side):
                for _ in range(2):
                    with torch.no_grad():
                        wF = fn(*self.in_F)
                    if self.has_B:
                        with torch.enable_grad():
                            outs, _ = tree_flatten(fn(*self.in_B))
                            diff_idx = [i for i, o in enumerate(outs) if torch.is_tensor(o) and o.requires_grad
                                        and id(o) not in in_B_ids]
                            if diff_idx:
                                torch.autograd.grad([outs[i] for i in diff_idx], wrt,
                                                    grad_outputs=[torch.ones_like(outs[i]) for i in diff_idx],
                                                    allow_unused=True)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            self.diff_idx = diff_idx if self.has_B else []
            if not self.diff_idx:
                self.has_B = False

            # output structure from the warm-up; persistent output buffers OUTSIDE the pool
            in_F_ids = {id(b): i for i, b in enumerate(self.in_F)}
            wleaves, self.out_spec = tree_flatten(wF)
            self.out_kind = []
            for o in wleaves:
                if torch.is_tensor(o) and id(o) in in_F_ids:
                    self.out_kind.append(("in", in_F_ids[id(o)]))
                elif torch.is_tensor(o):
                    self.out_kind.append(("out", torch.empty_like(o, memory_format=torch.contiguous_format)))
                else:
                    self.out_kind.append(("const", o))
            del wF, wleaves
            assert all(self.out_kind[i][0] == "out" for i in self.diff_idx), "diff output is not a graph output"
            self.static_out_tensors = [v for k, v in self.out_kind if k == "out"]

            # ---- F graph ----
            self.gF = torch.cuda.CUDAGraph()
            self.gF.register_generator_state(self.rng)
            with torch.cuda.graph(self.gF, pool=self.pool), torch.no_grad():
                leaves, spec = tree_flatten(fn(*self.in_F))
                assert str(spec) == str(self.out_spec), "output structure changed between warm-up and capture"
                for (k, v), o in zip(self.out_kind, leaves):
                    if k == "out":
                        v.copy_(o)
                    elif k == "in":
                        assert o is self.in_F[v], "pass-through output changed"
                del leaves
            for v in self.static_out_tensors:
                self.inputs.static_outs[v.data_ptr()] = v
                self.inputs.static_storages.add(v.untyped_storage().data_ptr())

            # ---- B graph (recompute + grads) ----
            if self.has_B:
                # all outside the pool
                self.gout = [self.shared.get("gout", j, self.out_kind[i][1]) for j, i in enumerate(self.diff_idx)]
                n_in = sum(self.req)
                # input grads: shared (cloned after each replay); param grads: per unit (aliased into .grad)
                gbuf = [self.shared.get("gin", j, w) if j < n_in else torch.empty_like(w) for j, w in enumerate(wrt)]
                rbuf = [torch.empty_like(self.out_kind[i][1]) for i in self.diff_idx] if self.check else None
                self.gB = torch.cuda.CUDAGraph()
                self.gB.register_generator_state(self.rng)
                with torch.cuda.graph(self.gB, pool=self.pool), torch.enable_grad():
                    outsB, _ = tree_flatten(fn(*self.in_B))
                    grads = torch.autograd.grad([outsB[i] for i in self.diff_idx], wrt, grad_outputs=self.gout,
                                                allow_unused=True)
                    res = []
                    for g, b in zip(grads, gbuf):
                        if g is None:
                            res.append(None)
                        else:
                            b.copy_(g)
                            res.append(b)
                    if self.check:
                        for b, i in zip(rbuf, self.diff_idx):
                            b.copy_(outsB[i])
                    del outsB, grads
                self.recompute_out = rbuf
                n_in = sum(self.req)
                self.grads_in = res[:n_in]
                self.grads_params = res[n_in:]
            _CAPTURING[0] = False
            gen.graphsafe_set_state(orig_state)
            self.ok = True
            STATS["captured_units"] += 1
            STATS["capture_ms"] += int((time.perf_counter() - t0) * 1000)
        except Exception as e:  # noqa: BLE001
            _CAPTURING[0] = False
            gen.graphsafe_set_state(orig_state)
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            self.ok = False
            STATS["failed_units"] += 1
            _log(f"capture FAILED for {self.name}: {type(e).__name__}: {str(e).splitlines()[0][:240]}")
            self.gF = self.gB = self.in_B = self.gout = self.grads_in = self.grads_params = None

    # ---- replay ----------------------------------------------------------------------------------------------
    def forward_replay(self, xs, save: bool):
        """Replay F. With save=True returns (rng offset, per-call saved inputs) for the backward."""
        saved = None
        if save:
            saved = []
            with torch.no_grad():
                for x in xs:
                    if self.inputs.is_static(x):  # another unit's static output: rewritten later -> copy
                        c = torch.empty_like(x)
                        c.copy_(x)
                        saved.append((c, None))
                        STATS["save_copies"] += 1
                    else:
                        saved.append((x, x._version))
        for b, x in zip(self.in_F, xs):
            self.inputs.refresh(b, x)
        for t in self.static_out_tensors:
            increment_version(t)
        off = self.rng.get_offset()
        self.gF.replay()
        STATS["F_replays"] += 1
        self.calls += 1
        return off, saved

    def out_leaves(self, xs):
        lv = []
        for k, v in self.out_kind:
            lv.append(xs[v] if k == "in" else v.detach() if k == "out" else v)
        return lv

    def backward_replay(self, gouts, off, saved):
        with torch.no_grad():
            for b, r, (src, ver) in zip(self.in_B, self.req, saved):
                if ver is not None and src._version != ver:
                    raise RuntimeError(f"[cg] {self.name}: an input saved for backward was modified in place "
                                       f"(version {ver} -> {src._version})")
                if r:
                    b.copy_(src)
                    STATS["bwd_input_copies"] += 1
                else:
                    self.inputs_B.refresh(b, src)
        for buf, g in zip(self.gout, gouts):
            if g is None:
                buf.zero_()
            else:
                buf.copy_(g)
        for p, g in zip(self.params, self.grads_params):
            if g is not None and p.grad is g:
                # .grad still aliases this unit's buffer from an earlier call (multi-call step, or
                # zero_grad(set_to_none=False)): detach it before the replay overwrites the buffer
                p.grad = g.clone()
                STATS["grad_unalias_clones"] += 1
        self.rng.set_offset(off)
        self.gB.replay()
        STATS["B_replays"] += 1
        for p, g in zip(self.params, self.grads_params):
            if g is None:
                continue
            if p.grad is None:
                p.grad = g  # alias the static buffer: rewritten by the next replay, after the optimizer used it
            else:
                p.grad.add_(g)
        # autograd may hold an input grad (e.g. while accumulating grads of an input shared by several calls)
        # past this unit's next B replay, which rewrites the static buffer -> hand out copies
        STATS["grad_in_clones"] += sum(g is not None for g in self.grads_in)
        return [None if g is None else g.clone() for g in self.grads_in]


class _GraphedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, unit, n_x, *args):
        xs = args[:n_x]
        ctx.set_materialize_grads(False)
        ctx.unit = unit
        ctx.off, ctx.saved = unit.forward_replay(xs, save=True)
        lv = unit.out_leaves(xs)
        return tuple(lv[i] for i in unit.diff_idx)

    @staticmethod
    def backward(ctx, *gouts):
        unit = ctx.unit
        grads_in = iter(unit.backward_replay(gouts, ctx.off, ctx.saved))
        ctx.saved = None
        gx = [next(grads_in) if r else None for r in unit.req]
        return (None, None, *gx, None)


class Graphs:
    """Registry + shared memory pool for all graphed units of one model."""

    MAX_SIGS_PER_KEY = 3

    def __init__(self, check=False):
        self.pool = torch.cuda.graph_pool_handle()
        self.inputs = _Inputs()
        self.inputs_B = _Inputs(zero_copy=False)
        self.shared = _SharedBufs()
        self.units = {}
        self.sigs_per_key = collections.Counter()
        self.disabled_keys = set()
        self.check = check
        self.enabled = True

    def run(self, key, name, fn, params, inputs_tree):
        """Run fn(inputs_tree) through a graphed unit; returns fn's output structure, or None (= caller must run
        the eager path) when the unit cannot be graphed."""
        if key in self.disabled_keys:
            return None
        leaves, spec = tree_flatten(inputs_tree)
        t_idx = [i for i, l in enumerate(leaves) if torch.is_tensor(l)]
        t_set = set(t_idx)
        xs = [leaves[i] for i in t_idx]
        if any(not x.is_cuda for x in xs):
            return None
        const_sig = tuple(repr(leaves[i]) for i in range(len(leaves)) if i not in t_set)
        sig = (key, str(spec), const_sig, tuple((tuple(x.shape), x.stride(), x.dtype, x.requires_grad) for x in xs),
               torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))

        def flat_fn(*ts):
            lv = list(leaves)
            for i, t in zip(t_idx, ts):
                lv[i] = t
            return fn(tree_unflatten(lv, spec))

        unit = self.units.get(sig)
        grad_needed = torch.is_grad_enabled() and (any(x.requires_grad for x in xs)
                                                   or any(p.requires_grad for p in params))
        if unit is None:
            if not grad_needed:
                return None  # capture only from training (grad) calls
            self.sigs_per_key[key] += 1
            if self.sigs_per_key[key] > self.MAX_SIGS_PER_KEY:
                self.disabled_keys.add(key)
                _log(f"{name}: input signature keeps changing, graphing disabled for it")
                return None
            unit = GraphedUnit(name, params, self.pool, self.inputs, self.inputs_B, self.shared, check=self.check)
            self.units[sig] = unit
            unit.capture(flat_fn, xs)
        if not unit.ok:
            return None
        if grad_needed and unit.has_B:
            diff = _GraphedFn.apply(unit, len(xs), *xs, _DUMMY)
            lv = unit.out_leaves(xs)
            for i, o in zip(unit.diff_idx, diff):
                lv[i] = o
        else:
            unit.forward_replay(xs, save=False)
            lv = unit.out_leaves(xs)
        return tree_unflatten(lv, unit.out_spec)


_DUMMY = torch.empty(0, requires_grad=True)  # makes autograd call backward even if no tensor input needs grad


def _escape(graphs, out):
    """Clone tensors that are static graph outputs as they leave a stack: the next call of the same unit (next
    recycle) rewrites that buffer, which would corrupt anything that saved the tensor for backward."""
    if _CAPTURING[0]:
        return out
    static = graphs.inputs.static_outs

    def fix(t):
        if torch.is_tensor(t) and static.get(t.data_ptr()) is not None and t.numel() > 0:
            STATS["escape_clones"] += 1
            return t.clone()
        return t

    leaves, spec = tree_flatten(out)
    return tree_unflatten([fix(t) for t in leaves], spec)


def install_escape_guard(mod, graphs, method):
    orig = getattr(mod, method)

    def wrapped(*a, **kw):
        return _escape(graphs, orig(*a, **kw))

    # graphed regions are opaque to torch.compile: Dynamo graph-breaks here and the loop runs eagerly (graph replays)
    setattr(mod, method, torch.compiler.disable(wrapped))


# -------------------------------------------------------------------------------------------------------------
# front-end 1: Pairformer blocks, k blocks per graph
# -------------------------------------------------------------------------------------------------------------
def install_pairformer_blocks(stack, graphs: Graphs, k: int, tag="pairformer"):
    layers = list(stack.layers)
    assert stack.recurrent_depth == 1
    orig = stack.to_checkpointed_layers
    segs = [layers[i:i + k] for i in range(0, len(layers), k)]
    seg_params = [[p for blk in seg for m in blk for p in m.parameters()] for seg in segs]

    def segment_fn(blocks, kwargs):
        def f(inp):
            single_repr, pairwise_repr, mask = inp
            for pairwise_block, pair_bias_attn, single_transition in blocks:
                pairwise_repr = pairwise_block(pairwise_repr=pairwise_repr, mask=mask, **kwargs)
                single_repr = pair_bias_attn(single_repr, pairwise_repr=pairwise_repr, mask=mask, **kwargs) \
                    + single_repr
                single_repr = single_transition(single_repr) + single_repr
            return single_repr, pairwise_repr

        return f

    def to_checkpointed_layers(*, single_repr, pairwise_repr, mask=None, **kwargs):
        if not graphs.enabled:
            return orig(single_repr=single_repr, pairwise_repr=pairwise_repr, mask=mask, **kwargs)
        kw_key = tuple(sorted((a, repr(b)) for a, b in kwargs.items()))
        for j, seg in enumerate(segs):
            fn = segment_fn(seg, kwargs)
            out = graphs.run((tag, id(stack), k, j, kw_key), f"{tag}[{j * k}:{j * k + len(seg)}]", fn,
                             seg_params[j], (single_repr, pairwise_repr, mask))
            if out is None:
                STATS["eager_fallback_calls"] += 1
                out = torch.utils.checkpoint.checkpoint(fn, (single_repr, pairwise_repr, mask), use_reentrant=False)
            single_repr, pairwise_repr = out
        return _escape(graphs, (single_repr, pairwise_repr))

    stack.to_checkpointed_layers = torch.compiler.disable(to_checkpointed_layers)
    return len(segs)


# -------------------------------------------------------------------------------------------------------------
# front-end 2: intercept megafold's per-sublayer `checkpoint(layer_fn, inputs)` for selected stacks
# -------------------------------------------------------------------------------------------------------------
def install_checkpoint_interceptor(mf_mod, model, graphs: Graphs, stacks):
    owner = {}

    def tag(mod, name):
        if mod is not None:
            for m in mod.modules():
                owner.setdefault(id(m), name)

    tag(getattr(model, "pairformer", None), "pairformer")
    tag(getattr(model, "msa_module", None), "msa")
    tag(getattr(model, "template_embedder", None), "template")
    tag(getattr(model, "distogram_head", None), "distogram")
    tag(getattr(model, "diffusion_module", None), "diffusion")
    orig_ckpt = mf_mod.checkpoint

    def closure_module(fn):
        for cell in fn.__closure__ or ():
            try:
                c = cell.cell_contents
            except ValueError:
                continue
            if isinstance(c, torch.nn.Module):
                return c
        return None

    def checkpoint(fn, *args, **kwargs):
        if torch.compiler.is_compiling():
            # being traced by Dynamo => inside a NON-selected stack (selected stacks' loops are compiler-disabled
            # by the escape guard below), so stay transparent to torch.compile
            return orig_ckpt(fn, *args, **kwargs)
        mod = closure_module(fn)
        st = owner.get(id(mod)) if mod is not None else None
        if not graphs.enabled or st not in stacks or kwargs or len(args) != 1:
            return orig_ckpt(fn, *args, **kwargs)
        STATS[f"ckpt_calls:{st}"] += 1
        out = graphs.run(("ckpt", fn.__code__, id(mod)), f"{st}:{type(mod).__name__}#{id(mod) % 9973}",
                         lambda inp, fn=fn: fn(inp), list(mod.parameters()), args[0])
        if out is None:
            STATS["eager_fallback_calls"] += 1
            return orig_ckpt(fn, *args, **kwargs)
        return out

    mf_mod.checkpoint = checkpoint
    # escape guard on every checkpoint-loop method of the selected stacks
    for m in model.modules():
        if owner.get(id(m)) in stacks:
            for meth in ("to_checkpointed_layers", "to_checkpointed_serial_layers"):
                if meth in type(m).__dict__ and meth not in m.__dict__:
                    install_escape_guard(m, graphs, meth)
                    STATS["escape_guards"] += 1
    return owner
