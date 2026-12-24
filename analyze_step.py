"""Analyze the nsys sqlite export of ONE profiled MegaFold training step (see profile_step.py).

For every GPU operation (kernel / memcpy / memset) launched inside the captured step, joined to the CUDA API call
that launched it (correlationId), we derive:
  phase    : forward / backward / clip_grad / optimizer / zero_grad  (time of the launch call vs. main-thread
             NVTX "phase:*" ranges)
  section  : forward  -> innermost "fwd:<section>#k" NVTX range open on the launching thread
             backward -> latest "bwd:<section>" NVTX mark on the launching thread (autograd thread)
  type     : kernel family from the demangled name (Inductor Triton, MegaFold Triton, cuBLAS, ATen, ...)

CPU launch-overhead metrics (all per launching thread, inside the captured step):
  launch_api_ms : time inside the launch calls themselves (cudaLaunchKernel*, cuLaunchKernel*, cudaMemcpyAsync
                  (non-DtoH), cudaMemsetAsync) -- the driver/runtime cost of a launch, lower bound.
  aux_api_ms    : other non-blocking CUDA API calls made per launch (cuKernelGetFunction / cuKernelGetAttribute
                  from the Triton launcher, cudaStreamIsCapturing from the caching allocator, ...)
  host_issue_ms : CPU time between consecutive CUDA API calls on a thread + the non-blocking API time, i.e. all
                  host work (Python, autograd, dispatcher, Inductor wrapper, driver) spent issuing GPU work.
                  Time blocked in synchronizing calls (cudaStreamSynchronize / cudaDeviceSynchronize / DtoH
                  copies, i.e. .item()/.cpu()) is excluded. Gaps are clipped to the start of the current phase.
  gpu_idle_ms   : GPU time with no kernel/copy running between the first and last op of the step -- the part of
                  the CPU overhead that is *exposed* (not hidden behind GPU work). Each idle gap is charged to the
                  op that ends it (the op the GPU was waiting for).
Note: nsys API tracing itself adds ~1-2 us to every traced CUDA API call, so launch_api_ms is inflated a little.
"""

import argparse
import bisect
import collections
import json
import re
import sqlite3
import sys

ap = argparse.ArgumentParser()
ap.add_argument("sqlite")
ap.add_argument("--out", required=True)
ap.add_argument("--run-json", default=None, help="profile_step.py result json (step time, recycles)")
a = ap.parse_args()

con = sqlite3.connect(a.sqlite)
tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
STR = dict(con.execute("select id, value from StringIds"))

# ---------------- NVTX ----------------
nv = []
for start, end, etype, text, text_id, tid in con.execute(
        "select start, end, eventType, text, textId, globalTid from NVTX_EVENTS"):
    t = text if text is not None else STR.get(text_id)
    if t is None:
        continue
    nv.append((start, end, t, tid))

step_rng = [x for x in nv if x[2] == "step"]
assert step_rng, "no 'step' NVTX range: was the profiled step captured?"
STEP_T0, STEP_T1, _, MAIN_TID = step_rng[0]
phases = sorted((s, e, t.split(":", 1)[1]) for s, e, t, tid in nv if t.startswith("phase:") and e)
phase_starts = [p[0] for p in phases]


def phase_of(t):
    i = bisect.bisect_right(phase_starts, t) - 1
    if i >= 0 and phases[i][0] <= t <= phases[i][1]:
        return phases[i][2], phases[i][0]
    return "other", STEP_T0


fwd_ranges = collections.defaultdict(list)  # tid -> [(start, end, name)]
bwd_marks = collections.defaultdict(list)  # tid -> [(t, name)]
for s, e, t, tid in nv:
    if t.startswith("fwd:") and e:
        fwd_ranges[tid].append((s, e, t[4:]))
    elif t.startswith("bwd:"):
        bwd_marks[tid].append((s, t[4:]))
for v in fwd_ranges.values():
    v.sort()
for v in bwd_marks.values():
    v.sort()
mark_times = {tid: [m[0] for m in v] for tid, v in bwd_marks.items()}


def fwd_section(tid, t):
    """innermost forward range containing t on thread tid (ranges are properly nested per thread)."""
    best = None
    for s, e, n in fwd_ranges.get(tid, ()):
        if s > t:
            break
        if e >= t:
            best = n  # later start among containing ranges = more nested
    return best


def bwd_section(tid, t):
    ts = mark_times.get(tid)
    if not ts:
        return None
    i = bisect.bisect_right(ts, t) - 1
    return bwd_marks[tid][i][1] if i >= 0 else None


# ---------------- CUDA API calls ----------------
api = []
for s, e, tid, corr, nid in con.execute(
        "select start, end, globalTid, correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME "
        "where start >= ? and start <= ?", (STEP_T0, STEP_T1)):
    api.append((s, e, tid, corr, re.sub(r"_v\d+$", "", STR[nid])))
api.sort()

# ---------------- GPU activities ----------------
gpu = collections.defaultdict(list)  # correlationId -> [activity]; a cudaGraphLaunch owns all its graph's ops
for s, e, strm, corr, dn, sn, gnode in con.execute(
        "select start, end, streamId, correlationId, demangledName, shortName, graphNodeId "
        "from CUPTI_ACTIVITY_KIND_KERNEL"):
    gpu[corr].append(dict(start=s, end=e, stream=strm, kind="kernel", name=STR.get(dn) or STR.get(sn) or "?",
                          graph=gnode is not None))
COPYKIND = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP", 3: "HtoA", 4: "AtoH"}
for s, e, strm, corr, ck, nb in con.execute(
        "select start, end, streamId, correlationId, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY"):
    gpu[corr].append(dict(start=s, end=e, stream=strm, kind="memcpy", name=f"memcpy {COPYKIND.get(ck, ck)}",
                          bytes=nb, graph=False))
for s, e, strm, corr, nb in con.execute(
        "select start, end, streamId, correlationId, bytes from CUPTI_ACTIVITY_KIND_MEMSET"):
    gpu[corr].append(dict(start=s, end=e, stream=strm, kind="memset", name="memset", bytes=nb, graph=False))


# ---------------- kernel families ----------------
MEGAFOLD_TRITON = {
    "_attn_fwd": "EvoAttention (EvoFlash-3D)", "_attn_bwd_preprocess": "EvoAttention (EvoFlash-3D)",
    "_attn_bwd_dq": "EvoAttention (EvoFlash-3D)", "_attn_bwd_dk_dv": "EvoAttention (EvoFlash-3D)",
    "_first_forward_kernel": "LayernormLinear", "_second_forward_kernel": "LayernormLinear",
    "_first_backward_kernel": "LayernormLinear", "_second_backward_kernel": "LayernormLinear",
    "_swiglu_forward_kernel": "SwiGLU (FusedTransition)", "_swiglu_backward_kernel": "SwiGLU (FusedTransition)",
}
GEMM_PAT = re.compile(r"gemm|gemv|nvjet|cutlass|xmma|cublas|splitKreduce|s16816|s1688|sm90_|sm80_|ampere_|"
                      r"hopper_|Kernel2", re.I)


def family(name, launch_api):
    """returns (family, subtype)."""
    if name.startswith("memcpy"):
        return "memcpy", name
    if name == "memset":
        return "memset", "memset"
    base = name.split("(")[0].split("<")[0].strip()
    base = base.replace("void ", "").strip()
    if base in MEGAFOLD_TRITON:
        return "MegaFold Triton", MEGAFOLD_TRITON[base]
    m = re.match(r"triton_(poi|red|per|tem|for|mm|bmm|convolution)\w*", base)
    if m:
        sub = {"poi": "pointwise", "red": "reduction", "per": "persistent reduction", "tem": "template (mm)",
               "for": "foreach"}.get(m.group(1), m.group(1))
        return "Inductor Triton", sub
    nm = name
    if "nccl" in nm.lower():
        return "NCCL", "nccl"
    if re.search(r"flash|fmha|mem_eff|attention_kernel", nm, re.I):
        return "SDPA / flash attention", base
    if "cudnn" in nm.lower():
        return "cuDNN", base
    if re.search(r"syevj|cusolver|gesvd|geqrf|potrf|getrf|ormqr|orgqr|magma|batch_eig|syevd|svd", nm, re.I):
        return "cuSOLVER / linalg", base
    if GEMM_PAT.search(nm):
        return "cuBLAS / cuBLASLt GEMM", "gemm"
    if "cub::" in nm or "thrust::" in nm or nm.startswith("CUB"):
        return "CUB / Thrust", base.split("::")[-1]
    if "at::" in nm or "c10::" in nm:
        n = nm.lower()
        for key, lab in [("elementwise", "elementwise"), ("reduce", "reduction"), ("index", "index/gather/scatter"),
                         ("scatter", "index/gather/scatter"), ("gather", "index/gather/scatter"),
                         ("cat", "cat"), ("copy", "copy"), ("softmax", "softmax"), ("layer_norm", "layer_norm"),
                         ("norm", "norm"), ("embedding", "embedding"), ("sort", "sort"), ("fill", "fill"),
                         ("foreach", "foreach (optimizer)"), ("multi_tensor", "foreach (optimizer)"),
                         ("random", "rng"), ("philox", "rng"), ("distribution", "rng"), ("cumsum", "scan"),
                         ("scan", "scan"), ("topk", "topk"), ("arange", "arange")]:
            if key in n:
                return "ATen native (eager)", lab
        return "ATen native (eager)", "other"
    if launch_api.startswith("cuLaunchKernel") and re.fullmatch(r"[A-Za-z_]\w*", base):
        return "Triton (other, non-Inductor)", base
    return "Other", base[:60]


LAUNCH_RE = re.compile(r"^(cudaLaunch|cuLaunch|cudaGraphLaunch|cuGraphLaunch)")
MEM_RE = re.compile(r"^(cudaMemcpy|cudaMemset|cuMemcpy|cuMemset)")
SYNC_RE = re.compile(r"Synchronize")

ops = []  # per GPU op launched in the step
api_stats = collections.defaultdict(lambda: [0, 0.0])
host = collections.defaultdict(float)  # (phase, section) -> host issue ns
aux = collections.defaultdict(float)
launch_api_t = collections.defaultdict(float)
blocked = collections.defaultdict(float)
prev_end = {}
cpu_launch_calls = collections.Counter()
cpu_launch_calls_by_api = collections.Counter()


def section_for(tid, t, ph):
    s = fwd_section(tid, t)
    if s is not None:
        return s
    if ph == "backward":
        b = bwd_section(tid, t)
        return b if b is not None else "(backward, before first mark)"
    if ph == "forward":
        return "(forward glue)"
    return ph


for s, e, tid, corr, nm in api:
    ph, ph_t0 = phase_of(s)
    sec = section_for(tid, s, ph)
    name = re.sub(r"#\d+$", "", sec)
    key = (ph, name)
    dur = e - s
    acts = gpu.get(corr) or []
    g = acts[0] if acts else None
    is_blocking = bool(SYNC_RE.search(nm)) or (g is not None and g["name"] == "memcpy DtoH")
    if g is not None and not is_blocking:
        cpu_launch_calls[(ph, name)] += 1
        cpu_launch_calls_by_api[nm] += 1
    api_stats[nm][0] += 1
    api_stats[nm][1] += dur
    gap = max(0, s - max(prev_end.get(tid, ph_t0), ph_t0))
    prev_end[tid] = e
    host[key] += gap
    if is_blocking:
        blocked[key] += dur
    else:
        host[key] += dur
        if g is not None and (LAUNCH_RE.match(nm) or MEM_RE.match(nm)):
            launch_api_t[key] += dur
        else:
            aux[key] += dur
    for j, g in enumerate(acts):
        fam, sub = family(g["name"], nm)
        if g.get("graph"):
            fam = "[CUDA graph] " + fam
        ops.append(dict(corr=corr, phase=ph, section=name, occ=sec, family=fam, sub=sub, kind=g["kind"],
                        api=nm, api_ns=dur if j == 0 else 0, blocking=is_blocking, gstart=g["start"],
                        gend=g["end"], name=g["name"], tid=tid, graph=g.get("graph", False)))

# ---------------- GPU idle attribution ----------------
ops_by_gpu = sorted(ops, key=lambda o: o["gstart"])
idle = collections.defaultdict(float)
gaps = []
busy_end = None
for o in ops_by_gpu:
    if busy_end is not None and o["gstart"] > busy_end:
        g = o["gstart"] - busy_end
        idle[(o["phase"], o["section"])] += g
        gaps.append(g)
    busy_end = o["gend"] if busy_end is None else max(busy_end, o["gend"])
gpu_t0 = ops_by_gpu[0]["gstart"]
gpu_t1 = max(o["gend"] for o in ops)


def ms(x):
    return round(x / 1e6, 3)


# ---------------- aggregation ----------------
def agg(rows):
    out = dict(gpu_ops=len(rows), kernels=sum(r["kind"] == "kernel" for r in rows),
               memcpy=sum(r["kind"] == "memcpy" for r in rows), memset=sum(r["kind"] == "memset" for r in rows),
               gpu_time_ms=ms(sum(r["gend"] - r["gstart"] for r in rows)),
               launch_api_ms=ms(sum(r["api_ns"] for r in rows if not r["blocking"])))
    fam = collections.Counter(r["family"] for r in rows)
    out["by_family"] = dict(fam.most_common())
    return out


keys = sorted({(o["phase"], o["section"]) for o in ops} | set(host))
by_ps = collections.defaultdict(list)
for o in ops:
    by_ps[(o["phase"], o["section"])].append(o)

sections = []
for k in keys:
    d = agg(by_ps.get(k, []))
    d.update(phase=k[0], section=k[1], cpu_launch_calls=cpu_launch_calls[k], host_issue_ms=ms(host[k]),
             aux_api_ms=ms(aux[k]),
             blocked_in_sync_ms=ms(blocked[k]), gpu_idle_ms=ms(idle[k]))
    sections.append(d)

phase_tot = {}
for ph in sorted({k[0] for k in keys}):
    rows = [o for o in ops if o["phase"] == ph]
    d = agg(rows)
    d.update(cpu_launch_calls=sum(v for k, v in cpu_launch_calls.items() if k[0] == ph),
             host_issue_ms=ms(sum(v for k, v in host.items() if k[0] == ph)),
             aux_api_ms=ms(sum(v for k, v in aux.items() if k[0] == ph)),
             blocked_in_sync_ms=ms(sum(v for k, v in blocked.items() if k[0] == ph)),
             gpu_idle_ms=ms(sum(v for k, v in idle.items() if k[0] == ph)))
    phase_tot[ph] = d

fam_detail = collections.defaultdict(lambda: dict(count=0, gpu_ns=0, api_ns=0, apis=collections.Counter(),
                                                  subs=collections.Counter()))
for o in ops:
    f = fam_detail[o["family"]]
    f["count"] += 1
    f["gpu_ns"] += o["gend"] - o["gstart"]
    if not o["blocking"]:
        f["api_ns"] += o["api_ns"]
    f["apis"][o["api"]] += 1
    f["subs"][o["sub"]] += 1
families = {k: dict(count=v["count"], gpu_time_ms=ms(v["gpu_ns"]), launch_api_ms=ms(v["api_ns"]),
                    launch_api_us_per_op=round(v["api_ns"] / v["count"] / 1e3, 2), launch_apis=dict(v["apis"]),
                    subtypes=dict(v["subs"].most_common(15)))
            for k, v in sorted(fam_detail.items(), key=lambda kv: -kv[1]["count"])}

# forward occurrences (recycles) of the trunk sections
occ = collections.defaultdict(lambda: collections.Counter())
for o in ops:
    if o["phase"] == "forward" and "#" in o["occ"]:
        n, k = o["occ"].rsplit("#", 1)
        occ[n][int(k)] += 1
occurrences = {n: dict(sorted(c.items())) for n, c in occ.items() if len(c) > 1}

top_kernels = collections.Counter()
top_kernel_t = collections.defaultdict(float)
for o in ops:
    nm = o["name"] if len(o["name"]) < 110 else o["name"][:107] + "..."
    top_kernels[(o["family"], nm)] += 1
    top_kernel_t[(o["family"], nm)] += o["gend"] - o["gstart"]

gaps.sort()
run = json.load(open(a.run_json)) if a.run_json else {}
res = dict(
    run=run,
    step_wall_ms_traced=ms(STEP_T1 - STEP_T0),
    gpu_span_ms=ms(gpu_t1 - gpu_t0),
    gpu_busy_ms=ms(gpu_t1 - gpu_t0 - sum(gaps)),
    gpu_idle_ms=ms(sum(gaps)),
    gpu_idle_frac=round(sum(gaps) / (gpu_t1 - gpu_t0), 4),
    idle_gap_count=len(gaps),
    idle_gap_median_us=round(gaps[len(gaps) // 2] / 1e3, 2) if gaps else 0,
    idle_gap_p90_us=round(gaps[int(0.9 * (len(gaps) - 1))] / 1e3, 2) if gaps else 0,
    totals=dict(
        gpu_ops=len(ops),
        kernel_launches=sum(o["kind"] == "kernel" for o in ops),
        kernels_in_cuda_graphs=sum(o.get("graph", False) for o in ops),
        cpu_launch_calls=sum(cpu_launch_calls.values()),
        cpu_launch_calls_by_api=dict(cpu_launch_calls_by_api.most_common()),
        memcpy=sum(o["kind"] == "memcpy" for o in ops),
        memset=sum(o["kind"] == "memset" for o in ops),
        launch_api_ms=ms(sum(launch_api_t.values())),
        kernel_launch_api_ms=ms(sum(o["api_ns"] for o in ops if o["kind"] == "kernel" and not o["blocking"])),
        aux_api_ms=ms(sum(aux.values())),
        host_issue_ms=ms(sum(host.values())),
        blocked_in_sync_ms=ms(sum(blocked.values())),
        launching_threads=len({o["tid"] for o in ops}),
    ),
    phases=phase_tot,
    families=families,
    sections=sections,
    forward_occurrences=occurrences,
    cuda_api=dict(sorted(((k, dict(calls=v[0], total_ms=ms(v[1]), avg_us=round(v[1] / v[0] / 1e3, 2)))
                          for k, v in api_stats.items()), key=lambda kv: -kv[1]["total_ms"])),
    top_kernels_by_count=[dict(family=f, name=n, count=c, gpu_ms=ms(top_kernel_t[(f, n)]))
                          for (f, n), c in top_kernels.most_common(40)],
)
json.dump(res, open(a.out, "w"), indent=1)
t = res["totals"]
print(f"{a.sqlite}: ops={t['gpu_ops']} kernels={t['kernel_launches']} launch_api={t['launch_api_ms']}ms "
      f"host_issue={t['host_issue_ms']}ms gpu_idle={res['gpu_idle_ms']}ms span={res['gpu_span_ms']}ms",
      file=sys.stderr)
