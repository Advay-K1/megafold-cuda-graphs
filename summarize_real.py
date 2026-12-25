"""Summarise the real-protein runs (profiling/results/real) into one JSON + a printed overview.

Usage: python3 profiling/summarize_real.py [--res profiling/results/real] [--out .../summary.json]
Needs no GPU / torch: it only reads the timing JSONs (profile_step.py) and *_sections_analysis.json (analyze_step.py).
"""
import argparse, collections, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--res", default=os.path.join(os.path.dirname(__file__), "results", "real"))
ap.add_argument("--out", default=None)
args = ap.parse_args()
R = args.res

PROTEINS = ["7zh0-assembly1", "7y8u-assembly1", "7xxb-assembly1"]
CONFIGS = {  # tag prefix -> description
    "base": "torch.compile",
    "cg": "compile + CG (PF k=1 + msa,template,diffusion,distogram)",
    "cgnomsa": "compile + CG (PF k=1 + template,diffusion,distogram)",
    "cgES": "compile + CG full, expandable_segments allocator",
}
GROUPS = [  # report group -> predicate on section name
    ("Token transformer", lambda s: s == "diffusion_module.token_transformer"),
    ("Pairformer", lambda s: s == "pairformer"),
    ("Atom encoder", lambda s: s == "diffusion_module.atom_encoder"),
    ("Atom decoder", lambda s: s == "diffusion_module.atom_decoder"),
    ("EDM (noise, align, atom perm.)", lambda s: s == "edm"),
    ("MSA module", lambda s: s == "msa_module"),
    ("Diffusion cond. + glue", lambda s: s.startswith("diffusion_module")),
    ("Confidence head", lambda s: s == "confidence_head"),
    ("Template embedder", lambda s: s == "template_embedder"),
    ("Loss", lambda s: s == "loss"),
    ("Optimizer + clip", lambda s: s in ("optimizer", "clip_grad")),
    ("Embedders / other", lambda s: True),
]
FAM = {"ATen native (eager)": "aten", "cuBLAS / cuBLASLt GEMM": "cublas", "MegaFold Triton": "megafold",
       "Inductor Triton": "inductor"}


def group_of(sec):
    for g, f in GROUPS:
        if f(sec):
            return g


def load(p):
    p = os.path.join(R, p)
    return json.load(open(p)) if os.path.exists(p) else None


def sections_table(an):
    rows = collections.OrderedDict((g, collections.Counter()) for g, _ in GROUPS)
    for s in an["sections"]:
        r = rows[group_of(s["section"])]
        for fam, n in s["by_family"].items():
            if fam in ("memcpy", "memset"):
                continue
            if fam.startswith("[CUDA graph] "):
                fam = fam[len("[CUDA graph] "):]
                r["in_graph"] += n
            r[FAM.get(fam, "other")] += n
            r["kernels"] += n
        r["gpu_ms"] += s["gpu_time_ms"]
        r["launch_api_ms"] += s["launch_api_ms"]
        r["host_issue_ms"] += s["host_issue_ms"]
        r["cpu_launch_calls"] += s["cpu_launch_calls"]
        r["gpu_idle_ms"] += s.get("gpu_idle_ms", 0)
    return {g: {k: round(v, 1) for k, v in c.items()} for g, c in rows.items()}


def families(an):
    out = {}
    for fam, d in an["families"].items():
        out[fam] = {k: d.get(k) for k in ("count", "gpu_time_ms", "launch_api_ms", "launch_api_us_per_op")}
    return out


summary = {}
for P in PROTEINS:
    S = summary[P] = {}
    for c in CONFIGS:
        t, an = load(f"{c}_{P}.json"), load(f"{c}_{P}_sections_analysis.json")
        if not t and not an:
            continue
        e = S[c] = {}
        if t:
            e.update(step_ms_mean=t["untraced_step_ms_mean"], step_ms_min=t["untraced_step_ms_min"],
                     step_ms_all=t["step_ms_all"], peak_mem_gib=t["peak_mem_gib"],
                     max_reserved_gib=t.get("max_reserved_gib"), first_step_s=t["first_step_s"],
                     cg_stats=t.get("cg_stats"), example=t.get("example"), msa_depth=t["msa_depth"],
                     num_atoms=t["num_atoms"], num_templates=t["num_templates"])
        if an:
            tot = an["totals"]
            e["trace"] = dict(step_wall_ms=an["step_wall_ms_traced"], gpu_busy_ms=an["gpu_busy_ms"],
                              gpu_idle_ms=an["gpu_idle_ms"], kernels=tot["kernel_launches"],
                              kernels_in_graphs=tot["kernels_in_cuda_graphs"],
                              cpu_launch_calls=tot["cpu_launch_calls"], launch_api_ms=tot["launch_api_ms"],
                              host_issue_ms=tot["host_issue_ms"], blocked_in_sync_ms=tot["blocked_in_sync_ms"],
                              graph_launches=tot["cpu_launch_calls_by_api"].get("cudaGraphLaunch", 0),
                              memcpy=tot["memcpy"], memset=tot["memset"])
            e["families"] = families(an)
            e["sections"] = sections_table(an)
    for k in ("check", "checknomsa"):
        ck = load(f"{k}_{P}.json")
        if ck:
            S[k] = {kk: {"loss_a": ck[kk]["loss_a"], "loss_b": ck[kk]["loss_b"], "grad_rel": ck[kk]["global_rel"],
                         "missing": len(ck[kk]["missing"])}
                    for kk in ("noise_floor", "capture_step", "replay_step")}

out = args.out or os.path.join(R, "summary.json")
json.dump(summary, open(out, "w"), indent=1)

for P, S in summary.items():
    print(f"== {P}")
    b = S.get("base", {}).get("step_ms_mean")
    for c, e in S.items():
        if c not in CONFIGS:
            continue
        sp = f"{b / e['step_ms_mean']:.2f}x" if b and e.get("step_ms_mean") else ""
        tr = e.get("trace", {})
        print(f"  {c:8s} step {e.get('step_ms_mean', float('nan')):8.0f} ms (min {e.get('step_ms_min', float('nan')):.0f}) {sp:6s}"
              f" peak {e.get('peak_mem_gib', float('nan')):5.1f} GiB | trace: kernels {tr.get('kernels')}"
              f" cpu_launch {tr.get('cpu_launch_calls')} graphs {tr.get('graph_launches')}"
              f" idle {tr.get('gpu_idle_ms')} busy {tr.get('gpu_busy_ms')}")
print("wrote", out)
