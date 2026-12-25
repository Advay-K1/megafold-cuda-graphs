# MegaFold: kernel-launch profiling and selective CUDA graphs (GH200)

Tools and results for profiling one MegaFold training step (batch size 1, 384 tokens, single NVIDIA GH200).
The tools count kernel launches by type and model section and measure CPU launch overhead and GPU idle time.
They also cut launch overhead by capturing MegaFold's activation-checkpointed layers as CUDA graphs, at
granularities from one checkpointed sublayer up to 8 Pairformer blocks per graph.

**Result:** with `torch.compile`, a training step takes 9.95 s. With CUDA graphs applied per Pairformer block and per
checkpointed sublayer of the MSA, template and diffusion stacks, it takes 5.23–5.27 s (1.9× faster). GPU idle time
drops from 63% to 11% of the step, and gradients match the baseline within run-to-run noise.
The full write-up is in [`report/megafold_compile_cuda_graphs.tex`](report/megafold_compile_cuda_graphs.tex).

## Layout

This directory is meant to sit at `profiling/` inside a checkout of
[MegaFold](https://github.com/Supercomputing-System-AI-Lab/MegaFold). The scripts import `megafold` from the parent
directory and use `configs/megafold_1x1.yaml`. MegaFold's own source is not modified; all changes are runtime patches.

| File | Purpose |
|---|---|
| `profile_step.py` | One-step training harness (eager or `torch.compile`), NVTX phase/section markers, CUDA-graph installation, full-model correctness check (`--cg-check`) |
| `analyze_step.py` | Analyses an Nsight Systems SQLite export: kernel families, per-phase and per-section launches, launch API time, host issue time, GPU idle |
| `cuda_graphs.py` | Graphed activation checkpointing: per unit, a forward graph plus a recompute+backward graph, with dropout-consistent RNG and a shared memory pool |
| `cg_selftest.py` | Correctness self-test on a small Pairformer stack (graphed vs eager, multiple calls per step, dropout masks) |
| `run_all.sh` | Slurm job (NCSA DeltaAI): self-test, eager and compile CUDA-graph sweeps, Nsight profiles. Select parts with `PHASES="prof cg ccg"` |
| `real_data.py`, `build_real.sh` | Build real 384-token batches from MegaFold's PDB sample dataset (real MSAs; rejects dummy MSAs; loads `omnifold`-pickled caches) |
| `run_real.sh`, `run_real2.sh` | Slurm jobs for the real-protein runs: compile baseline vs compile + CUDA graphs (Full and No-MSA configs) |
| `summarize_real.py` | Collects the real-protein results into `results/real/summary.json` |
| `report/` | LaTeX reports: `megafold_compile_cg_short` (synthetic input), `megafold_real_data_cg` (real proteins) |
| `results/` | Per-run `*_run.json` (timings, memory), `*_analysis.json` (profile analysis), `.nsys-rep` traces, CUDA-graph sweep JSONs (`cg_*` eager, `ccg_*` compile), logs, `TORCH_COMPILE_DEBUG` dumps |

SQLite exports (`*.sqlite`) and the real batches (`real_batches/`, ~2 GB) are not committed. Regenerate them with
`nsys export --type sqlite -o results/<run>.sqlite results/<run>.nsys-rep`.

## Running

```bash
# from the MegaFold repo root, on a GH200 node
sbatch profiling/run_all.sh                     # everything
PHASES="ccg" sbatch --export=ALL,PHASES="ccg" profiling/run_all.sh   # compile + CUDA graphs only
python profiling/profile_step.py --mode compile --cg-pf-k 1 --cg-stacks msa,template,diffusion,distogram \
    --warmup 2 --timed 5 --out profiling/results/my_run.json
```

`--cg-pf-k K` graphs K Pairformer blocks per graph. `--cg-stacks` graphs every checkpointed sublayer of the listed
stacks (`pairformer, msa, template, diffusion, distogram`).

### Real proteins

Download MegaFold's README sample dataset (val mmCIFs, MSA/template caches, `val_inputs`, CCD), then:

```bash
sbatch profiling/build_real.sh     # writes profiling/real_batches/<id>.pt (needs a GPU node: MegaFold imports Triton)
sbatch profiling/run_real.sh       # baseline + Full CG config
sbatch profiling/run_real2.sh      # No-MSA CG config, expandable_segments retry
python3 profiling/summarize_real.py
python profiling/profile_step.py --mode compile --batch-file profiling/real_batches/7y8u-assembly1.pt ...
```
