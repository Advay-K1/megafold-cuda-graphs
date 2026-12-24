#!/bin/bash
# One GH200 job (ghx4-interactive allows a single queued/running job per user), from the MegaFold repo root:
#   sbatch profiling/run_all.sh
#   1. cg_selftest.py                       CUDA-graph engine correctness on a small Pairformer stack
#   2. baseline profiles (nsys, 1 step)     {eager, compile} x {clean, sections}
#   3. cg-check                             full model, dropout off: eager vs CUDA-graph loss / grads
#   4. CUDA-graph sweep (untraced timing)   granularity: per sublayer, 1/2/4/8 Pairformer blocks per graph,
#                                           plus MSA / template / diffusion / distogram stacks
#   5. nsys profile of the CUDA-graph config with the widest coverage
#   6. torch.compile + CUDA graphs: cg-check, sweep, nsys    (PHASES contains "ccg")
# Run order: 1, 3-5, 6, 2.  PHASES="cg" sbatch ... runs 1,3-5;  PHASES="prof" runs 1-2.
#SBATCH --account=bcjw-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --job-name=mf_prof_cg
#SBATCH --output=profiling/results/logs/%x_%j.out

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load python/miniforge3_pytorch/2.10.0 >/dev/null 2>&1
conda activate base
source ~/venvs/megafold/bin/activate
export TYPECHECK=False
export CXX=g++ CC=gcc   # PrgEnv sets CXX=CC (Cray wrapper), which breaks Inductor's C++ codegen
export TRITON_CACHE_DIR=/tmp/mf_prof_triton_${SLURM_JOB_ID:-local}
export TORCHINDUCTOR_CACHE_DIR=/tmp/mf_prof_inductor_${SLURM_JOB_ID:-local}
RES=profiling/results
# requested: Dynamo/AOT/Inductor debug dumps (output_code.py etc.); compile-time only, no effect on eager runs
export TORCH_COMPILE_DEBUG=1
export TORCH_COMPILE_DEBUG_DIR=$RES/compile_debug
mkdir -p $RES/logs
PHASES=${PHASES:-"prof cg ccg"}

nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
nsys --version

nsys_run() {  # tag, profile_step args...
  local R=$1; shift
  echo "=================== nsys $R ($(date +%T)) ==================="
  TORCH_COMPILE_DEBUG_DIR=$RES/compile_debug/$R nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true -o $RES/$R \
    python profiling/profile_step.py --profile "$@" --out $RES/${R}_run.json > $RES/logs/${R}.log 2>&1
  echo "profile exit=$?"; grep -E "step |FAILED|Error|error" $RES/logs/${R}.log | tail -12
  [ -f $RES/$R.nsys-rep ] || return
  nsys export --type sqlite --force-overwrite true -o $RES/$R.sqlite $RES/$R.nsys-rep >/dev/null
  python profiling/analyze_step.py $RES/$R.sqlite --run-json $RES/${R}_run.json --out $RES/${R}_analysis.json
}

echo "=================== selftest ($(date +%T)) ==================="
python profiling/cg_selftest.py > $RES/logs/cg_selftest.log 2>&1; echo "selftest exit=$?"
grep -E "PASS|FAIL|SELFTEST|Error" $RES/logs/cg_selftest.log

if [[ " $PHASES " == *" cg "* ]]; then
  REST="msa,template,diffusion,distogram"
  echo "=================== cg-check ($(date +%T)) ==================="
  python profiling/profile_step.py --mode eager --cg-pf-k 1 --cg-stacks $REST --cg-check \
    --out $RES/cg_check.json > $RES/logs/cg_check.log 2>&1; echo "cg-check exit=$?"
  grep -E "\[check\]|FAILED|Error" $RES/logs/cg_check.log | tail
  for CFG in "base|" "pf_sub|--cg-stacks pairformer" "pf_k1|--cg-pf-k 1" "pf_k2|--cg-pf-k 2" \
             "pf_k4|--cg-pf-k 4" "pf_k8|--cg-pf-k 8" "pf_k1_rest|--cg-pf-k 1 --cg-stacks $REST" \
             "all_sub|--cg-stacks pairformer,$REST"; do
    NAME=${CFG%%|*}; FLAGS=${CFG#*|}
    echo "=================== sweep $NAME ($(date +%T)) ==================="
    python profiling/profile_step.py --mode eager $FLAGS --warmup 2 --timed 5 \
      --out $RES/cg_${NAME}.json > $RES/logs/cg_${NAME}.log 2>&1; echo "exit=$?"
    grep -E "step |FAILED|Error|OutOfMemory" $RES/logs/cg_${NAME}.log | tail -9
  done
  nsys_run cg_pf_k1_rest_sections --mode eager --sections --cg-pf-k 1 --cg-stacks $REST
fi

# torch.compile + selective CUDA graphs (graphed regions are compiler-disabled; the rest is Inductor-compiled)
if [[ " $PHASES " == *" ccg "* ]]; then
  REST="msa,template,diffusion,distogram"
  echo "=================== compile cg-check ($(date +%T)) ==================="
  TORCH_COMPILE_DEBUG_DIR=$RES/compile_debug/ccg_check python profiling/profile_step.py --mode compile \
    --cg-pf-k 1 --cg-stacks $REST --cg-check --out $RES/ccg_check.json > $RES/logs/ccg_check.log 2>&1
  echo "ccg-check exit=$?"; grep -E "\[check\]|FAILED|Error" $RES/logs/ccg_check.log | tail
  for CFG in "base|" "pf_k1|--cg-pf-k 1" "pf_k4|--cg-pf-k 4" "pf_k1_rest|--cg-pf-k 1 --cg-stacks $REST" \
             "all_sub|--cg-stacks pairformer,$REST"; do
    NAME=${CFG%%|*}; FLAGS=${CFG#*|}
    echo "=================== compile sweep $NAME ($(date +%T)) ==================="
    TORCH_COMPILE_DEBUG_DIR=$RES/compile_debug/ccg_$NAME python profiling/profile_step.py --mode compile $FLAGS \
      --warmup 2 --timed 5 --out $RES/ccg_${NAME}.json > $RES/logs/ccg_${NAME}.log 2>&1; echo "exit=$?"
    grep -E "step |FAILED|Error|OutOfMemory" $RES/logs/ccg_${NAME}.log | tail -9
  done
  nsys_run ccg_pf_k1_rest_sections --mode compile --sections --cg-pf-k 1 --cg-stacks $REST
fi
if [[ " $PHASES " == *" prof "* ]]; then
  nsys_run eager_sections --mode eager --sections
  nsys_run eager_clean --mode eager
  nsys_run compile_clean --mode compile
  nsys_run compile_sections --mode compile --sections
fi

echo "done $(date)"
