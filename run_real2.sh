#!/bin/bash
# torch.compile baseline vs torch.compile + selective CUDA graphs on REAL proteins from MegaFold's PDB sample
# dataset (batches built by profiling/real_data.py). From the MegaFold repo root:
#   sbatch profiling/run_real.sh
# Second pass (after run_real.sh): the full CG config OOMed on the deep-MSA proteins 7zh0/7xxb.
# Per protein: compile cg-check (dropout off), untraced timing (base, CG), nsys profile with sections (base, CG).
#SBATCH --account=bcjw-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:15:00
#SBATCH --job-name=mf_real2
#SBATCH --output=profiling/results/logs/%x_%j.out

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load python/miniforge3_pytorch/2.10.0 >/dev/null 2>&1
conda activate base
source ~/venvs/megafold/bin/activate
export TYPECHECK=False
export CXX=g++ CC=gcc   # PrgEnv sets CXX=CC (Cray wrapper), which breaks Inductor's C++ codegen
export TRITON_CACHE_DIR=/tmp/mf_real_triton_${SLURM_JOB_ID:-local}
export TORCHINDUCTOR_CACHE_DIR=/tmp/mf_real_inductor_${SLURM_JOB_ID:-local}
export TORCH_COMPILE_DEBUG=1
RES=profiling/results/real
BATCHES=profiling/real_batches
mkdir -p $RES/logs
PROTEINS=${PROTEINS:-7zh0-assembly1 7xxb-assembly1 7y8u-assembly1}
CG="--cg-pf-k 1 --cg-stacks msa,template,diffusion,distogram"   # main config of the synthetic study (186 units)
CGN="--cg-pf-k 1 --cg-stacks template,diffusion,distogram"       # same minus the MSA stack (deep real MSAs OOM with it)

nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
echo "proteins: $PROTEINS"

nsys_run() {  # tag, profile_step args...
  local R=$1; shift
  echo "=================== nsys $R ($(date +%T)) ==================="
  TORCH_COMPILE_DEBUG_DIR=$RES/compile_debug/$R nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
    -o $RES/$R python profiling/profile_step.py --profile "$@" --out $RES/${R}_run.json > $RES/logs/${R}.log 2>&1
  echo "profile exit=$?"; grep -E "\[input\]|step |FAILED|Error|OutOfMemory" $RES/logs/${R}.log | tail -8
  [ -f $RES/$R.nsys-rep ] || return
  nsys export --type sqlite --force-overwrite true -o $RES/$R.sqlite $RES/$R.nsys-rep >/dev/null
  python profiling/analyze_step.py $RES/$R.sqlite --run-json $RES/${R}_run.json --out $RES/${R}_analysis.json
}

timed_run() {  # tag, profile_step args...
  local R=$1; shift
  echo "=================== timing $R ($(date +%T)) ==================="
  TORCH_COMPILE_DEBUG_DIR=$RES/compile_debug/$R python profiling/profile_step.py "$@" --warmup 2 --timed 5 \
    --out $RES/${R}.json > $RES/logs/${R}.log 2>&1
  echo "exit=$?"; grep -E "\[input\]|\[cg\]|step |FAILED|Error|OutOfMemory" $RES/logs/${R}.log | tail -10
}

for P in $PROTEINS; do
  B="--mode compile --batch-file $BATCHES/$P.pt"
  echo "#################### $P ($(date +%T)) ####################"
  TORCH_COMPILE_DEBUG_DIR=$RES/compile_debug/checknomsa_$P python profiling/profile_step.py $B $CGN --cg-check \
    --out $RES/checknomsa_$P.json > $RES/logs/checknomsa_$P.log 2>&1
  echo "check exit=$?"; grep -E "\[input\]|\[check\]|FAILED|Error|OutOfMemory" $RES/logs/checknomsa_$P.log | tail
  timed_run cgnomsa_$P $B $CGN
  [ "$P" = 7y8u-assembly1 ] && continue
  nsys_run cgnomsa_${P}_sections $B --sections $CGN
  PYTORCH_ALLOC_CONF=expandable_segments:True timed_run cgES_$P $B $CG
done
echo "done $(date)"
