#!/bin/bash
# Build real-protein batches (MegaFold's imports need a GPU/Triton driver). sbatch profiling/build_real.sh
#SBATCH --account=bcjw-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --job-name=mf_build_real
#SBATCH --output=profiling/results/logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load python/miniforge3_pytorch/2.10.0 >/dev/null 2>&1
conda activate base
source ~/venvs/megafold/bin/activate
export TYPECHECK=False
IDS=${IDS:-7zh0-assembly1,7y8u-assembly1,7xxb-assembly1}
python profiling/real_data.py --ids $IDS --out profiling/real_batches --scan-templates ${SCAN:-300}
echo "build exit=$?"
