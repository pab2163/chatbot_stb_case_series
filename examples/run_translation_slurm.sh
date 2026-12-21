#!/bin/bash
# Example SLURM job for step 3 (translation). Fill in every <...> placeholder
# for your own cluster before submitting, then run from the repo root:
#     sbatch examples/run_translation_slurm.sh
#SBATCH --job-name=translation
#SBATCH --output=translation_%j.out
#SBATCH --error=translation_%j.err
#SBATCH --partition=<insert GPU partition name here>
#SBATCH --gres=gpu:<insert GPU type here, e.g. L40S>:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mail-user=<insert email here>
#SBATCH --mail-type=BEGIN,END,FAIL
# Optional: exclude specific nodes known to misbehave on your cluster.
# #SBATCH --exclude=<insert node names here>

# Fail loudly on any error, including inside the pipe to `tee` below, rather
# than silently continuing (e.g. if the python command itself errors but
# `tee` still exits 0).
set -eo pipefail

# In addition to the #SBATCH --output/--error files above (which only get a
# fixed, predictable name once you know $SLURM_JOB_ID), also tee everything
# to a second log file with the job id baked into the name -- handy for
# `tail -f` on a run you already know the id of, or for keeping a log per
# run without digging through the %j-templated SLURM files.
LIVE_LOG="translation_summary_${SLURM_JOB_ID}.log"

echo "================================================================"
echo "Job name       : $SLURM_JOB_NAME"
echo "Job ID         : $SLURM_JOB_ID"
echo "Node           : $SLURMD_NODENAME"
echo "Started        : $(date)"
echo "Working dir    : $(pwd)"
echo "Log file (live): $LIVE_LOG"
echo "================================================================"
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv || true
echo "================================================================"

# Python interpreter from the environment where requirements.txt (plus the
# translation extras) is installed.
PYTHON="<insert path to python here, e.g. /path/to/conda/envs/chatbot_env/bin/python>"

CMD=(
    "$PYTHON" scripts/03_translate_batch.py \
    --config config.yaml \
    --conversation-col conversation_id --text-col content --order-col order_timestamp_unix \
    --role-col role \
    --model-dir "<insert model cache directory here>" --device cuda \
    --skip-existing \
    --platform-col platform \
    --failure-log translation_batch_failures.log
)

echo "Running command:"
printf '%q ' "${CMD[@]}"
echo
echo "================================================================"

# 2>&1 folds stderr into the same stream as stdout so both land in the
# SLURM .out file (not split across .out/.err) and in the tee'd live log.
# errexit is switched off just for this line so a failing run still reaches
# the footer below; the script still exits with the Python command's code.
set +e
"${CMD[@]}" 2>&1 | tee -a "$LIVE_LOG"
EXIT_CODE=${PIPESTATUS[0]}
set -e

echo "================================================================"
echo "Finished       : $(date)"
echo "Exit code      : $EXIT_CODE"
echo "================================================================"

exit "$EXIT_CODE"
