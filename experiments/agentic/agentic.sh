#!/bin/bash
# The coding-agent fine-tune of the 3B pair (experiments/agentic/coding_data.py) on Expanse. From a checkout of the
# tool-sft branch on the login node (~/ExeaLM-tools, a worktree of ~/ExeaLM, so the jobs running from ~/ExeaLM keep
# their code):
#
#     bash experiments/agentic/agentic.sh smoke   # every stage on a few tasks, two GPUs, about 30 minutes
#     bash experiments/agentic/agentic.sh run     # data (two GPUs), then a fine-tune of each 3B (a node of 4 GPUs
#                                                 # each), then each one's evaluation on the held-out tasks
# DATA=<job id>: the data job is already submitted; start the fine-tunes after it (DATA=none: it has finished). STEPS=<n>: train this many steps
# (default: train_one.sh's one pass over the training file). Each fine-tune runs on one GPU, one 4,096-token row a
# micro-step and 16 a step: on four GPUs under DDP even one row a GPU ran out of memory on the 3B (jobs 56200538,
# 56200540, 56200556, 56200558), and one GPU without DDP fits (the smoke job).
#
# Both 3Bs start from their library post-trained checkpoints (ragpost_*_3b_final) and get the same data, steps and
# settings, so the comparison is the architecture's. The teacher's own pass rate on the same held-out tasks is the
# reference.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/expanse/lustre/projects/fli100/abhatia7
A=$P/agentic
TEACHER=$P/hf/Qwen3-30B-A3B-Instruct-2507
PYBIN=$HOME/.conda/envs/exealm/bin
CHAT=$A/chat_mix_v1/train.jsonl.gz
D="python experiments/agentic/coding_data.py"
ENV='module load anaconda3/2021.05/q4munrg > /dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate'
EXP='export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false; '\
'S=/scratch/$USER/job_$SLURM_JOB_ID; mkdir -p $S/w'
mkdir -p logs/expanse results/agentic $A/runs
one() {   # one <name> <time> <dependency or ""> <conda env> <command>: two GPUs of the shared partition (the teacher
          # is split over both, so its cache holds many conversations at once)
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:2 \
    --cpus-per-task=24 --mem=160G -t "$2" ${3:+-d "$3"} -J "exealm-$1" -o "logs/expanse/%x-%j.out" \
    --wrap "$ENV $4; $EXP; $5"
}
node() {  # node <name> <time> <dependency or ""> <command>: a whole node of 4 GPUs, the exealm environment
  sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu -N 1 --ntasks-per-node=1 --gpus=h100:4 \
    --cpus-per-task=32 -t "$2" ${3:+-d "$3"} -J "exealm-$1" -o "logs/expanse/%x-%j.out" \
    --wrap "$ENV exealm; $EXP; $4"
}

case ${1:?"smoke, tasks, run or data2"} in
smoke)
  W=$A/smoke
  j=$(one agentic-smoke 01:00:00 "" vllm "set -e; mkdir -p $W; \
    $D tasks --teacher $TEACHER --tp 2 --n 24 --python_bin $PYBIN --scratch \$S/w --workers 20 --out $W/tasks.jsonl; \
    $D rollout --teacher $TEACHER --tp 2 --tasks $W/tasks.jsonl --split all --max_steps 8 --python_bin $PYBIN \
      --scratch \$S/w --workers 20 --out $W/runs.jsonl; \
    $D sft --runs $W/runs.jsonl --chat $CHAT --chat_ratio 1 --repeat 2 --out $W/sft; \
    conda activate exealm; \
    STEPS=3 BATCH=1 ACCUM=1 GPUS=1 bash experiments/agentic/train_one.sh exealm $W/sft $W/run_exealm; \
    $D eval --ckpt $W/run_exealm --tasks $W/tasks.jsonl --shard 0/1 --all_tasks --max_steps 3 --max_tokens 256 \
      --python_bin $PYBIN --scratch \$S/w --out $W/eval.jsonl; echo smoke passed")
  echo "smoke: $j"
  ;;
tasks)   # the task-writing stage alone on 60 prompts, with its rejects, to check the yield
  W=$A/tasks_check
  j=$(one agentic-tasks 00:40:00 "" vllm "set -e; mkdir -p $W; \
    $D tasks --teacher $TEACHER --tp 2 --n 60 --python_bin $PYBIN --scratch \$S/w --workers 20 --out $W/tasks.jsonl; \
    python -c \"import json; [print(r['kind'], '|', r['reason'], '|', r['tests'][-300:].replace(chr(10), ' / ')) \
      for r in map(json.loads, open('$W/tasks.jsonl.rejects.jsonl'))]\" | head -40")
  echo "tasks check: $j"
  ;;
data2)   # a second batch of tasks (new variations, titles of the first batch excluded) and the teacher's runs on them
  j=$(one agentic-data2 05:00:00 "" vllm "set -e; \
    $D tasks --teacher $TEACHER --tp 2 --variants 16 --var_offset 16 --seed 1 --exclude $A/tasks.jsonl \
      --python_bin $PYBIN --scratch \$S/w --workers 22 --out $A/tasks2.jsonl; \
    $D rollout --teacher $TEACHER --tp 2 --tasks $A/tasks2.jsonl --split all --samples 2 --python_bin $PYBIN \
      --scratch \$S/w --workers 22 --out $A/runs_teacher2.jsonl; \
    cp $A/tasks2.jsonl.report.json results/agentic/tasks2_report.json")
  echo "data2: $j"
  ;;
run)
  j1=${DATA:-}
  [ -n "$j1" ] || j1=$(one agentic-data 06:00:00 "" vllm "set -e; \
    $D tasks --teacher $TEACHER --tp 2 --variants 16 --python_bin $PYBIN --scratch \$S/w --workers 22 \
      --out $A/tasks.jsonl; \
    $D rollout --teacher $TEACHER --tp 2 --tasks $A/tasks.jsonl --split all --samples 2 --python_bin $PYBIN \
      --scratch \$S/w --workers 22 --out $A/runs_teacher.jsonl; \
    $D sft --runs $A/runs_teacher.jsonl --chat $CHAT --chat_ratio 1 --repeat 2 --out $A/sft_v1; \
    cp $A/tasks.jsonl.report.json results/agentic/tasks_report.json; \
    cp $A/runs_teacher.jsonl.report.json results/agentic/teacher_all_report.json; \
    cp $A/sft_v1/report.json results/agentic/sft_v1_report.json; \
    cp $A/sft_v1/teacher_heldout.report.json results/agentic/teacher_heldout_report.json")
  dep="afterok:$j1"
  [ "$j1" = none ] && dep=""                         # DATA=none: the data exists; Slurm forgets finished jobs
  for m in exealm qwen; do
    t=$(sbatch --parsable -A "${SBATCH_ACCOUNT:-fli100}" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 \
      --gpus=h100:1 --cpus-per-task=8 --mem=160G -t 05:00:00 ${dep:+-d "$dep"} -J "exealm-agentic-train-$m" \
      -o "logs/expanse/%x-%j.out" --wrap "$ENV exealm; $EXP; ${STEPS:+STEPS=$STEPS }GPUS=1 BATCH=1 ACCUM=16 \
      bash experiments/agentic/train_one.sh $m $A/sft_v1 $A/runs/agentic_${m}_3b")
    e=$(node agentic-eval-$m 03:00:00 "afterok:$t" \
      "bash experiments/agentic/eval_one.sh $A/runs/agentic_${m}_3b $A/tasks.jsonl $A/eval_${m}_3b.jsonl && \
       cp $A/eval_${m}_3b.jsonl.report.json results/agentic/eval_${m}_3b_report.json")
    echo "$m: training $t, evaluation $e"
  done
  echo "data: $j1"
  ;;
*)
  echo "smoke or run"; exit 1
  ;;
esac
