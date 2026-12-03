#!/bin/bash
# The coding-agent fine-tune of the 3B pair (experiments/agentic/coding_data.py) on Expanse. From a checkout of the
# tool-sft branch on the login node (~/ExeaLM-tools, a worktree of ~/ExeaLM, so the jobs running from ~/ExeaLM keep
# their code):
#
#     bash experiments/agentic/agentic.sh smoke   # every stage on a few tasks, two GPUs, about 30 minutes
#     bash experiments/agentic/agentic.sh run     # data (two GPUs), then a fine-tune of each 3B (a node of 4 GPUs
#                                                 # each), then each one's evaluation on the held-out tasks
# DATA=<job id>: the data job is already submitted; start the fine-tunes after it (DATA=none: it has finished). STEPS=<n>: train this many steps
# (default: train_one.sh's one pass over the training file). Each fine-tune runs on a node of 4 GPUs, one row of
# 2,048 tokens a GPU, ZeRO-1, 4 accumulated: 16 rows a step. Rows of 4,096 ran out of memory on 4 GPUs (jobs
# 56200538, 56200540, 56200556, 56200558); the Qwen3.5-style 3B ran out at 3,072 on one GPU and on four (56200669,
# 56200681: its activations, not the optimizer), so both get rows of 2,048 (78% of coding conversations whole; the
# rest are cut at the end).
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

case ${1:?"smoke, tasks, run, data2 or v2"} in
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
v2)   # both batches, a real test step added to runs that never tested, fewer chat rows; both 3Bs, two passes;
      # evaluation on both batches' held-out tasks. DATA2=<the data2 job> waits for it (none: it has finished).
  dep=${DATA2:+afterok:$DATA2}
  [ "${DATA2:-}" = none ] && dep=""
  PREP="cat $A/tasks.jsonl $A/tasks2.jsonl > $A/tasks_all.jsonl && \
    $D sft --runs $A/runs_teacher.jsonl,$A/runs_teacher2.jsonl --tasks $A/tasks.jsonl,$A/tasks2.jsonl \
      --chat $CHAT --chat_ratio 0.3 --repeat 2 --python_bin $PYBIN --scratch \$S/w --workers 28 --out $A/sft_v2 && \
    cp $A/sft_v2/report.json results/agentic/sft_v2_report.json"
  for m in exealm qwen; do
    t=$(node agentic2-train-$m 04:00:00 "$dep" "set -e; [ -f $A/sft_v2/train.jsonl.gz ] || { $PREP; }; \
      MAXLEN=2048 GPUS=4 BATCH=4 ACCUM=4 PASSES=${PASSES:-2} \
      bash experiments/agentic/train_one.sh $m $A/sft_v2 $A/runs/agentic2_${m}_3b")
    e=$(node agentic2-eval-$m 03:00:00 "afterok:$t" \
      "bash experiments/agentic/eval_one.sh $A/runs/agentic2_${m}_3b $A/tasks_all.jsonl $A/eval2_${m}_3b.jsonl && \
       cp $A/eval2_${m}_3b.jsonl.report.json results/agentic/eval2_${m}_3b_report.json")
    echo "$m: training $t, evaluation $e"
    if [ "$m" = exealm ]; then dep="afterok:$t"; fi   # the second waits for the first's data (one writer)
  done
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
    t=$(node agentic-train-$m 04:00:00 "$dep" "${STEPS:+STEPS=$STEPS }MAXLEN=${MAXLEN:-2048} GPUS=4 BATCH=4 ACCUM=4 \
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
