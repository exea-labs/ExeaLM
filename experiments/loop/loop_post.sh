#!/bin/bash
# Looped layers in library post-training (results/expanse/README.md, section 34). Three runs from the same 0.5B ExeaLM
# (runs/exealm_500m_4.1x_s0), each the library v2 post-training of section 28 (3,000 steps, streams, lr 3e-4), with
# only the looping changed:
#   ragpost_exealm_500m_v2_ctrl       no loop: the control, rerun with this code
#   ragpost_exealm_500m_v2_loopblock  layers 9-13 (four attention layers and the TONN layer) twice (block_500m.json)
#   ragpost_exealm_500m_v2_looptonn   the TONN layer (11) and its MLP three times (tonn_500m.json)
# Each extra pass enters through a gate that starts at 0 (ModelConfig.loops), so the looped runs start as the control.
# Then the library's held-out questions (score.py, first 4,000, as section 28) and the questions written by people
# with the general search and with QASPER's paper-first search (indep_build.py on the texts of sections 31 and 33).
#     bash experiments/loop/loop_post.sh          (from the repo root on the login node)
set -euo pipefail
source experiments/expanse/env.sh
export SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-fli100}
E=/expanse/lustre/projects/fli100/abhatia7/external
INIT=$PWD/runs/exealm_500m_4.1x_s0/model.pt
COMMON="--search 0 --init $INIT --data data/mix_library_rag_v2.json --val data/mix_pretrain_val.json --seq 512 \
--stream 4 --stream_from 0 --stream_mix 0.5 --batch 8 --accum 4 --steps 3000 --warmup 300 --lr 3e-4 --seed 0 \
--eval_every 200 --eval_batches 8"
submit() {          # submit <run> <extra args>
  RUN=$1 ARGS="$COMMON $2" SAVE_MIN=0 SBATCH_JOB_NAME=exealm-$1 SBATCH_TIMELIMIT=04:00:00 \
    SBATCH_PARTITION=nairr-gpu-shared SBATCH_GPUS=h100:1 SBATCH_EXTRA="--ntasks-per-node=1" \
    sbatch --parsable -N 1 --ntasks-per-node=1 experiments/expanse/train.sb
}
RUNS=""
DEPS=""
for v in ctrl loopblock looptonn; do
  case $v in
    ctrl) extra="" ;;
    loopblock) extra="--config experiments/loop/block_500m.json" ;;
    looptonn) extra="--config experiments/loop/tonn_500m.json" ;;
  esac
  j=$(submit "ragpost_exealm_500m_v2_$v" "$extra")
  echo "ragpost_exealm_500m_v2_$v: $j"
  RUNS="$RUNS runs/ragpost_exealm_500m_v2_$v"
  DEPS="$DEPS:$j"
done
S=$(sbatch --parsable -A "$SBATCH_ACCOUNT" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
  --cpus-per-task=8 --mem=120G -t 05:00:00 -d "afterok$DEPS" -J exealm-loop-score -o "logs/expanse/%x-%j.out" \
  --wrap "source experiments/expanse/env.sh; export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1; \
  for r in $RUNS; do test -f \$r/model.pt || { echo \"\$r has no model.pt\"; exit 1; }; done; \
  python experiments/library/score.py --library data/library_v2/v2 $RUNS --conditions none,pasted,bm25 --limit 4000 \
    --out results/expanse/library_rag_loop.jsonl && \
  python experiments/external/indep_build.py --library x --texts $E/indep_general.jsonl --ckpts $RUNS \
    --out $E/indep_general_loop.jsonl && \
  python experiments/external/indep_build.py --library x --texts $E/indep_qasper_lib2xp.jsonl --ckpts $RUNS \
    --out $E/indep_qasper_lib2xp_loop.jsonl")
echo "scoring: $S"
