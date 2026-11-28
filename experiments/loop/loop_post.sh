#!/bin/bash
# Looped layers in library post-training (results/expanse/README.md, section 34). Runs from the same 0.5B ExeaLM
# (runs/exealm_500m_4.1x_s0), each the library v2 post-training of section 28 (3,000 steps, streams, lr 3e-4), with
# only the looping changed:
#   ragpost_exealm_500m_v2_ctrl       no loop: the control, rerun with this code
#   ragpost_exealm_500m_v2_loopblock  layers 9-13 (four attention layers and the TONN layer) twice (block_500m.json)
#   ragpost_exealm_500m_v2_looptonn   the TONN layer (11) and its MLP three times (tonn_500m.json)
# Each extra pass enters through a gate that starts at 0 (ModelConfig.loops), so the looped runs start as the control.
# Then the library's held-out questions (score.py, first 4,000, as section 28) and the questions written by people
# with the general search and with QASPER's paper-first search (indep_build.py on the texts of sections 31 and 33).
#
# "more": the checks the first three asked for. The middle block twice won on every set, but at equal steps, with one
# seed, and it trains 19% slower (34.0k against 41.8k tokens/s). So:
#   ragpost_exealm_500m_v2_ctrl3700      the control for 3,700 steps: the same GPU time as the looped run's 3,000
#   ragpost_exealm_500m_v2_ctrl_s1       the control, seed 1 (another data order)
#   ragpost_exealm_500m_v2_loopblock_s1  the middle block twice, seed 1
# scored the same way into *_loop2 files, which indep_summary.py merges with the first ones by item.
#
#     bash experiments/loop/loop_post.sh [first|more]          (from the repo root on the login node)
set -euo pipefail
source experiments/expanse/env.sh
export SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-fli100}
E=/expanse/lustre/projects/fli100/abhatia7/external
INIT=$PWD/runs/exealm_500m_4.1x_s0/model.pt
BLOCK="--config experiments/loop/block_500m.json"
COMMON="--search 0 --init $INIT --data data/mix_library_rag_v2.json --val data/mix_pretrain_val.json --seq 512 \
--stream 4 --stream_from 0 --stream_mix 0.5 --batch 8 --accum 4 --steps 3000 --warmup 300 --lr 3e-4 --seed 0 \
--eval_every 200 --eval_batches 8"
case ${1:-first} in
first)
  TAG=loop; SCORE_T=05:00:00; MARGIN=45
  set -- "ctrl||04:00:00" "loopblock|$BLOCK|04:00:00" "looptonn|--config experiments/loop/tonn_500m.json|04:00:00" ;;
more)   # tight limits, since the balance check counts them: training took 79 minutes for the control's 3,000 steps
        # and 97 for the middle block's, and a 0.5B run saves and copies back in well under the 20 minutes kept
  TAG=loop2; SCORE_T=02:00:00; MARGIN=20
  set -- "ctrl3700|--steps 3700|02:15:00" "ctrl_s1|--seed 1|02:00:00" "loopblock_s1|$BLOCK --seed 1|02:15:00" ;;
*) echo "usage: $0 [first|more]"; exit 1 ;;
esac
submit() {          # submit <run> <extra args> <time limit>; later flags override COMMON's
  RUN=$1 ARGS="$COMMON $2" SAVE_MIN=0 MARGIN_MIN=$MARGIN SBATCH_JOB_NAME=exealm-$1 SBATCH_TIMELIMIT=$3 \
    SBATCH_PARTITION=nairr-gpu-shared SBATCH_GPUS=h100:1 SBATCH_EXTRA="--ntasks-per-node=1" \
    sbatch --parsable -N 1 --ntasks-per-node=1 experiments/expanse/train.sb
}
RUNS=""
DEPS=""
for spec in "$@"; do
  IFS="|" read -r v extra t <<< "$spec"
  j=$(submit "ragpost_exealm_500m_v2_$v" "$extra" "$t")
  echo "ragpost_exealm_500m_v2_$v: $j"
  RUNS="$RUNS runs/ragpost_exealm_500m_v2_$v"
  DEPS="$DEPS:$j"
done
S=$(sbatch --parsable -A "$SBATCH_ACCOUNT" -p nairr-gpu-shared -N 1 --ntasks-per-node=1 --gpus=h100:1 \
  --cpus-per-task=8 --mem=120G -t $SCORE_T -d "afterok$DEPS" -J exealm-$TAG-score -o "logs/expanse/%x-%j.out" \
  --wrap "source experiments/expanse/env.sh; export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1; \
  for r in $RUNS; do test -f \$r/model.pt || { echo \"\$r has no model.pt\"; exit 1; }; done; \
  python experiments/library/score.py --library data/library_v2/v2 $RUNS --conditions none,pasted,bm25 --limit 4000 \
    --out results/expanse/library_rag_$TAG.jsonl && \
  python experiments/external/indep_build.py --library x --texts $E/indep_general.jsonl --ckpts $RUNS \
    --out $E/indep_general_$TAG.jsonl && \
  python experiments/external/indep_build.py --library x --texts $E/indep_qasper_lib2xp.jsonl --ckpts $RUNS \
    --out $E/indep_qasper_lib2xp_$TAG.jsonl")
echo "scoring: $S"
