#!/usr/bin/env bash
# All replay experiments of the paper: convergence for every (model, application), OS switching per model (phone
# usage trace, and the 15-step round-robin stress test),
# and the ablations. Results go to data/replay/.  usage: bash analysis/replay_all.sh [parallel-jobs]
set -euo pipefail
cd "$(dirname "$0")"
J=${1:-12}
export OMP_NUM_THREADS=1
APPS=$(PYTHONPATH=../polaris python3 -c "from workloads import WORKLOADS; print(' '.join(WORKLOADS))")
MODELS=$(PYTHONPATH=../polaris python3 -c "from workloads import MODELS; print(' '.join(MODELS))")
mkdir -p ../data/replay
{
  for m in $MODELS; do for t in $APPS; do
    echo "python3 replay.py --model $m --app $t --decodes 200 --seeds 10 --budget 0.02 --out ../data/replay/${m}_converge_${t}.json"
  done; done
  for m in $MODELS; do
    echo "python3 replay.py --model $m --schedule $(echo $APPS | tr ' ' ',') --slice 15 --rounds 4 --seeds 10 --budget 0.02 --out ../data/replay/${m}_switch.json"
    echo "python3 replay.py --model $m --usage 30 --seeds 10 --budget 0.02 --out ../data/replay/${m}_usage.json"
  done
  for mode in factored random; do
    echo "python3 replay.py --model bloom --app 10 --mode $mode --decodes 200 --seeds 10 --budget 0.02 --out ../data/replay/bloom_ablation_${mode}_10.json"
  done
  echo "python3 replay.py --model bloom --app 10 --agent-kw pairwise=1 --decodes 200 --seeds 10 --budget 0.02 --out ../data/replay/bloom_ablation_pairwise_10.json"
} | xargs -P "$J" -I{} bash -c '{} > /dev/null'
echo "done: $(ls ../data/replay | wc -l) result files"
