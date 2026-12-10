#!/bin/sh
# Generation phase of the judged evaluation (answers are saved to results/<config>/responses.json;
# judge_pending.py scores them in parallel on the judge model's separate quota).
# Paced for the Groq free tier (8K tokens/min, 200K tokens/day per model). Configs whose answers
# already exist are skipped, so the script can be re-run after an interruption; it stops as soon
# as a config comes back with errors (typically the generator's daily token quota running out).
set -u
cd /work/evaluation
run() {  # $1 = experiment prefix, $2 = result folder, rest = extra args
  if [ -f "results/$2/responses.json" ] &&      [ "$(python -c "import json;print(json.load(open('results/$2/summary.json'))['n_errors'])" 2>/dev/null)" = 0 ]; then
    echo "skip $2 (answers saved)"; return
  fi
  prefix=$1; shift; name=$1; shift
  python -u experiments.py --only "$prefix" --no-judge --workers 1 --pace 25 "$@"
  errs=$(python -c "import json;print(json.load(open('results/$name/summary.json'))['n_errors'])" 2>/dev/null || echo 99)
  if [ "$errs" -gt 0 ]; then echo "STOP: $name had $errs failed queries (provider quota?)"; exit 1; fi
}
run B B_baseline
run I I_hybrid_judged  --suffix _judged --ids @subset_experiments.txt
run A A_c256_judged    --suffix _judged --ids @subset_experiments.txt
run G G_k10_judged     --suffix _judged --ids @subset_experiments.txt
echo "generation phase done"
