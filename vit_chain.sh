#!/usr/bin/env bash
# The whole Transformer line of report/tmlr_plan.md (section 7), one GPU command at a time.
#
#     bash vit_chain.sh
#
# Every step goes through gpu_run.py (one GPU job on the machine at a time) and is skipped when its
# output already exists, so the chain can be restarted after an interruption.
cd "$(dirname "$0")" || exit 1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe

gpu() { name=$1; shift; "$PY" gpu_run.py --name "$name" -- "$PY" "$@"; }

# need FILE KEY...  -> true when FILE is missing or lacks one of the keys (no torch involved)
need() { "$PY" -c "import json,os,sys; p=sys.argv[1]; d=json.load(open(p,encoding='utf-8')) if os.path.exists(p) else {}; sys.exit(0 if any(k not in d for k in sys.argv[2:]) else 1)" "$@"; }

train() {   # train VARIANT SEED: the seed 0 command with another seed
  v=$1; s=$2
  for attempt in 1 2; do
    if [ -f results/vit_${v}_s$s/ckpt.pt ] && [ -f results/vit_${v}_s$s/metrics.json ]; then return 0; fi
    echo "$(date +%H:%M:%S) training $v seed $s (attempt $attempt)"
    gpu vit_train_${v}_s$s vit.py --variant $v --epochs 40 --warmup 3 --seed $s > results/vit_train_${v}_s$s.log 2>&1
  done
  [ -f results/vit_${v}_s$s/ckpt.pt ] || { echo "training $v seed $s FAILED"; return 1; }
}

evaluate() {   # evaluate SEED: parts A and B, the heavier faults (X), the input faults (C)
  s=$1
  if need results/vit_eval_s$s.json part_a part_b; then
    echo "$(date +%H:%M:%S) evaluating seed $s, parts A and B"
    gpu vit_eval_ab_s$s vit_eval.py --seed $s --parts AB > results/vit_eval_ab_s$s.log 2>&1 || echo "parts AB seed $s FAILED"
  fi
  if need results/vit_eval_harsher_s$s.json sigma_3 sigma_10; then
    echo "$(date +%H:%M:%S) evaluating seed $s, heavier faults"
    gpu vit_eval_x_s$s vit_eval.py --seed $s --parts X > results/vit_eval_x_s$s.log 2>&1 || echo "part X seed $s FAILED"
  fi
  if need results/vit_eval_s$s.json part_c; then
    echo "$(date +%H:%M:%S) evaluating seed $s, input faults"
    gpu vit_eval_c_s$s vit_eval.py --seed $s --parts C > results/vit_eval_c_s$s.log 2>&1 || echo "part C seed $s FAILED"
  fi
}

# seed 0: only the new input faults (its other results are kept as they are)
if need results/vit_eval_s0.json part_c; then
  echo "$(date +%H:%M:%S) evaluating seed 0, input faults"
  gpu vit_eval_c_s0 vit_eval.py --seed 0 --parts C > results/vit_eval_c_s0.log 2>&1 || echo "part C seed 0 FAILED"
fi
for s in 1 2; do
  ok=1
  for v in plain moe bank; do train $v $s || ok=0; done
  [ $ok = 1 ] && evaluate $s
done
echo "$(date +%H:%M:%S) chain finished"
for s in 0 1 2; do
  for f in results/vit_eval_s$s.json results/vit_eval_harsher_s$s.json; do [ -f $f ] && echo "have $f"; done
done
