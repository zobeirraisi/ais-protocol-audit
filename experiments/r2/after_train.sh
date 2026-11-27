#!/usr/bin/env bash
# RTX 3090 server: wait for the R2 training session, then decoding diagnostics on every
# token-model checkpoint (one at a time), then the CPU analysis. Resumable: an
# eval whose JSON exists is skipped.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
while tmux has-session -t "=r2" 2>/dev/null; do sleep 120; done
for corpus in dma noaa; do
  res=experiments/results; [ "$corpus" = noaa ] && res=experiments/results_noaa
  for ck in experiments/ckpt_r2/$corpus/*.pt; do
    name=$(basename "$ck" .pt)
    [ -f "$res/r2_eval/$name.json" ] && continue
    echo "== eval $corpus $name"
    AIS_CORPUS=$corpus $PY src/r2_eval_tokens.py --ckpt "$ck" > "logs/r2/eval__${corpus}__${name}.log" 2>&1 \
      || echo "!! eval failed: $corpus $name"
    tail -n 9 "logs/r2/eval__${corpus}__${name}.log"
  done
done
$PY src/r2_analysis.py
echo "R2 ALL DONE $(date)"
