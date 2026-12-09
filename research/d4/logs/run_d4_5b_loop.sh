#!/bin/bash
# one fine-tune per process until all 13 runs are cached, then the final pass (Stockfish + table)
cd /home/curious/Documents/hermes-projects/latent-gambit/research/d4
PY=../../leela-logit-lens/.venv/bin/python
for i in $(seq 1 12); do
  [ $(ls results/d4_5b/run_*.json | wc -l) -ge 13 ] && break
  while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 3500 ]; do sleep 60; done
  OMP_NUM_THREADS=4 $PY run_d4_5b.py --one >> logs/d4_5b.log 2>&1 || exit 1
done
OMP_NUM_THREADS=4 $PY run_d4_5b.py >> logs/d4_5b.log 2>&1
