#!/bin/bash
# sequential GPU queue (my jobs only): Exp 4b fixed (needs >= 2 GB free), then D4.5b (>= 3.5 GB free)
R=/home/curious/Documents/hermes-projects/latent-gambit/research
PY=$R/../leela-logit-lens/.venv/bin/python
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
while [ $(free) -lt 2000 ]; do sleep 60; done
cd $R/d1_fix && OMP_NUM_THREADS=4 $PY run_exp4b_fixed.py > logs/exp4b_fixed.log 2>&1
while [ $(free) -lt 3500 ]; do sleep 60; done
cd $R/d4 && OMP_NUM_THREADS=4 $PY run_d4_5b.py > logs/d4_5b.log 2>&1
