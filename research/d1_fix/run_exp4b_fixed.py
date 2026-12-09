"""Rerun D1 Exp 4b (value-check proposers) with the value readout fixed (see run_exp4_fixed.py).
Outputs research/d1_fix/results/exp4b_*.csv"""
import run_exp4_fixed as fx  # patches run_exp4.forward and copies inputs
import run_exp4b as e4b
e4b.RESULTS = fx.OUT
if __name__ == "__main__":
    e4b.main()
