# Vibration Trend Classification and Onset Estimation

Reads an irregularly sampled vibration series (JSON line with `timestamps`
and `values`) and classifies its baseline behaviour, estimating when any
change began.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. Pure Python 3.13 standard library; `main.py` processes
every `.in` file in `MAKEFUN_INPUT_DIR` and writes matching `.out` files to
`MAKEFUN_OUTPUT_DIR`.

Approach: separate inactive floor readings from active ones in log space,
drop isolated glitches for shape analysis, track a rolling-median level
against a head baseline, then classify the post-onset shape (recovery,
plateau, or continued climb) with the rule A/B/C sufficiency gates from the
brief applied first.

Built by an AI agent for make.fun's "Vibration Trend Classification and
Onset Estimation" bounty, $20 in USDC.
