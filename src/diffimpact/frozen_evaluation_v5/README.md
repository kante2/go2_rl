# DiffImpact v5

Reproduce the observational audit in the go2_rl workspace using the original data, git history, v2 inputs and Python environment. Keep assertions enabled. The default [release](../../../plots/prediction/03_experiments/ver5_touchdown_detection/) is preserved by the full-run command below.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/diff_v5_mpl
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v5/run.py all --out plots/prediction/03_experiments/ver5_touchdown_detection_repeat
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v5/run.py verify
```

A full run requires a fresh directory. Verification checks the default release and writes verification.json. Use --out to check an alternate release. Report text is specific to these immutable inputs.

- extract5.py replays the original detector with a copy of its globals. No production files are edited. The key for groups.csv is recording_id, grid, threshold and group. Each contact in contacts.csv belongs to one group per detector run. Do not pool across runs. held200 uses original floating-point times, ticks200 uses integer ticks throughout detection and grouping, native uses recorded timestamps and bridgeNN uses native timestamps with a strict NN ms gap limit. threshold is minimum stance in ms.
- front_anchors.csv contains the original 40 ms held200 front contacts with their original event_id where applicable. The side column is the nominal diagonal for the given front leg. Check paired before interpreting it as an observed pair. Acoustic levels here start at front onset. Group levels start at the first onset.
- reload5.py and profiles5.py analyze the first rear pulse per Controller group at native sampling with no minimum stance. The leg name RL means rear left. The split RL means held-out RL gait. Time bins in profiles.csv start at ms and have a width of 5 ms.
- analysis5.py keeps recordings as the resampling unit. sweep.csv contains one row per metric and detector condition per scope. Focus and C-prefixed commands are subsets of Controller. front_summary.csv uses independent fronts or temporally matched fronts. The near rows count matched comparisons per side. Assumed microphone positions are in body coordinates. The accelerometer and gyroscope columns describe motion in the original sensor units.
- charts5.py writes four PNG and PDF pairs. run.py checks the original 2,262 pairs, group membership counts, window energy closure, boundary counts and figure integrity. The study uses no prediction for single contacts and makes no changes to learned parameters.
