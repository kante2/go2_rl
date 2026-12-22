# DiffImpact v4

From the go2_rl root, use the original local v1–v3 environment, deployment table, versioned data and raw recordings. The default release is [here](../../../plots/prediction/03_experiments/ver4_impact_analysis/). To reproduce the analysis and verify the release, run

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/diff_v4_mpl
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v4/run.py all --out plots/prediction/03_experiments/ver4_impact_analysis_repeat
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v4/run.py verify
```

A new run requires an empty directory. Verification defaults to the original v4 release and updates verification.json. Pass --out to verify a repeat. Assertions must be enabled. No policy or deployed model is written.

- study.py reads the v2 manifest, authenticates inputs, checks PCM and predictions, extracts signals, fits each time window on Train and produces the held-recording training diagnostic.
- match_v4.py computes maximum-cardinality matches with minimum squared distance and diagonal differences. In matched_pairs.csv every numeric sensor, label and prediction contrast is left (FR+RL) minus right (FL+RR). Filter scale=1 for the main matches. Other scales are separate assignments. time_check.py independently imposes a time limit before rematching.
- metrics_v4.py scores all evaluation rows regardless of matching, bootstraps recordings, and compares simulation gains. Scope Forward is nested in RL and Focus is nested in Controller.
- charts_v4.py renders the paired PNG and PDF charts. run.py checks matching cardinality against a separate graph algorithm, recomputes levels, training gradients and scores, and renders the main table in the pinned report. The interpretation in report.md is specific to this release.
- In event_predictions.csv M* denotes total dBA, M*_error is prediction minus measurement, and M*_L25_50 is the predicted 25–50 ms level in dBA. The other two windows follow the same convention. Recovery is in sensor units. Fluctuations are the Euclidean RMS deviations of 3-axis vectors in each IMU's native units. For predictability in matching, all 5 ms ticks refer to the first detected touchdown.
