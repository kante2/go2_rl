# DiffImpact v3

This is the offline extension experiment for the original QPace noise table. M0 is frozen. M1–M4 estimate separate multiplicative factors on the 24 training recordings. Neither the deployed table nor the RL code is updated. See the [published metrics](../../../plots/prediction/03_experiments/ver3_physics_features/) and [fixed protocol](protocol.json).

Run in the go2_rl root with the original data, git history, URDF, deployment table, v1 and v2 code and release outputs available. Use a local CPU environment with the packages in verification.json and the v1 dependencies. Keep Python assertions enabled. The original v1 and v2 reports are linked from the v3 report.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/diff_v3_mpl
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v3/run.py all --out plots/prediction/03_experiments/ver3_physics_features_repeat
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v3/run.py verify
```

The first command uses a new directory. A nonempty target is refused. The second verifies the default release and updates its verification.json. Pass the same --out to verify another directory. Report text is specific to this fixed release. The main table is populated at runtime with a guard on the headline MAEs.

- ablation.py authenticates the v2 manifest and raw sensor sources, replays M0 and extracts the new 200 Hz features. Event selection, audio labels, original inputs and the fixed background come from v1/v2. It fits only on Train. The held-out training folds check the add-ons only. No independent evaluation of M0 is implied by those folds.
- evaluate_v3.py uses v1 frequency-weighted bootstrap routines. Each sampled recording is repeated in full. Draws are shared across models within a scope. Forward is a subset of RL. Focus is a subset of Controller. Do not sum these groups.
- patterns.py decomposes MSE, stores velocity bins and finds median-MAE examples. charts_v3.py renders all five PNG and PDF pairs.
- verify_v3.py checks the release hashes, v1 pairing and prediction parity, log-feature moments, optimality conditions for each fit, predictions, summary metrics, interval counts, figures and report links.

In event_predictions.csv the columns M0 through M4 are total dBA. Suffix _error means prediction minus measurement in dB. Suffix _gain_db applies to impact energy only. Suffix _native reuses the same fitted weights with v2 features on its 2 ms grid. Suffix _ready_ms is the nominal feature window or second contact time, whichever comes later. Detection and pipeline latency are additional. Suffix _outside flags any added feature outside the fitted training extrema. The region field uses the two original downward velocities and signed timing. The cmd field is the recording command. None of these diagnostics exclude observations from the primary analysis.
