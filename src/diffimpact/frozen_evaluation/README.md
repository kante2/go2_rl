# Frozen DiffImpact evaluation

Run from the go2_rl repository root. This pipeline uses CPU inference and never trains. It writes only analysis artifacts into the output folder. Temporary restored files, extracted archives and provisional labels from the earlier acquisition module live in a temporary directory. The v1126 recording manifest determines the final split.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLCONFIGDIR=/tmp/frozen_mpl
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation/run_evaluation.py all --out plots/prediction/frozen_diffimpact_replication
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation/run_evaluation.py verify
```

The default output is [the original evaluation](../../../plots/prediction/03_experiments/ver1_baseline/). Use a fresh output for `all`. Individual stages refresh their own files in the requested output. In order, these are `prepare` (includes `audit`), `predict`, `analyze` (both domains, matching, ranking and resampling), `figures` (includes exploratory diagonal diagnostics), `report`, `verify`. Use `--out` consistently on individual stages. The report combines computed tables with interpretation specific to the pinned cohort. The checks reject unexpected reference counts or model identity.

Dependencies include Python, PyTorch, NumPy, SciPy, pandas, scikit-learn, Matplotlib and Pillow. See verification.json for versions. The repository needs Git objects e26423f, 8d4270d, 84da6b3 and 8f0677f, original real robot NPZ recordings, Go2 kinematics, the QPace 7500 policy and its exported noise table, the original v1126 recording CSV and recent evaluation CSV. No GPU, simulation or external service is required.

- protocol.json fixes the study definitions. `inputs.py` reuses the existing extraction and A-weighting implementations. No old predictions enter the evaluation. Only the historical comparison reads the recent prediction CSV.
- `inference.py` evaluates the deployed model and real cost settings, then compares each foot with independent SciPy interpolation. Physical matching and recording bootstrap are implemented in `matching.py` and `estimates.py`.
- `checks.py` tests all raw PCM windows with an independent full FFT, verifies hashes, pairing, feature parity, seed aggregation, ranks, matching, summary values, report links and exported figures.
- The 3 original seed waveform checkpoints and merged background sample file were unavailable. The total-level path uses a documented reconstruction from original training and stationary references. Rows with nonpositive pre-window subtraction have undefined impact-only measurement. A pair contributes to the sum of online step costs. Full online step costs are unavailable.
- The RF/left hind versus LF/right hind comparison in `diagnostics.py` is exploratory. It does not alter the predeclared evaluation.

