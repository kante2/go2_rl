# Recording-level DiffImpact evaluation

This offline experiment uses the physical predictor from origin/1026 (58ca928). Outputs default to `plots/prediction/results/noise_prediction_evaluation`. The model equations and original training functions live one directory above this pipeline.

## Run

Use a Python environment with PyTorch, NumPy, pandas, SciPy, scikit-learn, Matplotlib ≥3.7 and Pillow, plus Git with commit e26423f available. The Go2 URDF and raw robot/PCM archives must be accessible. The installed CPU environment on this workstation is `/home/hajaemin/low_noise/.venv/bin/python`. Run from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/hajaemin/low_noise/.venv/bin/python src/diffimpact/policy_evaluation/run.py all --jobs 3
```

The default fit uses 3,000 identification and 2,000 prediction updates **per seed**. Seeds 0, 1 and 2 start from scratch. CPU is supported. On CUDA, select fewer simultaneous workers if GPU memory is limited. Completed, matching checkpoints can be reused after interruption. For a separate experiment pass a fresh `--out DIRECTORY`.

| Stage | Input and output |
|---|---|
| `prepare` | Restores the 11/18 Baseline originals from Git, applies the same extraction to RL and 1104 Controller recordings, audits full and excerpt fingerprints, and saves the split and pair archives. |
| `train` | Fits and calibrates all seeds on the RL training set, writes checkpoints, normalization, per-stage history, and training curves. |
| `rl` | Runs only the RL held-out split from the saved ensemble; writes event predictions, metrics and section figures. |
| `controller` | Runs only the Controller split from the same saved ensemble with the same inference settings. |
| `compare` | Rebuilds summaries, cluster intervals, common-condition analysis, figures with common scales, and the report from saved predictions and experiment metadata. |
| `figures` | Rebuilds both sections and comparison plots from the two saved event_predictions.csv files, without training or inferring. Optional training curves require training_history.csv. |
| `report`, `verify` | Regenerate the Korean report or independently check normalization, partitions, evaluation arithmetic and exported figures. |

For example, `python src/diffimpact/policy_evaluation/run.py controller` evaluates the external policy independently. To regenerate publication plots, run `python src/diffimpact/policy_evaluation/run.py figures`. To use a new cohort, prepare it in a fresh result directory; do not mix or rename trials across folds.

## Data and definitions

* The in-distribution walking policy is Baseline model_34997. The original v1126 protocol documents 30 qualifying recordings; the 11/27 file explicitly labeled baseline gives one more. Other named policies are inventoried but are not examples of the same policy. The 1007 causal forecast archive contains tabular targets and no synchronized raw PCM; the December wireless-control exports belong to a different schema/cohort. Simulated companions are used only for synchronous command metadata where real per-step commands are absent.
* Input for 1104 is the raw NPZ in `src/db_preprocessing/dataset/1104/{train,test}`. Both folders are external tests here. The preprocessing quality flags from other experiments are not used for selection. Stationary blocks for the background spectrum are extracted solely from the assigned RL training recordings. File paths and SHA-256 identifiers are in the split manifest.
* Use recording motion, a stratified seeded hold-out, and whole recordings as atomic units. Event time is relative to original recording start (seconds); the absolute PC monotonic touchdown timestamp is retained. Motion summaries group by recording protocol. For rotation use yaw rate (rad/s); planar commanded speed is zero. For shared-speed matching use active events of the common motion and body-plane speed from the *same* stance-leg estimator for both policies. Median speed over ±100 ms requires at least 3 valid 50 Hz samples. SportModeState planar speed, available only for the conventional controller, is an additional separate column.
* The A80 target uses the original A-power weighting on the full −20 to +80 ms PCM window; take mean-square over the first-touchdown 0–80 ms interval. Shift model dBFS by the same provisional +118 dB offset for measured and predicted values. Per seed, use the original eight fixed-noise realizations and mean-dB prediction. Combine calibrated seeds in linear power. The impact-only cost (without background) is saved separately. The A-weighting and +118 dB provisional offset follow the 1026 documentation for UMIK-1 calibration file 7208479.txt. No reference-level correction is fitted on either evaluation cohort.
* Each section supplies pooled and equal-recording macro metrics. Coverage columns are percentages. On constant or too-small samples undefined correlations remain NaN with a reason. An empty CSV numeric field denotes NaN. The signed gap is positive for degradation (Controller minus RL errors, RL minus Controller correlations/R²). Cluster intervals resample entire recordings independently in each policy. Gap intervals use independent recording-level resamples of both groups (1,000 replicates, seeds 1026/1027). The training support table compares physical inputs with each axis of the RL training envelope (full extrema and central 98%). Matched speeds pair active events without replacement at ≤0.025 m/s; measured outputs never enter the matching rule.
* Raw and derived data are stored separately. `cache/` contains reproducible intermediate arrays, `dataset/` records their origin. `comparison/figures/` contains A–E; both section folders include one plot per test recording. Figure text is English; the report is Korean.
