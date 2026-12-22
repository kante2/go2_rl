# Frozen DiffImpact v2

Time-resolved acoustic and contact diagnostics. Results and code are separate. Run from the go2_rl root using the same environment as the [v1 release](../frozen_evaluation/README.md).

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/diff_v2_mpl
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v2/run.py all --out plots/prediction/03_experiments/ver2_residual_analysis_repeat
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v2/run.py verify
```

The default folder is [the v2 release](../../../plots/prediction/03_experiments/ver2_residual_analysis/). A full run requires a fresh output directory. Individual stages update their own artifacts. Use the same --out for each stage when replicating.

- extract replays the unchanged QPace lookup table, verifies alignment and reads every original PCM and LowState file. It also computes 200 Hz versus native contact counts, front anchors, URDF unconstrained effective mass and companion simulation features.
- analyze computes the time and frequency decompositions, partial correlations, sensitivity and sim-to-real recording summaries. Scope Focus is nested in Controller. Commands are recording labels in m/s. RL means the v1 held-out subset. The v1 residual used prediction minus measurement. Here residual_db is the opposite sign.
- figures builds all seven PNG/PDF pairs. report creates a Korean report with commentary specific to this immutable cohort. verify checks source hashes, per-event A-weighted windows by an independent two-sided FFT, feature correlations by independent least-squares projections, detector matching, event counts, figures and links.
- Git e26423f is needed for 11/18. The v1 event_predictions.csv, dataset_manifest.csv and checkpoint_manifest.json, URDF, raw NPZ archives, matching simulation archives and QPace noise table must remain available. The study uses no new weights or policy recordings. See verification.json for versions.
- events.csv keeps v1 features plus the v2 measurements. sensor_traces.csv.gz uses time relative to first touchdown. recording_stft.csv.gz stores log mean squared STFT magnitude by recording, diagonal, time and frequency. This display statistic is not used as an energy integral. band_* fields are rectangular-window Parseval levels. Energy contrasts use 60 dBA as a convenient linear unit. Late contact inputs are retrospective and should not be used as zero-delay policy observations.
- *_duration measures the number of milliseconds loaded within the pair's 80 ms window. *_decel measures the vertical velocity change from a per-foot pre-window to pair time +20 ms divided by 0.02, a proxy only. *_reload measures the largest recovery from the running minimum near 20–50 ms. Neither raw load nor its slope is a calibrated force. Estimated vertical force uses the original quasi-static torque estimator. Tangential speeds are relative to the base, not ground slip.

The analysis is exploratory. Speed groups and windows were identified during earlier review of these recordings. All primary pairs are retained. The control subsets never replace the original performance scores.
