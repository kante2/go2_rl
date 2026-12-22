# DiffImpact v6

This observational study reproduces the [v6 metrics](../../../plots/prediction/03_experiments/ver6_joint_analysis/) in the original go2_rl checkout. It uses the local v2 Python environment, raw data and Git objects, the deployed lookup table, the bundled Go2 URDF, and v2/v4/v5 data products. Run from the repository root with assertions enabled.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/diff_v6_mpl
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v6/run.py all --out plots/prediction/03_experiments/ver6_joint_analysis_repeat
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v6/run.py verify
```

A new run requires an empty target. The verification command checks the default release and updates verification.json. Pass the same --out to verify another run. The report narrative is specific to this frozen dataset. The scripts do not update deployment code or fitted parameters.

- inputs6.py authenticates the previous releases, checks the stored audio levels against PCM and replays M0. events.csv uses event_id as the unique key. original, bridge20 and front are overlapping definitions. Filter before aggregating. Only original has a valid M0 and residual_db is measured minus M0. split RL means held-out RL gait. In foot names RL denotes rear left.
- profiles_5ms.npz uses the events.csv row order. Its event_id, ms and channels arrays give the three index axes. Times are bin starts. sound has shape (observations, 30), other channels have shape (observations, 30, 12). No pickled arrays. The two hips on each side use a common mirrored convention when FL+RR is mapped to FR+RL. Each 5 ms jump is the absolute difference between bin endpoints.
- features_START_END.csv.gz uses event_id, complete, clean, max_gap_ms and metric__role_joint fields. Torque is in N·m, angular speed in rad/s, power in W and work in J. Positive and negative are nonnegative magnitudes of generated and absorbed work. Jump is the maximum absolute difference over any 5 ms lag fully inside the interval.
- stats6.py computes recording-balanced differences and partial rank associations. For bilateral comparisons left and right columns denote the first (FR+RL) and second (FL+RR) comparison sets. Other denotes controller commands outside 0.6 and 0.8 m/s. In physical_joints.csv, signs are transformed back to the named anatomical joint. Contrasts and pair_deltas use mirrored coordinates. Pair differences for each interval retain the same acoustic outcomes. The mechanical window is what changes.
- mechanics6.py reassigns comparisons under the same calipers using 12 mirrored pre-contact angles and velocities, and decomposes the absolute work differences. The motion scenario, rear-share and time sensitivity analyses in supplement6.py are exploratory. None of these comparisons is used to select a model.
- figures6.py writes five PDF and PNG pairs. run.py checks the URDF mirror transform, sums of signed and unsigned work, matching constraints, a rank estimate and all report links.
