from utils.stats import *
from utils.source import frozen, tensors, meta, KEYS


def risks(e):
    u = np.maximum(-e, 0)
    return dict(
        n=len(e),
        mae=abs(e).mean(),
        rmse=np.sqrt((e**2).mean()),
        bias=e.mean(),
        under_db=u.mean(),
        under_pct=100 * (u > 0).mean(),
        under1_pct=100 * (u > 1).mean(),
        under2_pct=100 * (u > 2).mean(),
    )


def curve(g):
    a = g.absolute_error_db.values
    n = np.arange(1, len(a) + 1)
    avg = lambda x: np.cumsum(x, axis=-1) / n
    rng = np.random.default_rng(SEED)
    sim = avg(np.stack([rng.permutation(a) for _ in range(B)]))
    lo, hi = np.percentile(sim, [2.5, 97.5], axis=0)
    d = pd.DataFrame(
        dict(
            retained=n,
            n=len(a),
            coverage=100 * n / len(a),
            random_mean=sim.mean(0),
            low=lo,
            high=hi,
            uncertainty=avg(a[np.argsort(g.sigma_db.values, kind="stable")]),
            oracle=avg(np.sort(a)),
        )
    )
    assert (d.uncertainty >= d.oracle - 1e-12).all()
    np.testing.assert_allclose(d.iloc[-1][["uncertainty", "oracle", "random_mean"]].values, a.mean())
    return d


def fourth():
    m, b, model = frozen()
    cols = KEYS + [
        "sigma_db",
        "mean_energy_fs2",
        "background_energy",
        "under_db",
        "ood",
        "ood_score",
        "reference_delta_db",
    ]
    d = pd.concat(
        [
            g[
                cols
                + [
                    k
                    for k in g
                    if k.startswith("seed") and k.endswith(("_fs2", "_dba")) and "impact_dba" not in k
                ]
                + (["impact_sigma_db", "front_std_db", "rear_std_db"] if g is m else [])
            ]
            for g in (m, b)
        ],
        ignore_index=True,
    )
    train = pd.read_csv(V7 / "inputs.csv").query("split=='Train'")
    bounds = []
    for j, f in enumerate(model.features):
        x = train[["front_" + f, "rear_" + f]].values.ravel()
        bounds.append(
            dict(
                feature=f,
                min=x.min(),
                max=x.max(),
                p01=np.quantile(x, 0.01),
                p99=np.quantile(x, 0.99),
                deployed_low=model.lo[:, j].min().item(),
                deployed_high=model.hi[:, j].max().item(),
                active=bool(model.ood_mask[j]),
            )
        )
    save(4, "bounds", bounds)
    from utils.source import pe_replay

    pe = pe_replay()
    cache = pd.read_csv(E / "cache/events.csv")
    tr = cache[cache.split == "train"]
    assert len(tr) == 659
    fields = [
        side + "_" + k
        for side in ["front", "rear"]
        for k in ["foot_vx_pre", "foot_vy_pre", "foot_vz_pre", "body_vz_pre"]
    ]
    lo, hi = tr[fields].quantile([0.01, 0.99]).values
    save(4, "pe_bounds", dict(feature=fields, p01=lo, p99=hi))
    cache["event_id"] = cache.recording_id + "#" + cache.pair_index.astype(str)
    matched = cache.set_index("event_id", verify_integrity=True).loc[pe.event_id]
    np.testing.assert_allclose(
        matched.touchdown_timestamp_s, pe.touchdown_timestamp_s, atol=1e-8, rtol=0
    )
    z = matched[fields].values
    pe["ood"] = ((z < lo) | (z > hi)).any(1)
    d = pd.concat([d, pe], ignore_index=True)
    co = []
    bins = []
    curves = []
    groups = []
    for (name, p), g in d.groupby(["model", "policy"]):
        ctx = dict(model=name, policy=p)
        q = pd.qcut(g.sigma_db, 4, labels=False).values + 1
        d.loc[g.index, "quartile"] = q
        x = g.sigma_db.values
        a = g.absolute_error_db.values
        u = g.under_db.values
        boots = []
        means = []
        for i in clusters(g):
            xx, aa, uu = x[i], a[i], u[i]
            boots.append(
                [
                    corr(xx, aa),
                    corr(rankdata(xx), rankdata(aa)),
                    corr(xx, uu),
                    corr(rankdata(xx), rankdata(uu)),
                ]
            )
            means.append(
                [
                    [v[q[i] == k].mean() if (q[i] == k).any() else np.nan for v in [aa, uu]]
                    for k in range(1, 5)
                ]
            )
        for j, (target, y) in enumerate([("absolute", a), ("under", u)]):
            l, h = ci(np.asarray(boots)[:, 2 * j])
            s, t = ci(np.asarray(boots)[:, 2 * j + 1])
            co.append(
                dict(
                    **ctx,
                    target=target,
                    n=len(g),
                    recordings=g.recording_id.nunique(),
                    pearson=corr(x, y),
                    spearman=corr(rankdata(x), rankdata(y)),
                    r_low=l,
                    r_high=h,
                    rho_low=s,
                    rho_high=t
                )
            )
        for k in range(1, 5):
            z = g[q == k]
            vals = np.asarray(means)[:, k - 1]
            l, h = ci(vals[:, 0])
            s, t = ci(vals[:, 1])
            bins.append(
                dict(
                    **ctx,
                    quartile=k,
                    mean_sigma=z.sigma_db.mean(),
                    min_sigma=z.sigma_db.min(),
                    max_sigma=z.sigma_db.max(),
                    **risks(z.error_db),
                    mae_low=l,
                    mae_high=h,
                    under_low=s,
                    under_high=t,
                    valid_resamples=np.isfinite(vals[:, 0]).sum()
                )
            )
        curves.append(curve(g).assign(**ctx))
        for region, z in [("All", g), ("ID", g[~g.ood]), ("OOD", g[g.ood])]:
            groups.append(
                dict(
                    **ctx,
                    region=region,
                    recordings=z.recording_id.nunique(),
                    mean_sigma=z.sigma_db.mean(),
                    **risks(z.error_db),
                    **interval(z)
                )
            )
    for name, data in [
        ("events", d),
        ("correlations", co),
        ("quartiles", bins),
        ("coverage", pd.concat(curves)),
        ("support", groups),
    ]:
        save(4, name, data)


def fifth():
    import torch
    from noise_model import DiffImpactStepNoise
    from costs import NoiseCostCfg

    m, _, model = frozen()
    cfg = NoiseCostCfg()
    assert vars(cfg) == meta(V1 / "checkpoint_manifest.json")["policy_settings"]["noise_cost"]
    x, legs, offset = tensors(m, model)
    idx = torch.arange(len(m)).repeat_interleave(2)
    ready = torch.zeros(len(m), 4, dtype=torch.bool)
    feats = torch.zeros(len(m), 4, x.shape[-1])
    off = torch.zeros(len(m), 4)
    ready[idx, legs] = True
    feats[idx, legs] = x
    off[idx, legs] = offset
    e = m[["front_energy", "rear_energy"]].values
    sigma = m[["front_std_db", "rear_std_db"]].values
    events = []
    rows = []
    for k in KS:
        tracker = DiffImpactStepNoise(
            len(m),
            "cpu",
            model=model,
            uncertainty_k=k,
            uncertainty_max_db=cfg.uncertainty_max_db,
            foot_floor_db=cfg.foot_floor_db,
        )
        tracker.begin_step()
        tracker.add_touchdowns(ready, feats, off)
        cost = tracker.end_step()["energy"].numpy().astype(float)
        add = np.minimum(k * sigma, cfg.uncertainty_max_db)
        raw = e * 10 ** (add / 10)
        np.testing.assert_allclose(
            cost, np.maximum(raw, tracker.foot_floor_energy).sum(1), rtol=1e-6, atol=0
        )
        if k == 0:
            base = cost
        level = 118 + 10 * np.log10(cost + m.background_energy)
        if k == 1:
            np.testing.assert_allclose(level, m.cost_equivalent_total_dba, atol=0.0001, rtol=0)
        frame = m[KEYS].assign(
            k=k,
            cost_fs2=cost,
            impact_dbfs=10 * np.log10(cost),
            penalty_db=10 * np.log10(cost / base),
            equivalent_dba=level,
            equivalent_error=level - m.measured_dba,
            base_fs2=base,
            foot_mean_db=add.mean(1),
            capped_feet=(add >= 3).sum(1),
            floored_feet=(raw < tracker.foot_floor_energy).sum(1),
        )
        events.append(frame)
        for p, g in frame.groupby("policy"):
            flip = total = 0
            for _, z in g.groupby("recording_id"):
                i, j = np.triu_indices(len(z), 1)
                a, b = z.base_fs2.values, z.cost_fs2.values
                flip += ((a[i] - a[j]) * (b[i] - b[j]) < 0).sum()
                total += (a[i] != a[j]).sum()
            rows.append(
                dict(
                    policy=p,
                    k=k,
                    mean_cost_fs2=g.cost_fs2.mean(),
                    mean_impact_dbfs=g.impact_dbfs.mean(),
                    foot_mean_db=g.foot_mean_db.mean(),
                    mean_penalty_db=g.penalty_db.mean(),
                    saturation_pct=50 * g.capped_feet.mean(),
                    floor_pct=50 * g.floored_feet.mean(),
                    flipped=flip,
                    total=total,
                    changed_pct=100 * flip / total,
                    **risks(g.equivalent_error)
                )
            )
    save(5, "events", pd.concat(events))
    save(5, "sensitivity", rows)
    control = []
    for (policy, k), g in pd.concat(events).groupby(["policy", "k"]):
        constant = g.penalty_db.mean()
        bg = m.set_index("event_id").loc[g.event_id, "background_energy"].values
        err = 118 + 10 * np.log10(g.base_fs2 * 10 ** (constant / 10) + bg) - g.measured_dba
        control.append(dict(policy=policy, k=k, uniform_db=constant, **risks(err)))
    save(5, "constant_control", control)


def matched_logs():
    """Only summarize already recorded, paired k=0/1 runs when their conditions match."""
    path = directory(5) / "paired_training_logs.csv"
    if not path.is_file():
        return False
    df = pd.read_csv(path)
    ids = ["seed", "iteration"]
    conditions = ["initial_policy_sha256", "environment_sha256", "training_except_k_sha256"]
    metrics = [
        "episode_return",
        "velocity_error_mps",
        "noise_power_ratio",
        "ood_touchdown_ratio",
        "ensemble_std_db",
        "episode_length",
        "failure_rate",
    ]
    assert not df[ids + conditions + metrics + ["k"]].isna().any().any()
    assert set(df.k) == {0, 1} and not df.duplicated(ids + ["k"]).any()
    assert df.groupby(ids).k.nunique().eq(2).all()
    assert df.groupby(ids)[conditions].nunique().eq(1).all().all()
    assert np.isfinite(df[metrics].values).all()
    table = df.groupby(["iteration", "k"])[metrics].mean().reset_index()
    save(5, "training_log_means", table)
    return True
