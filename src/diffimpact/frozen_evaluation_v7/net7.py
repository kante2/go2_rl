"""Small matched-capacity heads on frozen physics or the same raw covariates."""

from cohort7 import *
import torch
from torch import nn
from torch.nn.functional import softplus

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
K = np.log(10) / 10


def network(dim, seed):
    torch.manual_seed(seed)
    w = P["width"]
    return nn.Sequential(nn.Linear(dim, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 1))


def tensor(v):
    return torch.as_tensor(np.asarray(v), dtype=torch.float32)


def stats(train, features):
    assert not train[RID].str.startswith("1104_test").any() and not train.split.eq("RL").any()
    rec = train.groupby(RID)[RID].transform("size")
    n = train.groupby("split")[RID].transform("nunique")
    w = 1 / (rec * n).to_numpy(float)
    w /= w.sum()
    x = train[features].to_numpy()
    y = train[Y].values
    avg = w @ x
    sd = np.sqrt(w @ ((x - avg) ** 2))
    assert sd.min() > 1e-8
    return (
        dict(
            features=features,
            mu=avg.tolist(),
            sd=sd.tolist(),
            y_mean=float(w @ y),
            y_sd=float(np.sqrt(w @ ((y - w @ y) ** 2))),
            impact_mean=float(w @ train.impact_energy.values),
        ),
        w,
    )


def group_matrix(train, w):
    families = {
        "speed": "touchdown_speed_mps",
        "side": DIAG,
        "motion": "motion",
        "work": "work_abs_0_20",
    }
    rows = []
    matrix = []
    q = []
    for key, col in families.items():
        if key in ["speed", "work"]:
            cuts = np.quantile(train[col], [1 / 3, 2 / 3])
            v = np.searchsorted(cuts, train[col].values)
        else:
            cuts = []
            v = train[col].values
        labels = sorted(set(v))
        for label in labels:
            mask = v == label
            a = w * mask
            matrix.append(a / a.sum())
            q.append(1 / len(labels) / len(families))
            rows.append(
                dict(
                    family=key,
                    group=str(label),
                    n=int(mask.sum()),
                    recordings=int(train[mask][RID].nunique()),
                    cut1=cuts[0] if len(cuts) else np.nan,
                    cut2=cuts[1] if len(cuts) else np.nan,
                    initial=q[-1],
                )
            )
    return tensor(matrix), tensor(q), rows


def covariates(d, s):
    raw = d[s["features"]].to_numpy()
    return tensor((raw - s["mu"]) / s["sd"]), tensor(d.impact_energy), tensor(d.background_energy)


def forward(net, inputs, s, kind):
    x, e, b = inputs
    r = net(x).squeeze(-1)
    if kind == "direct":
        return s["y_mean"] + s["y_sd"] * r
    if kind == "gain":
        energy = e * torch.exp(K * s["y_sd"] * r)
    elif kind == "add":
        energy = e + s["impact_mean"] * softplus(r - 2)
    else:
        raise ValueError(kind)
    return 118 + torch.log(b + energy) / K


def train_one(train, s, w, m, seed, path):
    kind, optimizer = P["models"][m]
    group, q, info = group_matrix(train, w)
    net = network(len(s["features"]), seed)
    opt = torch.optim.AdamW(net.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    inputs = covariates(train, s)
    y = tensor(train[Y])
    weight = tensor(w)
    logq = torch.log(q)
    history = []
    for step in range(1, P["steps"] + 1):
        opt.zero_grad(set_to_none=True)
        pred = forward(net, inputs, s, kind)
        sq = (pred - y).square()
        gl = group @ sq
        if optimizer == "DRO":
            logq = torch.log_softmax(logq + P["dro_eta"] * gl.detach(), dim=0)
            loss = logq.exp() @ gl
        else:
            loss = weight @ sq
        if step == 1 or step % 25 == 0:
            history.append(
                dict(
                    step=step,
                    loss=loss.item(),
                    erm_mse=(weight @ sq).item(),
                    max_group_mse=gl.max().item(),
                )
            )
        loss.backward()
        opt.step()
    with torch.no_grad():
        gl = group @ (forward(net, inputs, s, kind) - y).square()
        assert torch.isfinite(gl).all()
    for j, row in enumerate(info):
        row["final_weight"] = logq[j].exp().item() if optimizer == "DRO" else np.nan
        row["final_group_mse"] = gl[j].item()
    np.savez(path, **{k: v.detach().numpy() for k, v in net.state_dict().items()})
    return history, info, sum(t.numel() for t in net.parameters())


def fit(out):
    d = pd.read_csv(out / "inputs.csv")
    features = json.loads((out / "provenance.json").read_text())["features"]
    histories = []
    groups = []
    parts = []
    files = []
    for fold, fit_mask, test_mask, candidates in folds(d):
        tr = d[fit_mask]
        assert not set(tr[RID]) & set(d.loc[test_mask, RID])
        s, w = stats(tr, features)
        root = out / "checkpoints" / fold
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "normalization.json", s)
        for role, mask in [("fit", fit_mask), ("evaluation", test_mask)]:
            parts.extend(
                dict(
                    fold=fold,
                    role=role,
                    recording_id=rid,
                    n=len(g),
                    split=g.split.iloc[0],
                    cmd=g.cmd.iloc[0],
                )
                for rid, g in d[mask].groupby(RID)
            )
        for m in candidates:
            for seed in P["seeds"]:
                path = root / f"{m}_{seed}.npz"
                h, gr, np_ = train_one(tr, s, w, m, seed, path)
                meta = dict(fold=fold, model=m, seed=seed)
                histories.extend(dict(**meta, **r) for r in h)
                groups.extend(dict(**meta, **r) for r in gr)
                files.append(
                    dict(
                        **meta,
                        path=str(path.relative_to(out)),
                        sha256=sha(path.read_bytes()),
                        parameters=np_,
                    )
                )
        print(
            fold,
            "trained on",
            tr[RID].nunique(),
            "recordings;",
            len(candidates) * len(P["seeds"]),
            "networks",
            flush=True,
        )
    for k, v in [
        ("training_log", histories),
        ("training_groups", groups),
        ("splits", parts),
        ("weights", files),
    ]:
        pd.DataFrame(v).to_csv(out / (k + ".csv"), index=False)


def infer(out):
    d = pd.read_csv(out / "inputs.csv")
    rows = []
    seeds = []
    for fold, fit_mask, test_mask, candidates in folds(d):
        root = out / "checkpoints" / fold
        s = json.loads((root / "normalization.json").read_text())
        h = d[test_mask].copy()
        inputs = covariates(h, s)
        h["fold"] = fold
        if fold != "rl_only":
            h = h.merge(rows[0][[ID, *SINGLE]], on=ID, validate="1:1", sort=False)
            assert h[ID].tolist() == d.loc[test_mask, ID].tolist()
        for m in candidates:
            levels = []
            for seed in P["seeds"]:
                net = network(len(s["features"]), seed)
                with np.load(root / f"{m}_{seed}.npz", allow_pickle=False) as ck:
                    net.load_state_dict({k: tensor(ck[k]) for k in ck})
                with torch.no_grad():
                    pred = forward(net, inputs, s, P["models"][m][0]).numpy().astype(float)
                assert np.isfinite(pred).all()
                levels.append(pred)
                seeds.append(
                    pd.DataFrame(
                        dict(fold=fold, event_id=h[ID].values, model=m, seed=seed, predicted_dba=pred)
                    )
                )
            h[m] = 118 + np.log(np.exp(K * (np.array(levels) - 118)).mean(0)) / K
        rows.append(h)
    pd.concat(seeds, ignore_index=True).to_csv(
        out / "seed_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    for name, g, models in [
        ("rl_only", rows[0], BASE),
        ("mixed_fixed", rows[1], BASE + MULTI),
        ("mixed_loco", pd.concat(rows[2:], ignore_index=True), BASE + MULTI),
    ]:
        assert g[ID].is_unique and np.isfinite(g[models]).all().all()
        cols = [
            ID,
            RID,
            "split",
            "motion",
            "policy",
            "cmd",
            "command_speed",
            "time_s",
            "touchdown_timestamp_s",
            DIAG,
            "region",
            "touchdown_speed_mps",
            "relative_timing_ms",
            "actual_speed_mps",
            "pair_delay_ms",
            "sample_age_ms",
            "sensor_clean",
            "fold",
            Y,
        ]
        ans = g[cols + models].copy()
        for m in models:
            ans[m + "_error"] = ans[m] - ans[Y]
        ans.to_csv(out / (name + "_events.csv"), index=False)
    print("All checkpoints reloaded and scored", flush=True)


if __name__ == "__main__":
    if (OUT / "checkpoints").exists():
        raise FileExistsError(OUT / "checkpoints")
    fit(OUT)
    infer(OUT)
