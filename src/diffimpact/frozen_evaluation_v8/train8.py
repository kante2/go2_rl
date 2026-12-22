"""RL-only training and selection. The held-out labels are not passed to this stage."""

from pathlib import Path
import sys, json, shutil, csv, io
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import softplus

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "frozen_evaluation_v7"))
from cohort7 import OUT as V7, ID, RID, Y, DIAG, metrics, write_json, sha
from net7 import network, tensor, stats, group_matrix, covariates, K

from prediction_paths import VERSIONS

P = json.loads((HERE / "protocol.json").read_text())
OUT = VERSIONS[8]
F = json.loads((V7 / "provenance.json").read_text())["features"]
BASE = ["M0", "MLP", "M7", "M9"]
NEW = ["M11", "M12", "M13", "M14", "M15"]
ALL = BASE + NEW
SPEED = "touchdown_speed_mps"


def digest(p):
    return sha(p.read_bytes())


def save(out, key, rows):
    pd.DataFrame(rows).to_csv(out / (key + ".csv"), index=False)


def train_data():
    # Pass only rows explicitly marked Train to pandas and the selector.
    with (V7 / "inputs.csv").open() as f:
        head = next(f)
        pos = head.strip().split(",").index("split")
        rows = [line for line in f if next(csv.reader([line]))[pos] == "Train"]
    d = pd.read_csv(io.StringIO(head + "".join(rows)))
    assert len(d) == 639 and d[RID].nunique() == 24 and d[ID].is_unique and d.policy.eq("RL").all()
    return d


def fold_ids(d):
    rec = d.groupby(RID).agg(motion=("motion", "first"), speed=(SPEED, "mean"))
    ids = {}
    for _, g in rec.groupby("motion"):
        for j, b in enumerate(
            np.array_split(g.sort_values("speed", kind="stable").index.to_numpy(), 4)
        ):
            ids.update({k: f"cv{j+1}" for k in b})
    return d[RID].map(ids)


def kinetic(d):
    return 0.5 * d.mean_mass.to_numpy() * d[SPEED].to_numpy() ** 2


def groups(t, w, kind):
    if kind != "physical":
        return group_matrix(t, w)
    imp = np.exp(t.front_log_grf_impulse20) + np.exp(t.rear_log_grf_impulse20)
    rows = []
    matrix = []
    for name, v in [
        ("speed", t[SPEED]),
        ("mass", t.mean_mass),
        ("impulse", imp),
        ("work", t.work_abs_0_20),
    ]:
        cuts = np.quantile(v, [1 / 3, 2 / 3])
        labels = np.searchsorted(cuts, v)
        for k in range(3):
            mask = labels == k
            z = w * mask
            assert z.sum() > 0
            matrix.append(z / z.sum())
            rows.append(
                dict(
                    family=name,
                    group=str(k),
                    n=int(mask.sum()),
                    recordings=t.loc[mask, RID].nunique(),
                    cut1=cuts[0],
                    cut2=cuts[1],
                    initial=1 / 12,
                )
            )
    return tensor(matrix), tensor(np.ones(12) / 12), rows


def pairs(t):
    links = []
    for ix in t.groupby(RID).indices.values():
        i, j = np.triu_indices(len(ix), 1)
        i, j = ix[i], ix[j]
        sign = np.sign(t[Y].values[i] - t[Y].values[j])
        use = sign != 0
        assert use.any()
        links.append(np.stack([i[use], j[use], sign[use], np.full(use.sum(), 1 / use.sum())]))
    i, j, y, w = np.concatenate(links, axis=1)
    return torch.LongTensor(i), torch.LongTensor(j), tensor(y), tensor(w / len(links))


def inputs(d, s):
    return (*covariates(d, s), tensor(kinetic(d) / s["kinetic_mean"]))


def forward(net, xs, s, head):
    x, e, b, k = xs
    v = net(x).squeeze(-1)
    if head == "direct":
        return s["y_mean"] + s["y_sd"] * v
    if head == "signed":
        energy = e * torch.exp(K * 6 * torch.tanh(v))
    else:
        assert head in ("add", "kinetic")
        r = s["impact_mean"] * softplus(v - 2)
        energy = e + (r * k if head == "kinetic" else r)
    return 118 + torch.log(b + energy) / K


def update(logq, init, g, kind):
    if kind == "entropy":
        logq = 0.98 * logq + 0.02 * init
    logq = torch.log_softmax(logq + P["eta"] * g.detach(), dim=0)
    if kind == "cap":
        q = logq.exp()
        for _ in range(len(q)):
            over = q > 0.25
            if not over.any():
                break
            target = 1 - 0.25 * over.sum()
            q = torch.where(over, 0.25, q * target / q[~over].sum())
        assert q.max() <= 0.250001 and abs(q.sum() - 1) < 1e-5
        logq = q.log()
    return logq


def one(t, s, w, model, config, seed, path, ranks):
    head, kind, lam = config
    net = network(len(F), seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    xs = inputs(t, s)
    y = tensor(t[Y])
    weights = tensor(w)
    A, q, info = groups(t, w, kind)
    init = logq = q.log()
    i, j, sign, pairw = ranks
    log = []
    for step in range(1, P["steps"] + 1):
        optimizer.zero_grad(set_to_none=True)
        z = forward(net, xs, s, head)
        sq = (z - y).square()
        gl = A @ sq
        erm = weights @ sq
        if kind == "erm":
            loss = erm
        else:
            logq = update(logq, init, gl, kind)
            loss = logq.exp() @ gl
            if kind == "mix":
                loss = 0.5 * (loss + erm)
        if lam:
            ranking = pairw @ softplus(-sign * (z[i] - z[j]))
            loss = loss + lam * ranking
        if step == 1 or step % 50 == 0:
            log.append(
                dict(
                    step=step,
                    objective=loss.item(),
                    erm=erm.item(),
                    rank_loss=ranking.item() if lam else None,
                    max_q=logq.exp().max().item() if kind != "erm" else None,
                )
            )
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        last = A @ (forward(net, xs, s, head) - y).square()
        assert torch.isfinite(last).all()
    for k, row in enumerate(info):
        qv = 0.0 if kind == "erm" else logq.exp()[k].item()
        row.update(q=qv, group_coefficient=qv * (0.5 if kind == "mix" else 1), mse=last[k].item())
    np.savez(path, **{k: v.detach().numpy() for k, v in net.state_dict().items()})
    return log, info


def ensemble(levels):
    return 118 + np.log(np.exp(K * (np.array(levels) - 118)).mean(0)) / K


def predict(root, d, m, config, s, seed):
    net = network(len(F), seed)
    with np.load(root / f"{m}_{seed}.npz", allow_pickle=False) as ck:
        net.load_state_dict({k: tensor(ck[k]) for k in ck})
    with torch.no_grad():
        p = forward(net, inputs(d, s), s, config[0]).numpy().astype(float)
    assert np.isfinite(p).all()
    return p


def fit(out, t, h, fold, models, logs):
    root = out / "checkpoints" / fold
    root.mkdir(exist_ok=True, parents=True)
    assert t.split.eq("Train").all() and set(t[RID]).isdisjoint(h[RID])
    s, w = stats(t, F)
    s["kinetic_mean"] = float(w @ kinetic(t))
    write_json(root / "normalization.json", s)
    ranks = pairs(t)
    result = h[[ID, RID, Y, "motion", "M0"]].copy()
    result["fold"] = fold
    for m, config in models.items():
        ps = []
        for seed in P["seeds"]:
            path = root / f"{m}_{seed}.npz"
            history, info = one(t, s, w, m, config, seed, path, ranks)
            meta = dict(fold=fold, model=m, seed=seed)
            logs["weights"].append(dict(**meta, path=str(path.relative_to(out)), sha256=digest(path)))
            for name, records in [("training_log", history), ("training_groups", info)]:
                logs[name].extend(dict(**meta, **a) for a in records)
            if len(h):
                ps.append(predict(root, h, m, config, s, seed))
        if len(h):
            result[m] = ensemble(ps)
    return result


def cv_score(g, m):
    errors = []
    accuracy = []
    for _, h in g.groupby(RID):
        errors.append(abs(h[m] - h[Y]).mean())
        n, good, _ = metrics.counts(h, z=m)
        accuracy.append(good / n)
    macro = np.mean(errors)
    worst = np.mean(sorted(errors)[-6:])
    acc = np.mean(accuracy)
    return dict(
        model=m,
        score=macro + 0.25 * worst + 1 - acc,
        macro_mae=macro,
        worst6_mae=worst,
        macro_accuracy=acc,
        mae=abs(g[m] - g[Y]).mean(),
    )


def train(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "protocol.json", out / "protocol.json")
    for name, key in P["source_sha256"].items():
        assert digest(V7 / name) == key
    d = train_data()
    cv = fold_ids(d)
    save(
        out,
        "splits",
        d.assign(validation_fold=cv)
        .groupby([RID, "validation_fold", "motion"])
        .size()
        .reset_index(name="n"),
    )
    logs = {x: [] for x in ["training_log", "training_groups", "weights"]}

    def cross(models):
        frames = []
        for f in sorted(cv.unique()):
            print(f, len(d[cv != f]), len(d[cv == f]), list(models), flush=True)
            frames.append(fit(out, d[cv != f], d[cv == f], f, models, logs))
        return pd.concat(frames).sort_index()

    candidates = P["candidates"]
    oof = cross(candidates)
    assert oof[ID].equals(d[ID])
    scores = {m: cv_score(oof, m) for m in candidates}

    def best(ms):
        return min(ms, key=lambda m: (scores[m]["score"], m))

    rank = best([m for m in candidates if m.startswith("M11")])
    robust = best([m for m in candidates if m.startswith("M13")])
    head = best(["M9", "M12", "M14"])
    combined = [candidates[head][0], candidates[robust][1], candidates[rank][2]]
    oof["M15"] = cross({"M15": combined})["M15"]
    scores["M15"] = cv_score(oof, "M15")
    mapping = {"M11": rank, "M13": robust}
    winner = min(NEW, key=lambda m: (scores[mapping.get(m, m)]["score"], m))
    chosen = {m: candidates[mapping.get(m, m)] for m in ["MLP", "M7", "M9", *NEW[:-1]]}
    chosen["M15"] = combined
    save(out, "cv_events", oof)
    save(out, "cv_scores", list(scores.values()))
    lock = dict(
        primary=winner,
        models=chosen,
        rank=rank,
        robust=robust,
        head=head,
        protocol=digest(out / "protocol.json"),
        cv_scores=digest(out / "cv_scores.csv"),
        splits=digest(out / "splits.csv"),
    )
    write_json(out / "selection.json", lock)
    print("LOCKED", lock, flush=True)
    fit(out, d, d.iloc[:0], "final", chosen, logs)
    for name, rows in logs.items():
        save(out, name, rows)
    write_json(
        out / "manifest.json",
        {
            p: digest(out / p)
            for p in [
                "selection.json",
                "weights.csv",
                "cv_events.csv",
                "checkpoints/final/normalization.json",
            ]
        },
    )
    print("Final weights locked", flush=True)


if __name__ == "__main__":
    train(OUT)
