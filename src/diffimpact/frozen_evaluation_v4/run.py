"""Run in a fresh output directory, or audit the existing release."""

import argparse, re, os, platform
from PIL import Image
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from study import *
from match_v4 import analyze
from metrics_v4 import evaluate
from time_check import check
from charts_v4 import charts


def report(out):
    s = pd.read_csv(out / "summary.csv")
    rows = []
    for r in s[s.scope.isin(["RL", "Controller"])].itertuples():
        rows.append(
            f"|{r.scope}|{r.model}|{r.mae:.3f}|{r.rmse:.3f}|{r.bias:+.3f}|{r.r2:.3f}|{r.rho:.3f}|{r.centered_rho:.3f}|{r.accuracy:.2%}|{r.under5:.1%}|"
        )
    doc = (
        (HERE / "report.md")
        .read_text()
        .replace("{{table}}", "\n".join(rows))
        .replace("{{code}}", os.path.relpath(HERE / "README.md", out))
    )
    (out / "evaluation_report_ko.md").write_text(doc)


def verify(out):
    def read(k):
        return pd.read_csv(out / (k + ".csv"))

    prov = json.loads((out / "provenance.json").read_text())
    assert prov["base_sha256"] == sha(base.DEFAULT_TABLE.read_bytes()) == base.P["base_sha256"]
    assert json.loads((out / "protocol.json").read_text()) == P
    for f in FILES:
        assert prov["source_sha256"][str(f.relative_to(data.ROOT))] == sha(f.read_bytes())
    d = read("event_predictions")
    old = pd.read_csv(V3 / "event_predictions.csv")
    assert len(d) == 2901 and d[ID].is_unique and d[RID].nunique() == 59
    pd.testing.assert_frame_equal(
        d[[ID, RID, "split", DIAG, Y, "M0", "M3", "M4"]],
        old[[ID, RID, "split", DIAG, Y, "M0", "M3", "M4"]],
    )
    t = d[d.split == "Train"]
    spec = json.loads((out / "models.json").read_text())
    assert set(spec["train_recordings"]) == set(t[RID]) and len(t) == 639
    q = 10 ** (t[W] / 10) * D
    np.testing.assert_allclose(q.div(q.sum(1), axis=0).groupby(t[RID]).mean().mean(), spec["share"])
    np.testing.assert_allclose(10 * np.log10(10 ** (d[W] / 10) @ D), d[Y], atol=1e-7, rtol=0)
    for m, heads in spec["models"].items():
        for j, k in enumerate(W):
            h = heads[k]
            x = np.log(transform(d)[h["features"]])
            mean = x.loc[t.index].groupby(t[RID]).mean().mean()
            sd = np.sqrt(((x.loc[t.index] - mean) ** 2).groupby(t[RID]).mean().mean())
            np.testing.assert_allclose(mean, h["log_mean"])
            np.testing.assert_allclose(sd, h["log_sd"])
            z = (x - mean) / sd
            beta = np.array(h["beta_db"])
            impact = d.impact_energy * spec["share"][j] / D[j] * 10 ** ((z @ beta) / 10)
            total = impact + d.background_energy
            np.testing.assert_allclose(118 + 10 * np.log10(total), d[m + "_" + k], atol=1e-7, rtol=0)
            residual = (d[m + "_" + k] - d[k]) * impact / total
            grad = z.mul(residual, axis=0).loc[t.index].groupby(t[RID]).mean().mean() + P["ridge"] * beta
            assert grad.abs().max() < 1e-5
        np.testing.assert_allclose(
            10 * np.log10(10 ** (d[[m + "_" + w for w in W]] / 10) @ D), d[m], rtol=0, atol=1e-7
        )
    p = read("matched_pairs")
    indexed = d.set_index(ID)
    for scale, z in p.groupby("scale"):
        assert z.left.is_unique and z.right.is_unique
        a = indexed.loc[z.left]
        b = indexed.loc[z.right]
        assert (a[DIAG] == D1).all() and (b[DIAG] == D2).all() and np.array_equal(a[RID], b[RID])
        np.testing.assert_allclose(z.L25_50, a.L25_50.values - b.L25_50.values, atol=1e-8)
        limits = np.array(P["calipers"]) * scale
        assert (abs(a[X].values - b[X].values) <= limits + 1e-7).all()
        for rid, g in d.groupby(RID):
            feasible = (
                abs(g[g[DIAG] == D1][X].values[:, None] - g[g[DIAG] == D2][X].values) <= limits + 1e-7
            ).all(-1)
            best = maximum_bipartite_matching(csr_matrix(feasible))
            assert (best >= 0).sum() == (z[RID] == rid).sum()
    scores = read("summary").set_index(["scope", "model"])
    for scope, g in scopes(d).items():
        for m in MODELS:
            e = g[m] - g[Y]
            r = scores.loc[scope, m]
            np.testing.assert_allclose(
                [r.mae, r.bias, r.rmse, r.rho, r.under5],
                [
                    abs(e).mean(),
                    e.mean(),
                    np.sqrt((e**2).mean()),
                    spearmanr(g[Y], g[m]).statistic,
                    (e < -5).mean(),
                ],
            )
    focus = p[(p.scale == 1) & p[RID].isin(scopes(d)["Focus"][RID])]
    assert len(focus) == 123 and round(focus.groupby(RID).L25_50.mean().mean(), 3) == 8.158
    assert round(scores.loc["Controller", "M6"].mae, 3) == 2.465
    assert len(read("simulation_inputs")) == 722
    png = list((out / "figures").glob("*.png"))
    assert len(png) == 4
    for f in png:
        with Image.open(f) as im:
            assert min(im.info["dpi"]) > 299
            im.verify()
        assert f.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    for link in re.findall(r"\]\(([^)]+)\)", (out / "evaluation_report_ko.md").read_text()):
        assert link == "verification.json" or (out / link).exists(), link
    write_json(
        out / "verification.json",
        dict(
            status="passed",
            python=platform.python_version(),
            events=len(d),
            recordings=59,
            simulation_events=722,
            maximum_matching_checks=177,
            heads_verified=12,
            summary_rows=len(scores),
            figure_pairs=len(png),
            code_sha256={f.name: sha(f.read_bytes()) for f in sorted(HERE.glob("*.py"))},
        ),
    )
    print("Verification passed", flush=True)


def build(out):
    prepare(out)
    models(out)
    analyze(out)
    check(out)
    evaluate(out)
    charts(out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["all", "verify"])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out.resolve()
    if args.action == "all":
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(out)
        build(out)
        report(out)
    verify(out)
