"""Rebuild or verify the frozen DiffImpact v6 study."""

import argparse, platform, re, os
from PIL import Image
from scipy.stats import rankdata
from inputs6 import *
from stats6 import analyze, FOCUS, PRIMARY
from mechanics6 import decompose, traces
from supplement6 import supplement
from figures6 import charts


def report(out):
    doc = (HERE / "report.md").read_text().replace("{{code}}", os.path.relpath(HERE / "README.md", out))
    (out / "evaluation_report_ko.md").write_text(doc)


def verify(out):
    def load(k):
        return pd.read_csv(out / (k + ".csv"))

    prov = json.loads((out / "provenance.json").read_text())
    assert prov["table_sha256"] == sha(DEFAULT_TABLE.read_bytes())
    for p in FILES:
        assert prov["input_hashes"][str(p.relative_to(V2.parent))] == sha(p.read_bytes())
    assert P == json.loads((out / "protocol.json").read_text())
    kin = E.Go2Kinematics()
    assert sha(Path(kin.path).read_bytes()) == prov["urdf_sha256"]
    # Check the sign convention against the actual robot's foot positions.
    q = np.random.default_rng(1026).uniform([-0.3, 0.2, -2.2], [0.3, 1.3, -1.1], (100, 3))
    for leg in ["f", "r"]:
        right = kin.position_jacobian(leg + "r", q)[0]
        left = kin.position_jacobian(leg + "l", q * P["D2_signs"])[0]
        np.testing.assert_allclose(right * [1, -1, 1], left, atol=1e-9)
    d = load("events")
    assert d[ID].is_unique and len(d) == 8522 and d[RID].nunique() == 35
    assert d.groupby(RID).split.nunique().max() == 1
    g = d[d.source == "original"]
    assert len(g) == 2262 and d.loc[d.source != "original", ["M0", "residual_db"]].isna().all().all()
    np.testing.assert_allclose(g.L0_80 - g.M0, g.residual_db, atol=1e-10)
    assert set(g[ID]) == set(pd.read_csv(FILES[0]).query("split!='Train'")[ID])
    z = np.load(out / "profiles_5ms.npz")
    assert np.array_equal(z["event_id"], d[ID].values) and np.array_equal(z["channels"], LABELS)
    assert np.isfinite(z["sound"]).all()
    power = z["power"].astype(float)
    ab = z["abs_power"].astype(float)
    for w, h in tables(out):
        l, r = map(int, w.split("_"))
        complete = h.complete.values
        v = h[complete]
        a = v[col("work")].values
        np.testing.assert_allclose(a, v[col("positive")].values + v[col("negative")].values, atol=1e-8)
        np.testing.assert_allclose(
            v[col("power")].values * (r - l) / 1e3,
            v[col("positive")].values - v[col("negative")].values,
            atol=1e-8,
        )
        k = slice((l + 50) // 5, (r + 50) // 5)
        np.testing.assert_allclose(a, ab[complete, k].sum(1) * 0.005, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(v[col("power")], power[complete, k].mean(1), rtol=1e-6, atol=1e-5)
        if w == "25_50":
            main = h
    pairs = load("motion_matches")
    indexed = main.set_index(ID)
    for method, p in pairs.groupby("method"):
        assert p.left.is_unique and p.right.is_unique and len(p) == 719
        a = indexed.loc[p.left]
        b = indexed.loc[p.right]
        assert (a[DIAG] == D1).all() and (b[DIAG] == D2).all() and np.array_equal(a[RID], b[RID])
        assert (abs(p[CONTROL].values) <= np.array([0.1, 0.1, 10, 0.1]) + 1e-7).all()
        np.testing.assert_allclose(
            a[col("work")].sum(1).values - b[col("work")].sum(1).values, p.all_work, atol=1e-8
        )
        test = p[p.cmd.isin(FOCUS)]
        assert len(test) == 123 and test[RID].nunique() == 12
    primary = pairs[(pairs.method == "original") & pairs.cmd.isin(FOCUS)]
    assert round(primary.groupby(RID).L25_50.mean().mean(), 3) == 8.158
    de = load("decomposition")
    y = de.pivot(index=["method", "channel"], columns="metric", values="value")
    np.testing.assert_allclose(y.torque_term + y.omega_term, y.work_delta, atol=1e-10)
    dat = (
        load("contrasts")
        .query("scope=='Focus' & window=='25_50' & subset=='matched'")
        .set_index("feature")
    )
    assert dat.p_max.notna().sum() == 24 and (dat.loc[PRIMARY, "p_max"] <= 1).all()
    np.testing.assert_allclose(
        dat.loc[col("work"), "delta"], y.loc["original"].loc[LABELS].work_delta, atol=1e-8
    )
    # Independent residual association using percentile ranks and an orthogonal projection.
    u = main[(main.source == "original") & (main.split == "Controller") & main.cmd.isin(FOCUS)]
    cols = ["jump__landing_rear_hip", "residual_db", *CONTROL]
    ranks = []
    for _, part in u.groupby([RID, DIAG]):
        x = rankdata(part[cols].values, axis=0) / len(part)
        ranks.append(x - x.mean(0))
    v = np.vstack(ranks)
    r = v[:, :2] - v[:, 2:] @ np.linalg.pinv(v[:, 2:]) @ v[:, :2]
    rho = np.corrcoef(r.T)[0, 1]
    est = (
        load("within_associations")
        .query(
            "scope=='Focus' & subset=='all' & target=='residual_db' & feature=='jump__landing_rear_hip'"
        )
        .rho.item()
    )
    assert abs(rho - est) < 1e-9
    plots = list((out / "figures").glob("*.png"))
    assert len(plots) == 5
    for f in plots:
        with Image.open(f) as img:
            assert min(img.info["dpi"]) > 299
            img.verify()
        assert f.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    for link in re.findall(r"\]\(([^)]+)\)", (out / "evaluation_report_ko.md").read_text()):
        assert link == "verification.json" or (out / link).exists(), link
    write_json(
        out / "verification.json",
        dict(
            status="passed",
            original_events=len(g),
            recordings=35,
            control_matches=719,
            focus_matches=123,
            mirror_poses=200,
            work_closure_windows=6,
            independently_checked_rho=float(rho),
            figure_pairs=len(plots),
            python=platform.python_version(),
            scripts={p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))},
        ),
    )
    print("Verification passed", flush=True)


def build(out):
    prepare(out)
    analyze(out)
    decompose(out)
    traces(out)
    supplement(out)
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
