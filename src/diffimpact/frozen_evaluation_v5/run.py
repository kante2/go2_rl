"""One-command reproduction and independent checks for the selection study."""

import argparse, os, re, platform
from PIL import Image
from extract5 import *
from reload5 import reload_audit
from profiles5 import profiles
from analysis5 import analyze
from charts5 import charts


def post(out):
    reload_audit(out)
    profiles(out)
    analyze(out)
    charts(out)
    t = pd.read_csv(out / "peak_timing.csv")
    t = t[t.cmd.isin(FOCUS)]
    rows = []
    for leg, g in t.groupby("leg"):
        for shift in [-10, -5, 0, 5, 10]:
            x = g.peak_start_ms + shift
            before = (x + 5 <= g.next_on_ms).sum()
            after = (x >= g.next_on_ms).sum()
            rows.append(
                dict(
                    leg=leg,
                    shift_ms=shift,
                    n=len(g),
                    before=before,
                    after=after,
                    overlap=len(g) - before - after,
                )
            )
    pd.DataFrame(rows).to_csv(out / "timing_sensitivity.csv", index=False)
    h = pd.read_csv(out / "contacts.csv")
    h = h[(h.split == "Controller") & (h.grid == "held200") & (h.threshold == 0)]
    rows = []
    for ms in [10, 20, 30, 40]:
        for k, x in h.groupby("leg"):
            z = x[np.isclose(x.stance_ms, ms, rtol=0, atol=1e-5)]
            rows.append(
                dict(leg=k, threshold=ms, at_boundary=len(z), below_float=int((z.stance_ms < ms).sum()))
            )
    pd.DataFrame(rows).to_csv(out / "boundary_counts.csv", index=False)


def report(out):
    doc = (HERE / "report.md").read_text().replace("{{code}}", os.path.relpath(HERE / "README.md", out))
    (out / "evaluation_report_ko.md").write_text(doc)


def verify(out):
    def read(k):
        return pd.read_csv(out / (k + ".csv"))

    assert json.loads((out / "protocol.json").read_text()) == P
    origin = json.loads((out / "provenance.json").read_text())
    assert all(origin["input_hashes"][k.name] == sha(k.read_bytes()) for k in INPUTS)
    assert origin["detector_sha256"] == sha(Path(E.__file__).read_bytes())
    assert origin["urdf_sha256"] == sha(Path(E.Go2Kinematics().path).read_bytes())
    g = read("groups")
    a = read("front_anchors")
    h = read("contacts")
    key = [RID, "grid", "threshold", "group"]
    assert g.groupby(RID).size().size == 35 and not g.duplicated(key).any()
    chk = h.groupby(key).size().sort_index()
    np.testing.assert_array_equal(chk, g.set_index(key).n.sort_index())
    assert len(g.groupby([RID, "grid", "threshold"])) == 35 * 18
    assert (g[g.grid == "ticks200"].min_stance + 1e-9 >= g[g.grid == "ticks200"].threshold).all()
    v = pd.read_csv(INPUTS[1]).query('split!="Train"').sort_values([RID, "touchdown_timestamp_s"])
    w = g[(g.grid == "held200") & (g.threshold == 40) & g.kind.isin([D1, D2])].sort_values(
        [RID, "t_abs"]
    )
    assert (
        len(v) == len(w) == 2262
        and (v[RID].values == w[RID].values).all()
        and (v[DIAG].values == w.kind.values).all()
    )
    np.testing.assert_allclose(w.t_abs, v.touchdown_timestamp_s, rtol=0, atol=1e-6)
    np.testing.assert_allclose(w.L0_80, v.measured_dba, rtol=0, atol=1e-6)
    np.testing.assert_allclose(w.L25_50, v.L25_50, rtol=0, atol=1e-6)
    assert set(a[ID].dropna()) == set(v[ID])
    for f in (g, a):
        y = f[f.audio_ok]
        np.testing.assert_allclose(
            10
            * np.log10(
                (10 ** (y[["L0_25", "L25_50", "L50_80"]].values / 10)) @ np.array([25, 25, 30]) / 80
            ),
            y.L0_80,
            rtol=0,
            atol=1e-7,
        )
    focus = a[(a.split == "Controller") & a.cmd.isin(FOCUS)]
    assert len(focus) == 1239 and focus.paired.sum() == 629

    def contrast(f):
        x = f.groupby([RID, "leg"]).L25_50.mean().unstack()
        return (x.FR - x.FL).mean()

    allgap = contrast(focus)
    assert round(allgap, 3) == 5.994 and round(allgap - contrast(focus[focus.paired]), 3) == -1.122
    p = read("rear_pulses")
    assert p.short.sum() == 1070 and (p.loc[p.short, "return_ms"] < 40).all()
    assert (p.loc[p.short, "next_duration_ms"] >= 40).all()
    q = read("adjacent_fronts")
    assert q.gap_s.max() <= 0.4 and not any(
        q.duplicated(["scope", RID, k]).any() for k in ["left_front_s", "right_front_s"]
    )
    s = read("sweep")
    assert (s.fr_rl + s.fl_rr + s.singles + s.other == s.n).all()
    assert len(s) == 8 * 18 * 6
    b = read("boundary_counts")
    assert b.query("leg in ['RL','RR'] & threshold==30").below_float.sum() == 664
    fs = list((out / "figures").glob("*.png"))
    assert len(fs) == 4
    for f in fs:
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
            recordings=35,
            baseline_pairs=len(w),
            detector_runs=630,
            original_max_level_diff_db=float(np.max(abs(w.L0_80.values - v.measured_dba.values))),
            conditions=18,
            short_pulses=int(p.short.sum()),
            figures=len(fs),
            python=platform.python_version(),
            scripts={p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))},
        ),
    )
    print("All checks passed", flush=True)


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
        extract(out)
        post(out)
        report(out)
    verify(out)
