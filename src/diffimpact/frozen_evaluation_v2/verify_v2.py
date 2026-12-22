"""Independent checks on saved results and non-destructive input use."""

import sys, json, re, platform
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import scipy, matplotlib, torch
from extract import (
    P,
    V1,
    OUT,
    HERE,
    ROOT,
    DEFAULT_TABLE,
    D1,
    D2,
    RID,
    ID,
    DIAG,
    CONTROL,
    sha,
    rawbytes,
    write_json,
    WINDOWS,
)
from analysis_v2 import names, Y, scopes


def verify(out):
    read = lambda k: pd.read_csv(out / (k + ".csv"))
    v = json.loads((out / "provenance.json").read_text())
    assert sha(DEFAULT_TABLE.read_bytes()) == v["model"]
    assert sha((V1 / "event_predictions.csv").read_bytes()) == v["parent_csv"]
    d = read("events")
    manifest = read("manifest")
    assert not manifest.source.str.contains("qpace|quiet", case=False).any()
    assert not manifest.sim_source.fillna("").str.contains("qpace|quiet", case=False).any()
    assert manifest.sha256.is_unique and d[ID].is_unique
    old = pd.read_csv(V1 / "event_predictions.csv")
    assert set(d[ID]) == set(old[ID])
    assert d.groupby("split").size().to_dict() == {"Train": 639, "RL": 155, "Controller": 2107}
    assert d.absolute_error_db.notna().all()
    assert np.allclose(d[Y], -d.error_db)
    assert np.isfinite(d[names(d)]).all().all()
    assert (d[["front_mass", "rear_mass"]] > 0).all().all()
    assert np.max(abs(d.pcm_recheck_dba - d.measured_dba)) < 1e-6
    assert np.allclose(d[[f"part{l}_{r}" for l, r in WINDOWS[:4]]].sum(1), 1)
    assert (d[["front_duration", "rear_duration"]].max() <= 80).all()
    # Independent two-sided FFT audit at all original times; no estimator tuning.
    f2 = np.maximum(1, abs(np.fft.fftfreq(4800, 1 / 48000))) ** 2
    filt = (
        12194**2
        * f2**2
        / ((f2 + 20.6**2) * (f2 + 12194**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)))
        / 0.79434639
    )
    import io

    maxerr = 0
    for r in manifest.itertuples():
        b = rawbytes(r.source)
        assert sha(b) == r.sha256
        if pd.notna(r.sim_source):
            assert sha(rawbytes(r.sim_source)) == r.sim_sha256
        u = d[d[RID] == r.recording_id]
        with np.load(io.BytesIO(b)) as z:
            t = np.rint(
                (u.touchdown_timestamp_s - 0.02 - float(z["audio_t0"])) / float(z["audio_slope"])
            ).astype(int)
            signal = z["audio"][t.to_numpy()[:, None] + np.arange(4800)] / 32768.0
        val = np.fft.ifft(np.fft.fft(signal - signal.mean(1)[:, None]) * filt).real ** 2
        for l, h in WINDOWS:
            a = 118 + 10 * np.log10(val[:, (l + 20) * 48 : (h + 20) * 48].mean(1))
            maxerr = max(maxerr, abs(u[f"L{l}_{h}"].values - a).max())
    assert maxerr < 1e-6
    s = read("simulation_features")
    assert manifest.sim_n.sum() == len(s) and s[RID].nunique() == 30
    assert not set(s[ID]) & set(d[ID])
    seq = read("front_contact_audit")
    assert set(seq[seq.accepted][ID]) == set(d[d.split == "Controller"][ID])
    assert len(seq) == 3119
    pairs = read("neighbor_pairs")
    assert pairs.fr_id.is_unique and pairs.fl_id.is_unique and pairs.gap_s.max() <= 0.4
    table = read("residual_associations")
    assert len(table) == 4 * len(names(d)) and table.valid.min() == P["bootstrap"]
    for scope, g in scopes(d).items():
        # Direct least-squares residualization to test the sufficient-statistics bootstrap point estimate.
        keys = CONTROL + [Y] + names(d)
        z = g.groupby([RID, DIAG])[keys].rank(pct=True)
        z = (z - z.groupby([g[RID], g[DIAG]]).transform("mean")).values
        err = z[:, 4:] - z[:, :4] @ np.linalg.lstsq(z[:, :4], z[:, 4:], rcond=None)[0]
        expected = np.corrcoef(err.T)[0, 1:]
        np.testing.assert_allclose(table[table.scope == scope].partial_rho, expected, atol=1e-7)
    focus = scopes(d)["Focus"]
    assert len(focus) == 629 and focus[RID].nunique() == 12
    diff = focus.groupby([RID, DIAG]).L25_50.mean().unstack()
    assert (diff[D1] > diff[D2]).all()
    en = read("energy_decomposition").query('scope=="Focus"')
    np.testing.assert_allclose(en.fraction.sum(), 1)
    assert np.isclose(en.loc[en.window == "E25_50", "fraction"].iloc[0], 0.730, atol=0.001)
    report = (out / "evaluation_report_ko.md").read_text()
    for link in re.findall(r"\]\(([^)]+)\)", report):
        if link != "verification.json":
            assert (out / link).exists(), link
    png = list((out / "figures").glob("*.png"))
    assert len(png) == 7
    for file in png:
        with Image.open(file) as im:
            assert min(im.info["dpi"]) > 299.9
            im.verify()
        assert file.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    log = dict(
        passed=True,
        source_recordings=len(manifest),
        sim_files=int(manifest.sim_n.gt(0).sum()),
        real_events=len(d),
        simulation_events=len(s),
        features=len(names(d)),
        max_pcm_recheck_db=float(maxerr),
        max_replay_error_db=v["max_replay_error_db"],
        figures_png_pdf=len(png),
        bootstrap=P["bootstrap"],
        code={p.name: sha(p.read_bytes()) for p in HERE.glob("*.py")},
        config=sha((HERE / "protocol.json").read_bytes()),
        python=platform.python_version(),
        packages={p.__name__: p.__version__ for p in [np, pd, scipy, torch, matplotlib]},
    )
    write_json(out / "verification.json", log)
    print("PASS", log["real_events"], "events,", log["features"], "features", maxerr)


if __name__ == "__main__":
    verify(OUT)
