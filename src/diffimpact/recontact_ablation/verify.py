"""Independent checks on exported event IDs, acoustic errors, and the small positive stratum."""

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from common import SECTIONS, OUT as BASE, write_json


def verify(out):
    frame = pd.read_csv(out / "data/event_predictions_ab.csv")
    raw = pd.read_csv(out / "data/recontact_events.csv")
    summary = pd.read_csv(out / "metrics/paired_metrics.csv")
    assert len(frame) == 2250 and not frame.duplicated(["recording_id", "pair_index"]).any()
    confirmed = raw[raw.status == "confirmed"]
    assert (confirmed.recontact_s > confirmed.release_s).all()
    assert (confirmed.release_s > confirmed.first_contact_s).all()
    assert confirmed.pair_offset_ms.between(0, 80, inclusive="left").all()
    count = confirmed.groupby(["recording_id", "pair_index"]).size()
    reported = frame.set_index(["recording_id", "pair_index"]).recontact_count
    np.testing.assert_array_equal(reported, count.reindex(reported.index, fill_value=0))
    assert not confirmed.duplicated(["recording_id", "foot", "recontact_s"]).any()
    max_error = 0.0
    for pol, subdir in SECTIONS.items():
        saved = pd.read_csv(BASE / subdir / "event_predictions.csv")
        group = frame[frame.policy == pol]
        paired = group.merge(saved, on=["recording_id", "pair_index"], validate="one_to_one")
        assert len(paired) == len(saved) == len(group)
        error = np.abs(paired.a_full_dba - paired.predicted_dba)
        max_error = max(max_error, error.max())
        np.testing.assert_allclose(paired.measured_full_dba, paired.measured_dba, rtol=0, atol=1e-6)
        for name, subset in (
            ("all", group),
            ("confirmed", group[group.recontact_count > 0]),
            ("no_confirmed", group[group.recontact_count == 0]),
        ):
            for win in ("early", "late", "full"):
                stored = summary.query("policy==@pol and subset==@name and window==@win").set_index(
                    "metric"
                )
                for v in ("a", "b"):
                    if subset.empty:
                        assert stored[v].isna().all()
                        continue
                    err = subset[f"{v}_{win}_dba"] - subset[f"measured_{win}_dba"]
                    checks = {
                        "bias_db": np.mean(err),
                        "mae_db": np.mean(abs(err)),
                        "p95_abs_db": np.quantile(abs(err), 0.95),
                        "rmse_db": np.sqrt(np.mean(err**2)),
                    }
                    for pref, metric in (
                        ("dba", "within_record_rho"),
                        ("impact_db", "impact_within_record_rho"),
                    ):
                        ranks = [
                            spearmanr(g[f"measured_{win}_dba"], g[f"{v}_{win}_{pref}"]).statistic
                            for _, g in subset.groupby("recording_id")
                            if len(g) > 1
                            and g[f"measured_{win}_dba"].nunique() > 1
                            and g[f"{v}_{win}_{pref}"].nunique() > 1
                        ]
                        checks[metric] = np.mean(ranks) if ranks else np.nan
                    for key, value in checks.items():
                        np.testing.assert_allclose(value, stored.loc[key, v], atol=1e-10, equal_nan=True)
                    if name == "no_confirmed":
                        for suffix in ("dba", "impact_db"):
                            np.testing.assert_array_equal(
                                subset[f"a_{win}_{suffix}"], subset[f"b_{win}_{suffix}"]
                            )
    assert max_error <= 1e-6
    figures = list((out / "figures").glob("*.png"))
    assert len(figures) == 2
    from comparison_figures import STEMS

    comparison = [out / "comparison/figures" / f"{name}.png" for name in STEMS]
    for path in figures + comparison:
        with Image.open(path) as image:
            assert min(image.info["dpi"]) > 299.99
            image.verify()
        assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
        assert b"<svg" in path.with_suffix(".svg").read_bytes()[:1000]
    write_json(
        out / "metrics/verification.json",
        dict(
            reference_pairs=len(frame),
            confirmed_recontacts=len(confirmed),
            reference_max_abs_error_db=float(max_error),
            no_confirmed_predictions_identical=True,
            verified_metrics=[
                "MAE",
                "RMSE",
                "bias",
                "p95_abs",
                "within_record_rho",
                "impact_within_record_rho",
            ],
            figure_triplets=len(figures),
            comparison_figure_triplets=len(comparison),
        ),
    )
