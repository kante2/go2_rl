"""Independent consistency checks and slide export."""

from utils.stats import *
from utils.source import meta, sha
from utils.gallery import sheet
import shutil, subprocess
from PIL import Image
from xml.etree import ElementTree

PICKS = {
    1: ["A_condition", "B_difference"],
    2: ["E_RL", "B_M0"],
    3: ["A", "C"],
    4: ["B_M0_Controller", "B_M12_Controller", "C_M0_Controller", "C_M12_Controller"],
    5: ["A", "B"],
    6: ["B", "F_M12_external"],
}


def verify(i):
    from numpy.testing import assert_allclose as close

    if i == 1:
        p = read(i, "pairs")
        for r in read(i, "ranking").query("kind=='condition' and condition=='All'").itertuples():
            g = p[p.source == r.source]
            assert len(g) == r.total and (g.delta_gt * g.delta_pred > 0).sum() == r.correct
    if i == 2:
        d = read(i, "events")
        close(d.groupby(["model", "recording_id"])[["x", "y"]].mean(), 0, atol=1e-12)
        for r in read(i, "performance").query("aggregation=='Pooled' and motion=='All'").itertuples():
            g = d[(d.model == r.model) & (d.policy == r.policy)]
            close(
                [sample(g)[k] for k in ["mae", "spearman", "pearson"]], [r.mae, r.spearman, r.pearson]
            )
    if i == 3:
        d = read(i, "residuals")
        for r in read(i, "calibration").itertuples():
            g = d[d.method == r.method]
            close(g.predicted, r.a * g.pred_sim_median + r.b)
            close(g.error.abs().mean(), r.mae)
    if i == 4:
        d = read(i, "events")
        assert d.reference_delta_db.abs().max() < 1e-4
        co = read(i, "correlations")
        for r in co[co.target == "absolute"].itertuples():
            g = d[(d.model == r.model) & (d.policy == r.policy)]
            assert len(g) == r.n and g.event_id.is_unique
            close(g.sigma_db, g.filter(regex=r"^seed\d+_dba$").dropna(axis=1).std(axis=1), atol=1e-10)
            close(g.sigma_db.corr(g.absolute_error_db, method="spearman"), r.spearman, atol=1e-9)
            bins = read(i, "quartiles")
            bins = bins[(bins.model == r.model) & (bins.policy == r.policy)]
            close(np.average(bins.mae, weights=bins.n), g.absolute_error_db.mean())
            z = read(i, "coverage")
            close(
                z[(z.model == r.model) & (z.policy == r.policy)].uncertainty.iloc[-1],
                g.absolute_error_db.mean(),
            )
    if i == 5:
        d = read(i, "events")
        assert (d.groupby(["policy", "event_id"]).cost_fs2.diff().dropna() >= 0).all()
        for r in read(i, "sensitivity").itertuples():
            g = d[(d.k == r.k) & (d.policy == r.policy)]
            close(
                [g.cost_fs2.mean(), 100 * (g.equivalent_error < -2).mean()],
                [r.mean_cost_fs2, r.under2_pct],
            )
    if i == 6:
        d = read(i, "events")
        assert not d.duplicated(["model", "event_id"]).any()
        for r in read(i, "performance").query("scope=='All'").itertuples():
            g = d[(d.model == r.model) & (d.policy == r.policy)]
            close([len(g), g.absolute_error_db.mean(), g.error_db.mean()], [r.n, r.mae, r.bias])
        assert read(i, "synchronization").n.sum() == len(d.query("cohort=='External' and model=='M0'"))
    checks = []
    for file in sorted((directory(i) / "figures").glob("*.csv")):
        table = pd.read_csv(file)
        assert len(table) > 0
        for name in (file.stem, file.stem + "_ppt"):
            png, svg, pdf = [file.with_name(name + "." + ext) for ext in ("png", "svg", "pdf")]
            with Image.open(png) as im:
                assert im.info["dpi"][0] >= 299.99
                w, h = im.size
                for box in [(0, 0, w, 2), (0, h - 2, w, h), (0, 0, 2, h), (w - 2, 0, w, h)]:
                    assert im.crop(box).convert("L").getextrema()[0] > 245, png
            ElementTree.parse(svg)
            assert b"Pages:           1" in subprocess.check_output(["pdfinfo", str(pdf)])
            checks.append(
                dict(
                    experiment=i,
                    png=str(png.relative_to(A)),
                    source=str(file.relative_to(A)),
                    rows=len(table),
                    width=w,
                    height=h,
                    dpi=300,
                )
            )
    assert checks
    pd.DataFrame(checks).to_csv(directory(i) / "figure_checks.csv", index=False)


def provenance():
    man = pd.read_csv(V2 / "manifest.csv")
    pe = pd.read_csv(E / "dataset/dataset_split.csv")
    overlap = man.merge(
        pe,
        left_on="sha256",
        right_on="raw_sha256",
        how="outer",
        suffixes=("_frozen", "_pe"),
        validate="1:1",
    )
    overlap.to_csv(S / "split_overlap.csv", index=False)
    files = [
        V2 / "events.csv",
        V2 / "manifest.csv",
        V7 / "inputs.csv",
        V8 / "event_predictions.csv",
        V8 / "seed_predictions.csv.gz",
        V8 / "checkpoints/final/normalization.json",
        *V8.glob("checkpoints/final/M12*.npz"),
        N / "noise_model/diffimpact_ensemble.pt",
        *E.glob("section*/*.json"),
        *E.glob("section*/event_predictions.csv"),
        *E.glob("training/checkpoints/*.pt"),
        E / "dataset/dataset_split.csv",
        E / "cache/events.csv",
        R / "sim_real_pred_v1126/per_recording.csv",
        R / "pred_vs_real_v1126/pred_vs_real_metrics.csv",
        ROOT / "plots/result/comparison_summary.csv",
        E / "dataset/provenance.json",
        E / "training/training_config.json",
        V1 / "checkpoint_manifest.json",
        V1 / "preprocessing_config.json",
        V8 / "splits.csv",
        V8 / "weights.csv",
        D / "prediction_paths.py",
        *D.glob("frozen_evaluation*/**/*.py"),
    ]
    pd.DataFrame(
        [dict(path=str(f.relative_to(ROOT)), sha256=sha(f)) for f in sorted(set(files)) if f.exists()]
    ).to_csv(S / "input_sha256.csv", index=False)


def publish(figures_only, jobs):
    if (
        not figures_only
        and (V2 / "manifest.csv").exists()
        and (E / "dataset/dataset_split.csv").exists()
    ):
        provenance()
    status = []
    metrics = []
    checks = []
    tiles = []
    target = A / "presentation_figures"
    target.mkdir(exist_ok=True)
    for i in range(1, 7):
        root = directory(i)
        if not (root / "status.json").exists():
            continue
        state = meta(root / "status.json")
        status.append(state)
        if state["status"] == "BLOCKED":
            continue
        checks.append(pd.read_csv(root / "figure_checks.csv"))
        for f in sorted((root / "metrics").glob("*.csv")):
            if f.stem in ["events", "train", "representatives", "external", "pe_external"]:
                continue
            metrics.append(
                pd.read_csv(f, float_precision="round_trip").assign(experiment=i, table=f.stem)
            )
        # A fresh checkout only has the slide selection for experiments not run here.
        if i not in jobs:
            continue
        for key in PICKS[i]:
            base = root / "figures" / key
            for ext in ("png", "pdf", "svg", "csv"):
                src = base.with_name(key + ("_ppt" if ext != "csv" else "") + "." + ext)
                shutil.copyfile(src, target / f"{i:02}_{key}.{ext}")
            tiles.append(base.with_suffix(".png"))
    pd.DataFrame(status).to_csv(S / "status.csv", index=False)
    if metrics:
        pd.concat(metrics, ignore_index=True).to_csv(S / "all_metrics.csv", index=False)
        pd.concat(checks, ignore_index=True).to_csv(S / "figure_checks.csv", index=False)
        if len(tiles) == sum(map(len, PICKS.values())):
            sheet(tiles, S / "figure_overview.png", 525, 2)
