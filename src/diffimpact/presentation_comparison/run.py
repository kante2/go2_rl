"""Render release-specific comparison/figures trees from existing measured and predicted dBA."""

from data import *
from charts import *
import argparse, json, shutil, os, re
from PIL import Image
from scipy.stats import spearmanr


def csv(d, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(p, index=False, encoding="utf-8-sig")


def tables(dd, out, rep):
    csv(dd, out / "measured_vs_predicted.csv")
    for k, f in [("RL", "rl_walking"), ("Controller", "controller_test")]:
        csv(dd[dd.policy == k], out / (f + "_measured_vs_predicted.csv"))
    csv(rec_metrics(dd), out / "recording_metrics.csv")
    csv(dd[dd[RID].isin(rep[RID])], out / "representative_timeseries.csv")
    csv(
        pd.DataFrame(
            [
                dict(policy=k, motion=motion, **metrics(g))
                for (k, motion), g in dd.groupby(["policy", "motion"])
            ]
        ),
        out / "motion_metrics.csv",
    )
    csv(
        pd.DataFrame([dict(policy=k, **metrics(g)) for k, g in dd.groupby("policy")]),
        out / "summary.csv",
    )


def build(dest):
    d, ref, audit, hashes = inputs()
    rep = choose(d)
    csv(d, dest / "all_models.csv")
    csv(audit, dest / "version_audit.csv")
    csv(rep, dest / "representatives.csv")
    csv(ref[[c for c in KEYS if c != ID] + [Z, "error_db"]], dest / "reference_separate_fit.csv")
    csv(
        pd.DataFrame([dict(policy=k, **metrics(g)) for k, g in ref.groupby("policy")]),
        dest / "reference_summary.csv",
    )
    (dest / "sources.json").write_text(json.dumps(hashes, indent=2) + "\n")
    overview(d, dest / "figures")
    distribution(d, dest / "figures")
    summary = []
    for m in ALL:
        print("Rendering", m, flush=True)
        u = selected(d, m)
        where = dest / "models" / m
        tables(u, where, rep)
        for k in LABELS:
            summary.append(dict(model=m, policy=k, **metrics(u[u.policy == k])))
        folder = where / "figures"
        scatter(u, m, folder)
        timeseries(u, m, folder, rep)
        if m in MAIN.values():
            for src in (dest / "figures").glob("A_*"):
                shutil.copyfile(src, folder / src.name)
            t = pd.DataFrame([r for k in LABELS for r in intervals(u[u.policy == k])])
            csv(t, where / "performance_comparison.csv")
            performance(t, m, folder)
            motion(pd.read_csv(where / "motion_metrics.csv"), m, folder)
    csv(pd.DataFrame(summary), dest / "model_metrics.csv")
    print("Rendered all models", flush=True)


def export(dest, root):
    d, ref, audit, hashes = inputs()
    for i, m in MAIN.items():
        where = root / V[i].relative_to(PLOT) / "comparison"
        if where.exists() and any(where.iterdir()):
            raise FileExistsError(where)
        shutil.copytree(dest / "models" / m, where, dirs_exist_ok=True)
        csv(d[KEYS + MODELS[i]], where / "all_available_predictions.csv")
        label = "Ver." + str(i)
        model_links = []
        if len(MODELS[i]) > 1:
            for k in MODELS[i]:
                if k == m:
                    continue
                sub = where / "models" / k
                sub.mkdir(parents=True, exist_ok=True)
                for src in (dest / "models" / k / "figures").glob("[BC]_*"):
                    shutil.copyfile(src, sub / src.name)
                model_links.append(f"[{k}](models/{k}/B_cross_policy_prediction.png)")
        html = f"""# {label} · {m} · {NAMES[m]}

[실측과 예측 산점도](figures/B_cross_policy_prediction.png) · [대표 녹화 시계열](figures/C_representative_timeseries.png) · [PNG, PDF, SVG 전체](figures)

[RL Walking 155쌍](rl_walking_measured_vs_predicted.csv) · [Controller Test 2,107쌍](controller_test_measured_vs_predicted.csv) · [모델별 예측값](all_available_predictions.csv) · [요약](summary.csv)

첫 착지 기준 0~80 ms A 가중 레벨이며 배경 포함이다. measured_dba는 실측, predicted_dba는 {m}의 예측, error_db는 예측−실측이다. 학습 녹화는 제외했다. 대표 녹화는 v3의 M0 녹화별 MAE 중앙값에 가장 가까운 사례로 고정했다.

"""
        if model_links:
            html += "같은 버전의 추가 산점도  " + " · ".join(model_links) + "\n"
        if i == 5:
            html += "v5 원 검출기의 첫 접촉 기준 실측값에 v1의 M0를 연결했다. 단독 검출, 단절을 병합한 관측과 앞발 기준 실측에는 새 예측을 부여하지 않았다.\n"
        if i == 6:
            html += "v6의 original만 포함했다. front와 bridge20은 M0가 없어 제외했다.\n"
        if i in [1, 2, 5, 6]:
            html += "v1·v2·v5·v6은 동일한 M0 및 동일한 원 검증 표본이다. 독립적인 반복 실험으로 집계할 수 없다.\n"
        (where / "README.md").write_text(html)


def verify(dest, root):
    d, ref, audit, hashes = inputs()
    assert hashes == json.loads((dest / "sources.json").read_text())
    n = 0
    for i, m in MAIN.items():
        where = root / V[i].relative_to(PLOT) / "comparison"
        x = pd.read_csv(where / "measured_vs_predicted.csv")
        assert x[ID].equals(d[ID]) and x.model.eq(m).all()
        np.testing.assert_allclose(x[Z], d[m], atol=1e-9, rtol=0)
        np.testing.assert_allclose(x[Y], d[Y], atol=1e-9, rtol=0)
        np.testing.assert_allclose(x.error_db, x[Z] - x[Y], atol=1e-10)
        for k, f in [("RL", "rl_walking"), ("Controller", "controller_test")]:
            one = pd.read_csv(where / (f + "_measured_vs_predicted.csv"))
            assert one[ID].equals(x[x.policy == k][ID].reset_index(drop=True))
            r = pd.read_csv(where / "summary.csv").set_index("policy").loc[k]
            e = one[Z] - one[Y]
            np.testing.assert_allclose(
                [r.mae_db, r.rmse_db, r.spearman_rho, r.r2],
                [
                    abs(e).mean(),
                    np.sqrt((e**2).mean()),
                    spearmanr(one[Y], one[Z]).statistic,
                    1 - (e**2).sum() / ((one[Y] - one[Y].mean()) ** 2).sum(),
                ],
            )
        for stem in FILES:
            path = where / "figures" / stem
            with Image.open(path.with_suffix(".png")) as img:
                assert min(img.info["dpi"]) > 299
                img.verify()
            assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
            assert "<svg" in path.with_suffix(".svg").read_text()[:1000]
            n += 1
        for link in re.findall(r"\]\(([^)]+)\)", (where / "README.md").read_text()):
            assert (where / link).exists()
    for m in ALL:
        u = pd.read_csv(dest / "models" / m / "measured_vs_predicted.csv")
        np.testing.assert_allclose(u[Z], d[m], atol=1e-9, rtol=0)
    (dest / "verification.json").write_text(
        json.dumps(
            dict(
                status="passed",
                version_figure_sets=n,
                models=ALL,
                shared_pairs=len(d),
                recordings=d[RID].nunique(),
                reference_rl=int((ref.policy == "RL").sum()),
                input_hashes_checked=len(hashes),
                bootstrap_repetitions=5000,
                seed=1026,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Validation passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["all", "verify"])
    ap.add_argument("--root", type=Path, default=PLOT)
    args = ap.parse_args()
    root = args.root.resolve()
    dest = root / DEST.relative_to(PLOT)
    if args.action == "all":
        for path in [dest, *[root / f.relative_to(PLOT) / "comparison" for f in V.values()]]:
            if path.exists() and any(path.iterdir()):
                raise FileExistsError(path)
        build(dest)
        export(dest, root)
    verify(dest, root)
    if args.action == "all":
        from package_figures import pack

        pack(dest)
