#!/usr/bin/env python3
"""데이터 반복(iteration)마다 소음 모델의 예측 범위를 체크포인트로 남긴다.

반복 한 번 = 녹음 추가 → 재학습 → RL 표. 반복마다 iterations/<이름>/ 에 다음을 저장한다.

  manifest.json   이름, 날짜, 이전 반복, 메모, 실행 폴더, 데이터 폴더, 녹화 목록(학습/검증), RL 표 SHA-256
  coverage.json   예측 범위: 학습 데이터의 다리별 접촉 속도 v 분포(min, 1/5/50/95/99 백분위, max),
                  그 범위에서의 착지 한 발 예측 dB·dBA SPL·접촉 시간, 특징 12개의 1~99 백분위,
                  예측 곡선 (v 격자 → 다리별 착지 한 발 dBA SPL, 첫 발 Δ = 0)
  metrics.json    검증·학습 녹화 지표 (MSE, RMSE, R², MAE, 편향, 상관, 녹화 내 순위), 학습 상수 (τ0, A0/m),
                  pipeline summary.json 이 있으면 외부 평가·방향 점검·표 검증 결과
  table.pt/.json  이 반복의 RL 표 (go2_noise_aware/noise_model/diffimpact_ensemble.pt 로 쓰던 것)
  coverage.png    다리별: 학습 접촉 속도 분포 + 예측 곡선 (데이터 범위 음영, 범위 밖은 외삽)
  summary.md

명령
  snapshot   반복 체크포인트 만들기 (pipeline.py --iteration 이 자동으로 부름)
  eval-new   새 녹음을 학습에 넣기 전에 반복 모델로 평가: 실측 vs 예측 + 새 착지가 범위 밖인 비율
  report     모든 반복을 비교: iterations/history.{csv,md,png}

  python3 iteration.py snapshot --name iter0 --note "baseline 정책, 녹화 30개" \\
      --runs runs/v1126_phys_nostoch_s0 runs/v1126_phys_nostoch_s1 runs/v1126_phys_nostoch_s2 \\
      --data data/touchdown_v1126 --table runs/pipeline_v1126/phys_nostoch_ensemble.pt \\
      --pipeline-summary runs/pipeline_v1126/summary.json
  python3 iteration.py eval-new --iter iter0 --data data/touchdown_quiet1127 --name quiet1127
  python3 iteration.py report
"""
import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'locomotion_rl'))
import train_diffimpact as T  # noqa: E402
from go2_noise_aware.noise_model.diffimpact import DiffImpactNoiseModel, SPL_OFFSET_DB  # noqa: E402

ITER_ROOT = HERE / 'iterations'
LEGS = ('FR', 'FL', 'RR', 'RL')
PCTS = (1, 5, 50, 95, 99)
V_GRID = np.round(np.linspace(0.02, 1.5, 75), 4)          # 예측 곡선 접촉 속도 격자 [m/s]
PY = sys.executable


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return dict(n=0)
    out = dict(n=int(len(x)), min=float(x.min()), max=float(x.max()), mean=float(x.mean()))
    out.update({f'p{p}': float(v) for p, v in zip(PCTS, np.percentile(x, PCTS))})
    return out


def contact_speed(d, nm):
    """세트 (G, 2) 발별 접촉 속도 v = −(foot_vz_pre + body_vz_pre) [m/s], 표 모델과 같은 정의."""
    i, j = nm.v_idx
    return -(d['feats'][..., i] + d['feats'][..., j])


def foot_predictions(nm, d):
    G, F = len(d['td']), len(nm.features)
    x = torch.tensor(d['feats'].reshape(-1, F))
    legs = torch.tensor(d['legs'].reshape(-1))
    off = torch.tensor(np.abs(d['td'] - d['td'].min(1, keepdims=True)).reshape(-1))
    out = nm.foot_energy(x, legs, off)
    return {k: out[k].numpy().reshape(G, 2) for k in ('db', 'db_spl', 'tau_ms', 'energy')}


def prediction_curve(nm):
    """다리별 v 격자 → 착지 한 발 예측 (첫 발 Δ = 0). 다른 특징은 계산에 쓰지 않으므로 0."""
    i, j = nm.v_idx
    curves = {}
    for L, name in enumerate(LEGS):
        x = torch.zeros(len(V_GRID), len(nm.features))
        x[:, i] = -torch.tensor(V_GRID, dtype=torch.float32)
        out = nm.foot_energy(x, torch.full((len(V_GRID),), L), torch.zeros(len(V_GRID)))
        curves[name] = dict(db_spl=out['db_spl'].numpy().round(3).tolist(), tau_ms=out['tau_ms'].numpy().round(4).tolist())
    return dict(v=V_GRID.tolist(), delta_s=0.0, legs=curves)


def learned_constants(nm):
    tau0 = (nm.tau_min + nm.tau_span * torch.sigmoid(nm.tau_raw)) * 1e3
    a0m = torch.exp(nm.logA0 - nm.log_m)
    return {name: dict(tau0_ms=float(tau0[:, k].mean()), a0_over_m=float(a0m[:, k].mean()),
                       alpha=float(nm.alpha[:, k].mean()), beta=float(nm.beta[:, k].mean()))
            for k, name in enumerate(LEGS)}


def set_metrics(real, pred, rec):
    real, pred = np.asarray(real, float), np.asarray(pred, float)
    e = pred - real
    mse = float(np.mean(e ** 2))
    return dict(n=int(len(real)), n_recordings=int(len(set(rec))), mse_db2=mse, rmse_db=float(np.sqrt(mse)),
                mae_db=float(np.abs(e).mean()), bias_db=float(e.mean()),
                r2=float(1 - np.sum(e ** 2) / np.sum((real - real.mean()) ** 2)),
                pearson=float(np.corrcoef(real, pred)[0, 1]),
                within_rec_spearman=float(T.within_spearman(pred, real, np.asarray(rec))))


def run_eval_external(runs, data_dir, name):
    """eval_external.py 로 세트별 실측·예측 레벨 CSV 를 만든다 (pairs_real.npz 와 같은 순서)."""
    out = f'eval_iter_{name}'
    subprocess.run([PY, '-W', 'ignore', 'eval_external.py', *map(str, runs), '--data', str(data_dir), '--name', name,
                    '--out-name', out], cwd=HERE, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return data_dir / out / f'external_{name}.csv'


def load_eval(csv, d):
    import pandas as pd
    e = pd.read_csv(csv)
    rec = np.char.add(np.char.add(d['dataset'], '/'), d['trial'])
    if len(e) != len(rec) or not (e.rec.values == rec).all():
        raise SystemExit(f'{csv}: pairs_real.npz 와 순서가 다릅니다.')
    return e


def coverage_figure(path, title, v_by_leg, curve, ranges, new_v=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': ['DejaVu Sans'], 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e6e6e6', 'axes.axisbelow': True, 'figure.dpi': 150})
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    v = np.array(curve['v'])
    for ax, leg in zip(axs.flat, LEGS):
        r = ranges[leg]
        y = np.array(curve['legs'][leg]['db_spl'])
        inside = (v >= r['p1']) & (v <= r['p99'])
        ax.plot(v, y, '--', color='#257de0', lw=1.5, label='prediction, extrapolated by physics law (outside training p1–p99)')
        ax.plot(v[inside], y[inside], '-', color='#257de0', lw=2.5, label='prediction within training data (p1–p99)')
        ax2 = ax.twinx()
        bins = np.linspace(0, v.max(), 40)
        ax2.hist(v_by_leg[leg], bins=bins, color='#666666', alpha=0.35, label='training touchdowns')
        if new_v is not None:
            ax2.hist(new_v[leg], bins=bins, histtype='step', color='#f47230', lw=2, label='new touchdowns')
        ax2.set_yticks([]); ax2.grid(False)
        ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)   # 곡선을 막대 위에
        ax.set_title(f'{leg}  ·  v range p1–p99 {r["p1"]:.2f}–{r["p99"]:.2f} m/s (n={r["n"]})', loc='left', fontsize=10)
    for ax in axs[-1]:
        ax.set_xlabel('Contact speed v [m/s]\n(downward foot speed just before touchdown, not walking speed)', fontsize=9)
    for ax in axs[:, 0]:
        ax.set_ylabel('Predicted single-foot noise [dBA SPL]')
    h1, l1 = axs[0, 0].get_legend_handles_labels()
    handles = h1 + [plt.Rectangle((0, 0), 1, 1, color='#666666', alpha=0.35)]
    labels = l1 + ['training touchdowns (histogram)']
    if new_v is not None:
        handles.append(plt.Line2D([], [], color='#f47230', lw=2)); labels.append('new touchdowns (histogram)')
    fig.suptitle(title, x=0.0, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def snapshot(a):
    out = ITER_ROOT / a.name
    if out.exists() and not a.overwrite:
        raise SystemExit(f'{out} 가 이미 있습니다. --overwrite 로 덮어쓰기.')
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r).resolve() for r in a.runs]
    data_dir = Path(a.data).resolve()
    nm = DiffImpactNoiseModel(a.table)
    d = T.load_pairs(data_dir / 'pairs_real.npz', features=nm.features)
    val = {tuple(v) for v in T.run_val_trials(runs[0])}
    is_val = np.array([(ds, tr) in val for ds, tr in zip(d['dataset'], d['trial'])])
    v = contact_speed(d, nm)
    pr = foot_predictions(nm, d)
    legs = d['legs']

    def recs(mask):
        return sorted({f'{ds}/{tr}' for ds, tr, m in zip(d['dataset'], d['trial'], mask) if m})

    cov = dict(definition='v = −(foot_vz_pre + body_vz_pre) [m/s], 착지 직전 10 ms 평균; 예측 = 착지 한 발 A-가중 0~80 ms',
               spl_offset_db=SPL_OFFSET_DB, splits={})
    for split, m in (('train', ~is_val), ('val', is_val), ('all', np.ones_like(is_val))):
        s = {}
        for k, leg in enumerate(LEGS):
            sel = (legs == k) & m[:, None]
            s[leg] = dict(contact_speed=stats(v[sel]), pred_db_spl=stats(pr['db_spl'][sel]), tau_ms=stats(pr['tau_ms'][sel]))
        sel = m[:, None] & np.ones_like(legs, bool)
        s['all_legs'] = dict(contact_speed=stats(v[sel]), pred_db_spl=stats(pr['db_spl'][sel]))
        cov['splits'][split] = s
    tr = ~is_val
    flat = d['feats'][tr].reshape(-1, len(nm.features))
    cov['features_train_p1_p99'] = {f: [float(np.percentile(flat[:, k], 1)), float(np.percentile(flat[:, k], 99))]
                                    for k, f in enumerate(nm.features)}
    cov['prediction_curve'] = prediction_curve(nm)
    (out / 'coverage.json').write_text(json.dumps(cov, indent=1, ensure_ascii=False))

    csv = Path(a.eval_csv) if a.eval_csv else run_eval_external(runs, data_dir, a.name)
    e = load_eval(csv, d)
    rec = e.rec.values
    met = dict(eval_csv=str(csv), level='세트 A-가중 0~80 ms (배경 포함), dB re FS² (+118 = dBA SPL)',
               val=set_metrics(e.realA80[is_val], e.predA80[is_val], rec[is_val]),
               train=set_metrics(e.realA80[tr], e.predA80[tr], rec[tr]),
               learned=learned_constants(nm))
    met['val_by_recording'] = {r: set_metrics(e.realA80[rec == r], e.predA80[rec == r], rec[rec == r]) for r in sorted(set(rec[is_val]))}
    if a.pipeline_summary:
        ps = json.loads(Path(a.pipeline_summary).read_text())
        met['pipeline'] = {k: v_ for k, v_ in ps.items() if k.startswith('external') or k in ('directions', 'export')}
    (out / 'metrics.json').write_text(json.dumps(met, indent=1, ensure_ascii=False))

    shutil.copy2(a.table, out / 'table.pt')
    tj = Path(a.table).with_suffix('.json')
    if tj.exists():
        shutil.copy2(tj, out / 'table.json')
    man = dict(name=a.name, created=dt.datetime.now().isoformat(timespec='seconds'), parent=a.parent, note=a.note,
               runs=[str(r) for r in runs], data=str(data_dir), table_source=str(Path(a.table).resolve()),
               table_sha256=sha256(out / 'table.pt'),
               n_sets=dict(train=int(tr.sum()), val=int(is_val.sum())),
               recordings=dict(train=recs(tr), val=recs(is_val)))
    (out / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False))

    vb = {leg: v[(legs == k) & tr[:, None]] for k, leg in enumerate(LEGS)}
    ranges = {leg: cov['splits']['train'][leg]['contact_speed'] for leg in LEGS}
    coverage_figure(out / 'coverage.png', f'{a.name}: prediction range (training data {tr.sum()} sets, '
                    f'{len(man["recordings"]["train"])} recordings)', vb, cov['prediction_curve'], ranges)
    write_summary(out, man, cov, met)
    print((out / 'summary.md').read_text())


def write_summary(out, man, cov, met):
    f = lambda x: f'{x:.2f}'
    L = [f'# 반복 {man["name"]}', '',
         f'- 날짜: {man["created"]}, 이전 반복: {man["parent"] or "–"}', f'- 메모: {man["note"] or "–"}',
         f'- 학습 {man["n_sets"]["train"]}세트 / 녹화 {len(man["recordings"]["train"])}개, '
         f'검증 {man["n_sets"]["val"]}세트 / 녹화 {len(man["recordings"]["val"])}개',
         f'- RL 표 SHA-256: `{man["table_sha256"][:16]}…`', '',
         '## 예측 범위 (학습 데이터)', '',
         '| 다리 | 접촉 속도 v [m/s] min / p1 / p50 / p99 / max | 착지 한 발 예측 [dBA SPL] p1 / p50 / p99 | 접촉 시간 [ms] p1 / p99 |',
         '|---|---|---|---|']
    for leg in LEGS:
        c = cov['splits']['train'][leg]
        v, y, t = c['contact_speed'], c['pred_db_spl'], c['tau_ms']
        L.append(f'| {leg} | {f(v["min"])} / {f(v["p1"])} / {f(v["p50"])} / {f(v["p99"])} / {f(v["max"])} | '
                 f'{f(y["p1"])} / {f(y["p50"])} / {f(y["p99"])} | {f(t["p1"])} / {f(t["p99"])} |')
    L += ['', '범위(p1~p99) 밖의 접촉 속도는 물리 법칙(A ∝ v, τ ∝ v^−0.2)으로 외삽합니다. 그림: `coverage.png`', '',
          '## 지표 (세트 A-가중 0~80 ms)', '', '| 구분 | n | MSE [dB²] | RMSE | R² | MAE | 편향 | 상관 | 녹화 내 순위 |',
          '|---|---|---|---|---|---|---|---|---|']
    for k in ('val', 'train'):
        m = met[k]
        L.append(f'| {k} | {m["n"]} | {f(m["mse_db2"])} | {f(m["rmse_db"])} | {f(m["r2"])} | {f(m["mae_db"])} | '
                 f'{m["bias_db"]:+.2f} | {f(m["pearson"])} | {f(m["within_rec_spearman"])} |')
    L += ['', '## 학습 상수', '', '| 다리 | τ0 [ms] | A0/m | α | β |', '|---|---|---|---|---|']
    for leg, c in met['learned'].items():
        L.append(f'| {leg} | {f(c["tau0_ms"])} | {f(c["a0_over_m"])} | {f(c["alpha"])} | {f(c["beta"])} |')
    if 'pipeline' in met:
        L += ['', '## pipeline 결과', '', '```', json.dumps(met['pipeline'], indent=1, ensure_ascii=False), '```']
    (out / 'summary.md').write_text('\n'.join(L) + '\n')


def eval_new(a):
    it = ITER_ROOT / a.iter
    man = json.loads((it / 'manifest.json').read_text())
    cov = json.loads((it / 'coverage.json').read_text())
    data_dir = Path(a.data).resolve()
    out = it / 'eval_new' / a.name
    out.mkdir(parents=True, exist_ok=True)
    nm = DiffImpactNoiseModel(it / 'table.pt')
    d = T.load_pairs(data_dir / 'pairs_real.npz', features=nm.features)
    v = contact_speed(d, nm)
    legs = d['legs']
    res = dict(iteration=a.iter, data=str(data_dir), created=dt.datetime.now().isoformat(timespec='seconds'), coverage={})
    new_v = {}
    for k, leg in enumerate(LEGS):
        r = cov['splits']['train'][leg]['contact_speed']
        x = v[legs == k]
        new_v[leg] = x
        res['coverage'][leg] = dict(new_contact_speed=stats(x), iter_range_p1_p99=[r['p1'], r['p99']],
                                    below_p1=float((x < r['p1']).mean()) if len(x) else None,
                                    above_p99=float((x > r['p99']).mean()) if len(x) else None,
                                    below_min=float((x < r['min']).mean()) if len(x) else None)
    csv = run_eval_external([Path(r) for r in man['runs']], data_dir, f'{a.iter}_{a.name}')
    e = load_eval(csv, d)
    rec = e.rec.values
    res['eval_csv'] = str(csv)
    res['all'] = set_metrics(e.realA80, e.predA80, rec)
    res['by_recording'] = {r: dict(**set_metrics(e.realA80[rec == r], e.predA80[rec == r], rec[rec == r]),
                                   real_median_db_spl=float(np.median(e.realA80[rec == r]) + SPL_OFFSET_DB),
                                   pred_median_db_spl=float(np.median(e.predA80[rec == r]) + SPL_OFFSET_DB))
                           for r in sorted(set(rec))}
    (out / 'eval.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    ranges = {leg: cov['splits']['train'][leg]['contact_speed'] for leg in LEGS}
    vb = {leg: np.array([]) for leg in LEGS}
    coverage_figure(out / 'coverage_new.png', f'{a.iter} model on new data "{a.name}" ({len(d["td"])} sets) — '
                    f'solid line = {a.iter} training range', vb, cov['prediction_curve'], ranges, new_v=new_v)
    f = lambda x: f'{x:.2f}'
    L = [f'# {a.iter} 모델로 새 데이터 평가: {a.name}', '', f'- 데이터: `{data_dir}` ({len(d["td"])}세트)', '',
         '## 새 착지가 학습 범위 밖인 비율', '', '| 다리 | 새 v p1 / p50 / p99 | 반복 범위 p1–p99 | p1 아래 | p99 위 |', '|---|---|---|---|---|']
    for leg in LEGS:
        c = res['coverage'][leg]
        s = c['new_contact_speed']
        if not s.get('n'):
            L.append(f'| {leg} | – | – | – | – |'); continue
        L.append(f'| {leg} | {f(s["p1"])} / {f(s["p50"])} / {f(s["p99"])} | {f(c["iter_range_p1_p99"][0])}–{f(c["iter_range_p1_p99"][1])} | '
                 f'{c["below_p1"]:.0%} | {c["above_p99"]:.0%} |')
    m = res['all']
    L += ['', '## 실측 vs 예측 (세트 A-가중 0~80 ms)', '',
          f'전체 {m["n"]}세트: MSE {f(m["mse_db2"])} dB², RMSE {f(m["rmse_db"])} dB, R² {f(m["r2"])}, 편향 {m["bias_db"]:+.2f} dB, '
          f'녹화 내 순위 {f(m["within_rec_spearman"])}', '',
          '| 녹화 | n | 실측 중앙값 [dBA] | 예측 중앙값 [dBA] | RMSE | 편향 |', '|---|---|---|---|---|---|']
    for r, b in res['by_recording'].items():
        L.append(f'| {r} | {b["n"]} | {b["real_median_db_spl"]:.1f} | {b["pred_median_db_spl"]:.1f} | {f(b["rmse_db"])} | {b["bias_db"]:+.2f} |')
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print((out / 'summary.md').read_text())


def report(a):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    its = []
    for m in sorted(ITER_ROOT.glob('*/manifest.json')):
        man = json.loads(m.read_text())
        its.append((man, json.loads((m.parent / 'coverage.json').read_text()), json.loads((m.parent / 'metrics.json').read_text())))
    if not its:
        raise SystemExit('반복 체크포인트가 없습니다.')
    its.sort(key=lambda t: t[0]['created'])
    rows = []
    for man, cov, met in its:
        row = dict(iteration=man['name'], created=man['created'], parent=man['parent'],
                   train_sets=man['n_sets']['train'], train_recordings=len(man['recordings']['train']),
                   val_sets=man['n_sets']['val'], table_sha256=man['table_sha256'][:16])
        for leg in LEGS + ('all_legs',):
            c = cov['splits']['train'][leg]['contact_speed']
            y = cov['splits']['train'][leg]['pred_db_spl']
            row.update({f'{leg}_v_min': c['min'], f'{leg}_v_p1': c['p1'], f'{leg}_v_p99': c['p99'], f'{leg}_v_max': c['max'],
                        f'{leg}_dba_p1': y['p1'], f'{leg}_dba_p99': y['p99']})
        for k in ('val', 'train'):
            row.update({f'{k}_{q}': met[k][q] for q in ('rmse_db', 'r2', 'bias_db', 'within_rec_spearman')})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(ITER_ROOT / 'history.csv', index=False)
    f = lambda x: f'{x:.2f}'
    L = ['# 소음 모델 반복 기록', '', '| 반복 | 날짜 | 학습 세트 / 녹화 | 접촉 속도 범위 p1–p99 [m/s] (4다리) | 예측 범위 [dBA] p1–p99 | 검증 RMSE / R² / 편향 / 순위 |',
         '|---|---|---|---|---|---|']
    for r in rows:
        L.append(f'| {r["iteration"]} | {r["created"][:10]} | {r["train_sets"]} / {r["train_recordings"]} | '
                 f'{f(r["all_legs_v_p1"])}–{f(r["all_legs_v_p99"])} (min {f(r["all_legs_v_min"])}) | '
                 f'{f(r["all_legs_dba_p1"])}–{f(r["all_legs_dba_p99"])} | '
                 f'{f(r["val_rmse_db"])} / {f(r["val_r2"])} / {r["val_bias_db"]:+.2f} / {f(r["val_within_rec_spearman"])} |')
    L += ['', '다리별 값과 학습 지표는 `history.csv`, 그림은 `history.png`.']
    (ITER_ROOT / 'history.md').write_text('\n'.join(L) + '\n')

    plt.rcParams.update({'font.family': ['DejaVu Sans'], 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e6e6e6', 'axes.axisbelow': True, 'figure.dpi': 150})
    fig, axs = plt.subplots(1, 4, figsize=(14, 0.6 * len(rows) + 2.2), sharey=True)
    names = [r['iteration'] for r in rows]
    yy = np.arange(len(rows))[::-1]
    for ax, leg in zip(axs, LEGS):
        lo = [r[f'{leg}_v_p1'] for r in rows]; hi = [r[f'{leg}_v_p99'] for r in rows]
        mn = [r[f'{leg}_v_min'] for r in rows]; mx = [r[f'{leg}_v_max'] for r in rows]
        ax.hlines(yy, mn, mx, color='#9dc8f7', lw=2, label='min–max')
        ax.hlines(yy, lo, hi, color='#257de0', lw=7, label='p1–p99')
        ax.set_title(leg, loc='left'); ax.set_xlabel('Contact speed v [m/s]\n(downward foot speed at touchdown)', fontsize=9)
    axs[0].set_yticks(yy); axs[0].set_yticklabels(names)
    axs[-1].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('Training-data contact-speed range per iteration (prediction is data-backed inside, extrapolated outside)',
                 x=0.0, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(ITER_ROOT / 'history.png', bbox_inches='tight')
    plt.close(fig)
    print((ITER_ROOT / 'history.md').read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snapshot')
    s.add_argument('--name', required=True)
    s.add_argument('--runs', nargs='+', required=True, type=Path)
    s.add_argument('--data', required=True, type=Path, help='학습 데이터 폴더 (pairs_real.npz)')
    s.add_argument('--table', required=True, type=Path, help='이 반복의 RL 표 (.pt)')
    s.add_argument('--eval-csv', type=Path, default=None, help='eval_external.py CSV (없으면 새로 계산)')
    s.add_argument('--pipeline-summary', type=Path, default=None)
    s.add_argument('--parent', default=None, help='이전 반복 이름')
    s.add_argument('--note', default='')
    s.add_argument('--overwrite', action='store_true')
    e = sub.add_parser('eval-new')
    e.add_argument('--iter', required=True)
    e.add_argument('--data', required=True, type=Path, help='새 데이터 폴더 (pairs_real.npz)')
    e.add_argument('--name', required=True)
    sub.add_parser('report')
    a = p.parse_args()
    {'snapshot': snapshot, 'eval-new': eval_new, 'report': report}[a.cmd](a)


if __name__ == '__main__':
    main()
