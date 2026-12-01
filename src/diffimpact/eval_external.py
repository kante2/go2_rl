#!/usr/bin/env python3
"""학습에 쓰지 않은 외부 녹화(예: 1104 sport mode)에 학습된 DiffImpact 를 그대로 적용해 평가.

같은 추출 파이프라인(extract_touchdowns → make_pairs)으로 만든 pairs_real.npz 를 받아,
실행의 특징 정규화(feat_mu/sd)로 바꿔 예측한다. 재학습·보정 없음.
  - 세트별 A-가중 0~80 ms 레벨: 실측 vs 예측(실현값 8회 평균, 배경 포함) → MAE / 편향 / 상관
  - 녹화 안 순위 상관 (보상값 = 배경 제외 기대 에너지) vs QuietPaw 비용
  - 녹화(=속도)별 중앙값: 속도에 따른 경향을 따라가는지
  - 배경: 착지 전(-20~-5 ms) A-가중 레벨 실측 vs 모델 배경
  - 입력 범위: 학습 세트 1~99 백분위 밖 비율 (분포 밖 정도)
출력: <out>/external_<이름>.csv (세트별), <out>/external_summary.json, <out>/external_eval.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_diffimpact as T          # noqa: E402
from diffimpact_model import DiffImpact  # noqa: E402


def load_run(run, dev):
    ck = torch.load(run / 'model_feat.pt', weights_only=False, map_location=dev)
    T.FEATURES = list(ck['features'])
    model = DiffImpact(**ck['config']).to(dev); T.load_state(model, ck['state']); model.eval()
    return ck, model


def predict(run, d_raw, dev, draws=8, clip=False, no_clip=()):
    ck, model = load_run(run, dev)
    d = T.load_pairs(d_raw, features=list(ck['features']))
    d['audio'] = d['audio'][:, :model.N]                              # 짧은 창(--post-ms)으로 학습한 모델이면 그 길이로
    raw_feats = d['feats'].copy()
    if clip:                                                          # 보상 모듈과 같은 입력 클리핑: 학습 1~99 백분위
        lo, hi = train_ranges(run, list(ck['features']))
        for f in no_clip:                                             # 이 특징은 자르지 않음 (물리 법칙 외삽 확인용)
            k = list(ck['features']).index(f); lo[k], hi[k] = -np.inf, np.inf
        d['feats'] = np.clip(d['feats'], lo, hi).astype(np.float32)
    d['feats'] = ((d['feats'] - ck['feat_mu']) / ck['feat_sd']).astype(np.float32)
    ev = T.evaluate(model, d, dev, use_feats=True, draws=draws)
    pred = T.predicted_level(model, ev['samples'], weighting='A')
    with torch.no_grad():
        Td = T.to_dev(d, dev)
        o = model(Td['td'], Td['legs'], None, Td['feats'], jitter=False)
        reward = 10 * np.log10(model.impact_energy(o, weighting='A').cpu().numpy() + 1e-20)
        bg = 10 * np.log10(float(model.background_energy('A')))
    return d, raw_feats, pred, reward, bg, model, ck


def train_ranges(run, features):
    """학습 세트 특징의 1~99 백분위 (실행의 데이터 폴더, 검증 녹화 제외)."""
    data = T.run_data_dir(run)
    d = T.load_pairs(data / 'pairs_real.npz', features=features)
    vt = set(T.run_val_trials(run))
    tr = np.array([(a, b) not in vt for a, b in zip(d['dataset'], d['trial'])])
    x = d['feats'][tr].reshape(-1, len(features))
    return np.percentile(x, 1, 0), np.percentile(x, 99, 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path, help='실행 폴더들 (여러 시드면 앙상블 평균도 계산)')
    p.add_argument('--data', type=Path, required=True, help='외부 데이터 폴더 (pairs_real.npz)')
    p.add_argument('--name', default='external')
    p.add_argument('--clip', action='store_true', help='입력 특징을 학습 범위(1~99 백분위)로 클리핑')
    p.add_argument('--no-clip', nargs='*', default=[], help='--clip 이어도 자르지 않을 특징 (예: foot_vz_pre body_vz_pre)')
    p.add_argument('--out-name', default=None, help='출력 폴더 이름 (기본 eval / eval_clip)')
    a = p.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = a.data / (a.out_name or ('eval_clip' if a.clip else 'eval')); out_dir.mkdir(parents=True, exist_ok=True)

    preds, rewards, bgs = [], [], []
    for r in a.runs:
        d, raw_feats, pr, rw, bg, model, ck = predict(r, a.data / 'pairs_real.npz', dev, clip=a.clip, no_clip=a.no_clip)
        preds.append(pr); rewards.append(rw); bgs.append(bg)
    feats = list(ck['features'])
    ns = argparse.Namespace(pre=d['pre'], fs=d['fs'])
    real = T.level_window(d['audio'], ns, weighting='A')
    pre_real = T.level_window(d['audio'], ns, window=(-.02, -.005), weighting='A')
    rec = np.char.add(np.char.add(d['dataset'], '/'), d['trial'])
    df = pd.DataFrame(dict(rec=rec, trial=d['trial'], speed=[t.split('_')[0] for t in d['trial']],
                           diagonal=d['diagonal'], realA80=real, pre_realA=pre_real,
                           predA80=np.mean(preds, 0), reward=np.mean(rewards, 0), qp=d.get('qp', np.nan)))
    for k, r in enumerate(a.runs):
        df[f'predA80_{k}'] = preds[k]
    # 충격음만: 착지 창 파워 − 같은 세트 착지 전 파워 (음수면 NaN)
    diff = 10 ** (df.realA80 / 10) - 10 ** (df.pre_realA / 10)
    df['imp_realA80'] = np.where(diff > 0, 10 * np.log10(np.maximum(diff, 1e-30)), np.nan)
    df.to_csv(out_dir / f'external_{a.name}.csv', index=False, float_format='%.4g')

    def metrics(pred, rw):
        e = pred - df.realA80
        return dict(A80_mae_db=float(e.abs().mean()), A80_bias_db=float(e.mean()),
                    A80_pearson=float(np.corrcoef(pred, df.realA80)[0, 1]),
                    within_rec_spearman=T.within_spearman(rw, df.realA80, df.rec),
                    rec_median_pearson=float(np.corrcoef(df.assign(p=pred).groupby('rec').p.median(),
                                                         df.groupby('rec').realA80.median())[0, 1]))
    summ = dict(n_sets=len(df), n_recordings=int(df.rec.nunique()),
                per_seed={r.name: metrics(preds[k], rewards[k]) for k, r in enumerate(a.runs)},
                ensemble=metrics(df.predA80, df.reward),
                quietpaw_within_rec_spearman=T.within_spearman(df.qp, df.realA80, df.rec) if df.qp.notna().all() else None,
                background=dict(model_A_db=float(np.mean(bgs)), measured_pre_A_db_median=float(df.pre_realA.median())))
    ok = df.imp_realA80.notna()
    summ['impact_only'] = dict(n=int(ok.sum()), bias_db=float((df.reward[ok] - df.imp_realA80[ok]).mean()),
                               mae_db=float((df.reward[ok] - df.imp_realA80[ok]).abs().mean()),
                               pearson=float(np.corrcoef(df.reward[ok], df.imp_realA80[ok])[0, 1]))
    lo, hi = train_ranges(a.runs[0], feats)
    x = raw_feats.reshape(-1, len(feats))
    summ['out_of_train_range_frac'] = {f: float(((x[:, k] < lo[k]) | (x[:, k] > hi[k])).mean()) for k, f in enumerate(feats)}
    by = df.groupby('speed').agg(n=('realA80', 'size'), real=('realA80', 'median'), pred=('predA80', 'median'),
                                 pre_real=('pre_realA', 'median'), reward=('reward', 'median'),
                                 imp_real=('imp_realA80', 'median'))
    summ['by_speed'] = by.round(2).to_dict('index')
    (out_dir / 'external_summary.json').write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    pd.set_option('display.width', 200)
    print(json.dumps({k: v for k, v in summ.items() if k != 'by_speed'}, indent=1, ensure_ascii=False))
    print(by.round(2).to_string())

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ('NotoSansCJK-Regular.ttc', 'NotoSansCJK-Bold.ttc'):
        fp = Path('/usr/share/fonts/opentype/noto') / f
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
    plt.rcParams['font.family'] = 'Noto Sans CJK JP'; plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    sp = sorted(df.speed.unique()); cmap = plt.get_cmap('viridis')
    for i, s in enumerate(sp):
        m = df.speed == s
        ax[0].scatter(df.realA80[m], df.predA80[m], s=5, alpha=.5, color=cmap(i / max(len(sp) - 1, 1)), label=f'{s} m/s')
    lim = [min(df.realA80.min(), df.predA80.min()) - 1, max(df.realA80.max(), df.predA80.max()) + 1]
    ax[0].plot(lim, lim, 'k--', lw=.8); ax[0].legend(fontsize=8, markerscale=3)
    e = summ['ensemble']
    ax[0].set_title(f"세트별 A-가중 0~80 ms · MAE {e['A80_mae_db']:.2f} dB · 편향 {e['A80_bias_db']:+.2f} · r {e['A80_pearson']:.2f}", fontsize=10)
    ax[0].set_xlabel('실측 [dB re FS²]'); ax[0].set_ylabel('예측 (시드 앙상블)')
    try:                                                              # 녹화 이름이 속도로 시작하면 속도 축, 아니면 순서
        xs = np.array([float(s) for s in by.index]); xlabel = '명령 속도 [m/s] (녹화 이름 앞부분)'
    except ValueError:
        xs = np.arange(len(by.index), dtype=float); xlabel = '녹화 묶음: ' + ', '.join(map(str, by.index))
    ax[1].plot(xs, by.real.to_numpy(), 'o-', label='실측 착지 0~80 ms'); ax[1].plot(xs, by.pred.to_numpy(), 's-', label='예측')
    ax[1].plot(xs, by.imp_real.to_numpy(), 'o--', color='tab:blue', alpha=.6, label='실측 − 배경 (충격음만)')
    ax[1].plot(xs, by.reward.to_numpy(), 's--', color='tab:orange', alpha=.6, label='예측 보상값 (배경 제외)')
    ax[1].plot(xs, by.pre_real.to_numpy(), 'o:', color='gray', label='실측 착지 전 (배경)')
    ax[1].axhline(summ['background']['model_A_db'], color='gray', ls='--', lw=.8, label='모델 배경 (real_sim 측정)')
    ax[1].set_xlabel(xlabel); ax[1].set_ylabel('녹화 중앙값 A-가중 [dB]'); ax[1].legend(fontsize=8)
    ax[1].set_title('속도별 경향', fontsize=10)
    oo = summ['out_of_train_range_frac']
    ax[2].barh(list(oo), [100 * v for v in oo.values()], color='tab:orange'); ax[2].invert_yaxis()
    ax[2].set_xlabel('학습 범위(1~99%) 밖 비율 [%]'); ax[2].set_title('입력 분포 밖 정도', fontsize=10)
    for x_ in ax:
        x_.grid(alpha=.3)
    fig.suptitle(f'외부 데이터 적용: {a.data.name} ← {a.runs[0].name.rsplit("_s", 1)[0]} (시드 {len(a.runs)}개, 재학습 없음{", 입력 클리핑" if a.clip else ""})',
                 x=.01, ha='left', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(out_dir / 'external_eval.png', dpi=100)
    print(out_dir / 'external_eval.png')


if __name__ == '__main__':
    main()
