#!/usr/bin/env python3
"""녹화별 오디오–lowstate 동기 점검/보정: 착지 시각 기준 고역 포락선의 평균 상승 시점.

녹음기는 오디오 콜백 시각으로 audio_t0/audio_slope (PC 시계) 를 기록하지만 콜백 지연·버퍼 때문에
수 ms~수십 ms 어긋날 수 있다. 착지(발 힘 센서)마다 2–8 kHz 대역 1 ms RMS 포락선을 잘라
녹화 안에서 중앙값을 내고, 착지 전 기준보다 절반(dB) 이상 오른 첫 시각을 소리 시작으로 본다.
  지연 = 소리 시작 − 착지  (양수 = 기록된 시계로는 소리가 늦게 보임)
기준 데이터(real_sim, 학습에 쓴 시계)와 같은 방식으로 재서, 차이를 --audio-lag-file 로 넘긴다.

출력: <out>/audio_lags.json {"폴더/녹화": 보정할 지연 [s]}, <out>/audio_sync.csv, <out>/audio_sync.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_touchdowns as E  # noqa: E402

SPAN = (-0.06, 0.06)


def trial_envelopes(npz_path, t0s, band=(2000., 8000.)):
    with np.load(npz_path) as z:
        x = z['audio'].astype(float) / 32768.; fs = int(z['fs'])
        a_t0, slope = float(z['audio_t0']), float(z['audio_slope'])
    x = sosfiltfilt(butter(4, band, 'bandpass', fs=fs, output='sos'), x)
    w = int(1e-3 * fs)
    env = np.sqrt(np.convolve(x * x, np.ones(w) / w, 'same'))
    rel = np.arange(int(SPAN[0] * fs), int(SPAN[1] * fs))
    out = []
    for t0 in t0s:
        i = int(round((t0 - a_t0) / slope))
        if i + rel[0] >= 0 and i + rel[-1] < len(env):
            out.append(20 * np.log10(env[i + rel] + 1e-12))
    return rel / fs, np.array(out)


def onset(t, db, rise=2., hold=.002):
    """중앙값 포락선이 기준(-60~-25 ms)보다 rise dB 넘게 hold 동안 유지되는 첫 시각 (-25~+40 ms).
    최고점의 절반 같은 상대 기준은 쓰지 않는다: sport mode 는 착지 뒤 +15~30 ms 에 더 큰 두 번째 소리
    (뒷발 튐·짝 발)가 있어 그 쪽을 시작으로 잘못 잡는다."""
    med = np.median(db, 0)
    sm = np.convolve(med, np.ones(48) / 48, 'same')              # 1 ms 평활
    base = np.median(sm[(t >= -.06) & (t < -.025)])
    win = (t >= -.025) & (t <= .04)
    above = (sm > base + rise) & win
    n = max(int(hold / (t[1] - t[0])), 1)
    run = np.convolve(above, np.ones(n), 'same') >= n
    k = np.flatnonzero(run)
    return (float(t[k[0]] - hold / 2) if len(k) else np.nan), med, float(sm[win].max() - base)


def run(data_root, datasets, pairs_csv):
    pairs = pd.read_csv(pairs_csv)
    rows, curves = [], {}
    for p in E.find_pairs(data_root, datasets):
        if p['real'] is None:
            continue
        sel = pairs[(pairs.dataset == p['dataset']) & (pairs.trial == p['trial'])]
        if len(sel) < 10:
            continue
        t, db = trial_envelopes(p['real'], sel.t0_abs.to_numpy())
        lag, med, rise = onset(t, db)
        rows.append(dict(key=f"{p['dataset']}/{p['trial']}", dataset=p['dataset'], trial=p['trial'], n=len(db),
                         onset_ms=lag * 1e3, rise_db=rise))
        curves[rows[-1]['key']] = (t, med)
    return pd.DataFrame(rows), curves


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', required=True, help='폴더:보행종류')
    p.add_argument('--pairs', type=Path, required=True, help='make_pairs 출력 pairs_real.csv (지연 0 으로 추출)')
    p.add_argument('--ref-root', type=Path, default=HERE.parent / 'sim_to_real_data')
    p.add_argument('--ref-pairs', type=Path, default=HERE / 'data/touchdown_w100_200hz/pairs_real.csv')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tgt, tc = run(a.data_root, dict(x.split(':') for x in a.datasets), a.pairs)
    ref, rc = run(a.ref_root, None, a.ref_pairs)
    ref_onset = float(np.nanmedian(ref.onset_ms))
    tgt['lag_s'] = (tgt.onset_ms - ref_onset) / 1e3          # 기준 데이터와 같은 상대 시점이 되도록
    tgt['ref_onset_ms'] = ref_onset
    pd.concat([ref.assign(role='reference'), tgt.assign(role='target')]).to_csv(a.out / 'audio_sync.csv', index=False,
                                                                                 float_format='%.4g')
    (a.out / 'audio_lags.json').write_text(json.dumps({k: round(v, 5) for k, v in zip(tgt.key, tgt.lag_s)}, indent=1))
    print(f'기준(real_sim) 소리 시작: 중앙값 {ref_onset:.1f} ms (녹화별 {ref.onset_ms.min():.1f} ~ {ref.onset_ms.max():.1f})')
    print(tgt[['key', 'n', 'onset_ms', 'rise_db', 'lag_s']].round(4).to_string(index=False))

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for k, (t, m) in rc.items():
        ax[0].plot(t * 1e3, m - np.median(m[t < -.02]), color='tab:blue', alpha=.4, lw=.8)
    for k, (t, m) in tc.items():
        ax[1].plot(t * 1e3, m - np.median(m[t < -.02]), color='tab:orange', alpha=.4, lw=.8)
    for x, title in zip(ax, ('reference (real_sim, RL policy)', f'target ({", ".join(a.datasets)})')):
        x.axvline(0, color='k', lw=.8); x.axvline(ref_onset, color='tab:blue', ls='--', lw=.8)
        x.set_title(title); x.set_xlabel('time from touchdown [ms] (recorded clock)'); x.grid(alpha=.3)
    ax[0].set_ylabel('2-8 kHz 1 ms RMS, median, re pre [dB]')
    fig.tight_layout(); fig.savefig(a.out / 'audio_sync.png', dpi=100)
    print(a.out / 'audio_sync.png')


if __name__ == '__main__':
    main()
