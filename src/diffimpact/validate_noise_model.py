#!/usr/bin/env python3
"""RL 용 표 모델(go2_noise_aware.noise_model.diffimpact) 이 원래 DiffImpact 와 같은 값을 내는지 검증.

세트(대각 쌍)마다
  표:   Σ_발 A_i² K_다리(Δ_i, τ_i)          (발별 분해, 두 발 간섭항 무시)
  원본: model.impact_energy(합성 파형)        (앙상블 선형 평균, 클리핑 없음)
의 A-가중 dB 차이를 데이터셋별로 출력한다. 기준: 중앙값 |차이| < 0.3 dB, 상관 > 0.99.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'locomotion_rl'))
import train_diffimpact as T          # noqa: E402
from diffimpact_model import DiffImpact  # noqa: E402
from go2_noise_aware.noise_model.diffimpact import DiffImpactNoiseModel, DEFAULT_TABLE  # noqa: E402


@torch.no_grad()
def full_energy(runs, feats_list, path, lohi):
    es = []
    for run, (lo, hi) in zip(runs, lohi):
        ck = torch.load(run / 'model_feat.pt', weights_only=False, map_location='cpu')
        T.FEATURES = feats_list
        model = DiffImpact(**ck['config']); T.load_state(model, ck['state']); model.eval()
        d = T.load_pairs(path, features=feats_list)
        z = ((np.clip(d['feats'], lo, hi) - ck['feat_mu']) / ck['feat_sd']).astype(np.float32)
        e = []
        for s in range(0, len(z), 256):
            o = model(torch.tensor(d['td'][s:s + 256]), torch.tensor(d['legs'][s:s + 256]), None,
                      torch.tensor(z[s:s + 256]), jitter=False)
            e.append(model.impact_energy(o, weighting='A'))
        es.append(torch.cat(e).double().numpy())
    return np.mean(es, 0), d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--table', type=Path, default=DEFAULT_TABLE)
    p.add_argument('--data', nargs='+', type=Path,
                   default=[HERE / 'data/touchdown_w100_200hz/pairs_real.npz', HERE / 'data/touchdown_w100_200hz/pairs_sim.npz',
                            HERE / 'data/touchdown_sport1104/pairs_real.npz'])
    a = p.parse_args()
    nm = DiffImpactNoiseModel(a.table)
    lohi = [(np.full(len(nm.features), -np.inf), np.full(len(nm.features), np.inf))] * nm.n_models  # 물리 법칙: 클리핑 없음
    ok = True
    for path in a.data:
        ref, d = full_energy(a.runs, nm.features, path, lohi)
        G = len(d['td'])
        x = torch.tensor(d['feats'].reshape(-1, len(nm.features)))
        legs = torch.tensor(d['legs'].reshape(-1))
        off = torch.tensor(np.abs(d['td'] - d['td'].min(1, keepdims=True)).reshape(-1))
        out = nm.foot_energy(x, legs, off)
        tab = out['energy'].double().numpy().reshape(G, 2).sum(1)
        diff = 10 * np.log10(tab / ref)
        r = np.corrcoef(10 * np.log10(tab), 10 * np.log10(ref))[0, 1]
        good = np.median(np.abs(diff)) < .3 and r > .99
        ok &= good
        print(f'{path.parent.name}/{path.name}: n={G}  표−원본 dB 중앙값 {np.median(diff):+.3f}, |차이| 95% {np.percentile(np.abs(diff), 95):.3f}, '
              f'최대 {np.abs(diff).max():.3f}, 상관 {r:.4f}  ({"OK" if good else "FAIL"})')
        print(f'    세트 dB (원본) 1/50/99%: {np.percentile(10 * np.log10(ref), [1, 50, 99]).round(2)}, '
              f'발별 dB 1/50/99%: {np.percentile(out["db"].numpy(), [1, 50, 99]).round(2)}, '
              f'앙상블 std 중앙값 {out["db_std"].median():.2f} dB, ood>0 비율 {(out["ood"] > 0).float().mean():.2f}')
        spread = np.abs(d['td'][:, 1] - d['td'][:, 0]) * 1e3
        for lo_, hi_ in ((0, 5), (5, 15), (15, 80)):
            m = (spread >= lo_) & (spread < hi_)
            if m.any():
                print(f'    두 발 간격 {lo_}~{hi_} ms (n={m.sum()}): 차이 중앙값 {np.median(diff[m]):+.3f} dB')
    print('판정:', 'PASS' if ok else 'FAIL')


if __name__ == '__main__':
    main()
