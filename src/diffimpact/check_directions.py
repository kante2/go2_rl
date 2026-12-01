#!/usr/bin/env python3
"""보상 전 점검: 예측 소음이 물리적으로 맞는 방향으로 움직이는지 확인.

모델에 착지 한 번(학습 평균 상태)을 넣고 특징을 실측 단위로 바꿔, 보상에 쓰는 값인
착지 후 0~80 ms 기대 에너지(배경 제외)의 dB 변화를 다리별로 계산한다. 대역 수와 상관없이 동작한다.

  시나리오 (조용해져야 함 = 음수):
    - 부드러운 착지: 접촉력 상승폭·충격량 30% 감소
    - 느린 하강   : 착지 직전 발 수직 하강 속도 30% 감소
  판정: A-가중 에너지가 한 다리라도 +0.05 dB 넘게 커지면 FAIL
  참고로 무가중 에너지 변화와, 2대역 모델이면 저/고주파 충격 크기 변화도 출력한다.

출력: 표준 출력, runs/compare/directions_<이름>.csv
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_diffimpact as T          # noqa: E402
from diffimpact_model import DiffImpact  # noqa: E402

LEGS = ('FR', 'FL', 'RR', 'RL')
DIAG = {0: 3, 1: 2, 2: 1, 3: 0}      # 대각 짝 (FR↔RL, FL↔RR)
SCENARIOS = {
    '부드러운 착지 (접촉력 -30%)': {
        'log_grf_rise20': lambda x: x + math.log(0.7),
        'log_grf_impulse20': lambda x: x + math.log(0.7),
    },
    '느린 하강 (하강 속도 -30%)': {
        'foot_vz_pre': lambda x: x * 0.7,
        'foot_speed_pre': lambda x: x * 0.9,
    },
    '몸통 하강 느리게 (-30%)': {
        'body_vz_pre': lambda x: x * 0.7,
    },
}


@torch.no_grad()
def single_impact(model, feats_norm, weighting):
    """다리마다 착지 1번 (짝 발은 창 밖 +1 s 로 보내 기여 0) → (에너지 [4], log 충격 크기 [4, nb])."""
    legs = torch.tensor([[i, DIAG[i]] for i in range(4)])
    td = torch.tensor([[0., 1.0]] * 4)
    f = torch.as_tensor(feats_norm, dtype=torch.float32)[None, None].repeat(4, 2, 1)
    out = model(td, legs, None, f, jitter=False)
    return model.impact_energy(out, weighting=weighting).numpy(), model.log_amp(legs, None, f)[:, 0].numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--name', default='check')
    p.add_argument('--ckpt', default='model_feat.pt')
    a = p.parse_args()
    rows, fails = [], []
    for run in a.runs:
        ck = torch.load(run / a.ckpt, weights_only=False, map_location='cpu')
        feats = list(ck['features'])
        model = DiffImpact(**ck['config']); T.load_state(model, ck['state']); model.eval()
        mu, sd = ck['feat_mu'], ck['feat_sd']
        x0 = np.zeros(len(feats))                                     # 정규화 공간의 학습 평균
        base = {w: single_impact(model, x0, w) for w in ('A', None)}
        for sname, ch in SCENARIOS.items():
            x = x0.copy()
            for name, fn in ch.items():
                if name in feats:
                    k = feats.index(name)
                    x[k] += (fn(mu[k]) - mu[k]) / sd[k]
            for w, tag in (('A', 'A-가중'), (None, '무가중')):
                e, la = single_impact(model, x, w)
                d = 10 * np.log10(e / base[w][0])
                for i, leg in enumerate(LEGS):
                    rows.append(dict(run=run.name, scenario=sname, measure=f'{tag} 에너지 dB', leg=leg, value=d[i]))
                if w == 'A':
                    if (d > 0.05).any():
                        fails.append((run.name, sname, np.round(d, 2)))
                    if la.shape[1] == 2:
                        dl = 20 / math.log(10) * (la - base['A'][1])
                        for b, bn in enumerate(('저주파', '고주파')):
                            for i, leg in enumerate(LEGS):
                                rows.append(dict(run=run.name, scenario=sname, measure=f'{bn} 충격 크기 dB',
                                                 leg=leg, value=dl[i, b]))
    df = pd.DataFrame(rows)
    (HERE / 'runs/compare').mkdir(parents=True, exist_ok=True)
    df.to_csv(HERE / f'runs/compare/directions_{a.name}.csv', index=False, float_format='%.3f')
    pd.set_option('display.width', 250)
    tab = df.pivot_table(index=['scenario', 'measure', 'run'], columns='leg', values='value')[list(LEGS)]
    print('착지 1번, 학습 평균 상태에서 특징을 바꿨을 때 변화 [dB] (음수 = 조용해짐)')
    print(tab.round(2).to_string())
    print('\n판정 (A-가중 0~80 ms 에너지):', 'PASS' if not fails else 'FAIL')
    for f in fails:
        print('  FAIL', f)


if __name__ == '__main__':
    main()
