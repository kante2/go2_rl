#!/usr/bin/env python3
"""학습된 DiffImpact 물리 법칙 체크포인트(앙상블)를 RL 소음 추정용 표로 내보낸다.

RL 에서는 매 스텝 파형을 합성하지 않는다. 착지 한 번(발 i)의 A-가중 0~80 ms 기대 에너지(배경 제외)를
  E_i = A_i² · K_다리(Δ_i, τ_i)
  v   = max(−(foot_vz_pre + body_vz_pre), 1e-3)                     [m/s], 원 단위, 클리핑 없음
  A   = sqrt( (m_다리 · (v/v_ref)^α_다리)² + A0_다리² )              충격량-운동량 (이론 α = 1) + 하중 소리
  τ   = clamp( τ0_다리 · (v/v_ref)^(−β_다리), TAU_MIN, TAU_MIN+TAU_SPAN ),  τ0 = TAU_MIN + TAU_SPAN·sigmoid(τraw_다리)
로 분해한다 (Hertz 접촉 시간, 이론 β = 0.2). K_다리(Δ, τ) 는 크기 1 인 착지 한 번(짝 발 없음)의 에너지로,
τ 와 세트 안 시각 Δ (세트 첫 착지 기준, 0 = 첫 발) 격자 위에서 모델로 미리 계산한다. Δ 가 필요한 이유: 모델 소리는
힘 센서 착지보다 몇 ms 먼저 시작하므로 첫 발은 창 시작(0 ms)에서 앞부분이 잘리고, 늦게 닿은 발은 온전히 들어간다.
(결정적 충격음은 A 에 비례, 확률적 충격음은 A² 에 비례하므로 E ∝ A² 가 정확하다. 한 세트의 두 발 사이
간섭항만 무시한다 — 검증: validate_noise_model.py.)
phys_full (m_eff 특징) 모델은 RL 모듈이 아직 m_eff 를 계산하지 않아 내보내지 않는다.

출력 (torch.save dict):
  features, legs, amp_mode='phys',
  ensemble=[{run, mu, sd, lo, hi (학습 1/99 백분위, 진단용), log_m (4,), tau_raw (4,), alpha (4,), beta (4,), logA0 (4,),
             v_idx, v_ref}],
  tau_grid (T,), offset_grid (O,) [s], logK (M, 4, O, T)  — 모델별, 다리별 ln K,
  db_ref: 학습 실측 데이터에서 발별 예측 dB 의 1/5/50/95/99 백분위 (비용 설계 참고),
  meta: 원본 실행, 창, 가중
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_diffimpact as T          # noqa: E402
from diffimpact_model import DiffImpact, TAU_MIN, TAU_SPAN  # noqa: E402

LEGS = ('FR', 'FL', 'RR', 'RL')
DEFAULT_OUT = HERE.parent / 'locomotion_rl/go2_noise_aware/noise_model/diffimpact_ensemble.pt'


def train_split(run, features):
    d = T.load_pairs(T.run_data_dir(run) / 'pairs_real.npz', features=features)
    vt = set(T.run_val_trials(run))
    tr = np.array([(a, b) not in vt for a, b in zip(d['dataset'], d['trial'])])
    return T.subset(d, tr)


@torch.no_grad()
def member_log_a_tau(m, x, legs):
    """표 모델과 같은 식: 원 단위 특징 x (N,F), legs (N,) → log A (N,), τ (N,)."""
    xt = torch.as_tensor(x, dtype=torch.float32)
    i, j = m['v_idx']
    lv = torch.log((-(xt[:, i] + xt[:, j])).clamp_min(1e-3) / m['v_ref'])
    log_imp = m['log_m'][legs] + m['alpha'][legs] * lv
    la = .5 * torch.logaddexp(2 * log_imp, 2 * m['logA0'][legs])
    tau0 = TAU_MIN + TAU_SPAN * torch.sigmoid(m['tau_raw'][legs])
    tau = (tau0 * torch.exp(-m['beta'][legs] * lv)).clamp(TAU_MIN, TAU_MIN + TAU_SPAN)
    return la, tau


@torch.no_grad()
def k_table(model, tau_grid, offset_grid, window, weighting):
    """다리별 K(Δ, τ): 크기 1 착지 한 번 (세트 안 시각 Δ, 짝 발은 +1 s 로 창 밖) 의 에너지 (4, O, T)."""
    n = len(tau_grid)
    out = torch.zeros(4, len(offset_grid), n, dtype=torch.float64)
    for leg in range(4):
        for j, off in enumerate(offset_grid):
            legs = torch.tensor([[leg, leg]] * n)
            td = torch.tensor([[float(off), 1.]] * n)
            times = model.impact_times(td, legs, None, jitter=False)
            amps = torch.zeros(n, 2, model.n_bands); amps[:, 0] = 1.
            tau = torch.stack([tau_grid, tau_grid], 1).float()
            o = dict(y=model.synth(times, legs, amps, tau), times=times, legs=legs, amps=amps, tau=tau)
            out[leg, j] = model.impact_energy(o, window=window, weighting=weighting).double()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--clip-pct', type=float, nargs=2, default=(1., 99.), help='진단용 학습 범위 백분위')
    p.add_argument('--tau-points', type=int, default=128)
    p.add_argument('--offset-step-ms', type=float, default=2.5)
    a = p.parse_args()
    window, weighting = (0., .08), 'A'
    tau_grid = torch.tensor(np.geomspace(TAU_MIN, TAU_MIN + TAU_SPAN, a.tau_points))
    offset_grid = torch.tensor(np.arange(0, window[1] * 1e3 + 1e-9, a.offset_step_ms) / 1e3)
    ens, logK, feats0, db_all = [], [], None, []
    for run in a.runs:
        ck = torch.load(run / 'model_feat.pt', weights_only=False, map_location='cpu')
        feats = list(ck['features'])
        if feats0 is None:
            feats0 = feats
        elif feats != feats0:
            raise ValueError(f'{run}: 특징 목록이 다름')
        T.FEATURES = feats
        cfg = ck['config']
        if cfg.get('amp_mode', 'linear') != 'phys':
            raise ValueError(f'{run}: amp_mode=phys 모델만 내보낸다 (1차식 제거, phys_full 은 RL 미지원)')
        model = DiffImpact(**cfg); T.load_state(model, ck['state']); model.eval()
        tr = train_split(run, feats)
        x = tr['feats'].reshape(-1, len(feats))
        lo, hi = np.percentile(x, a.clip_pct[0], 0), np.percentile(x, a.clip_pct[1], 0)
        m = dict(run=run.name, mu=torch.tensor(ck['feat_mu'], dtype=torch.float32),
                 sd=torch.tensor(ck['feat_sd'], dtype=torch.float32),
                 lo=torch.tensor(lo, dtype=torch.float32), hi=torch.tensor(hi, dtype=torch.float32),
                 log_m=model.feat_b.detach()[:, 0].clone(), tau_raw=model.tau_raw.detach().clone(),
                 alpha=model.alpha().detach().clone(), beta=model.beta().detach().clone(),
                 logA0=model.phys_logA0.detach().clone(), v_idx=tuple(model.phys_idx), v_ref=float(model.v_ref))
        ens.append(m)
        logK.append(torch.log(k_table(model, tau_grid, offset_grid, window, weighting).clamp_min(1e-30)))
        # 학습 실측 착지의 발별 예측 dB (비용 정규화 기준용)
        legs = torch.tensor(tr['legs'].reshape(-1))
        la, tau = member_log_a_tau(m, x, legs)
        off = np.abs(tr['td'] - tr['td'].min(1, keepdims=True)).reshape(-1)          # 세트 첫 착지 기준 [s]
        j = np.clip(np.round(off / (a.offset_step_ms / 1e3)).astype(int), 0, len(offset_grid) - 1)
        lk = torch.tensor([np.interp(np.log(tau[i].item()), np.log(tau_grid.numpy()), logK[-1][legs[i], j[i]].numpy())
                           for i in range(len(legs))])
        db_all.append((10 / np.log(10)) * (2 * la.double() + lk).numpy())
    db_mean = 10 * np.log10(np.mean([10 ** (d / 10) for d in db_all], 0))     # 앙상블 = 선형 에너지 평균
    db_ref = {f'p{q}': float(np.percentile(db_mean, q)) for q in (1, 5, 50, 95, 99)}
    blob = dict(features=feats0, legs=LEGS, ensemble=ens, tau_grid=tau_grid.float(), offset_grid=offset_grid.float(),
                logK=torch.stack(logK).float(),
                tau_min=TAU_MIN, tau_span=TAU_SPAN, db_ref=db_ref,
                amp_mode='phys',
                meta=dict(runs=[r.name for r in a.runs], window_s=window, weighting=weighting, amp_mode='phys',
                          exponents=[dict(alpha=e['alpha'].tolist(), beta=e['beta'].tolist()) for e in ens],
                          clip_percentiles=list(a.clip_pct), unit='A-weighted dB re FS^2 (uncalibrated)',
                          energy='E_foot = A^2 K_leg(offset, tau), ensemble = mean of linear energy'))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, a.out)
    print('saved', a.out)
    print('features', feats0)
    print('db_ref (발별, 학습 실측)', {k: round(v, 2) for k, v in db_ref.items()})
    (a.out.with_suffix('.json')).write_text(json.dumps(dict(features=feats0, db_ref=db_ref, meta=blob['meta']),
                                                       indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
