"""DiffImpact (Clarke et al., CoRL 2021) 구조를 Go2 트롯 착지 소리에 맞춘 미분 가능 합성 모델.

    소리(t) = [ Σ_i 펄스_i(t) * 모달응답_{leg_i}(t) ] * 공간응답(t)      ← 결정적 충격음 (원 DiffImpact)
            + 배경소음(t)                                                ← 정상 소음 (원 DiffImpact, 측정값 고정)

  펄스_i       : 착지 i 의 접촉력. Hertz형 sin^1.5 펄스, 면적 = 충격 크기 A_i, 길이 τ_leg
                 시각 t_i = 착지 검출 시각 + 다리별 지연 shift_leg (+ 식별 단계에서는 세트별 미세조정)
  모달응답     : 감쇠 사인파 K개의 합. 주파수·감쇠율은 공유, 이득은 다리별 (마이크까지 경로가 다리마다 다름)
  공간응답     : δ + 학습 꼬리 (50 ms)
  배경소음     : 정상 소음 N0(f). 기대 파워로 스펙트로그램에 더하고, 손실은 파워의 지수분포 우도(IS 발산).

  충격 크기 A, 접촉 시간 τ:
                 free = 세트·발마다 자유 파라미터 (식별 단계, 원 DiffImpact)
                 feat = 충돌 물리 법칙 (예측 단계, 시뮬에도 적용). 접촉 속도 v = −(발 vz + 몸통 vz)
                   'phys'     : A = sqrt((m_다리 (v/v_ref)^α)² + A0_다리²),  τ = τ0_다리 (v/v_ref)^(−β)
                                (phys_fix=(1, 0.2) 이면 α, β 를 이론값으로 고정: 충격량-운동량, Hertz 접촉 시간)
                   'phys_full': A = sqrt((c_다리 · m_eff · v)² + A0_다리²),  τ = 2.87 (m_eff² / (R E*_다리² v))^(1/5)
                                (m_eff = 착지 자세의 발끝 유효 질량 특징, R = 발끝 반지름 고정, E* 학습)
                 (특징 1차식으로 크기를 정하던 'linear' 모드와 2대역 크기는 제거했다.)
  보상용 출력  : impact_energy(out, window, weighting='A') = 창 안의 착지 소리 에너지 (배경 제외)

  예전에 추가했던 확률적 충격음 성분(A²·g·S(f)·e(t−t_i), 근거 문헌 없음)은 제거했다. 원 DiffImpact 구성과 같다.
  그 성분이 있는 체크포인트(config stochastic=True)는 더 이상 불러올 수 없다.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PULSE_AREA = 0.5563706   # ∫_0^1 sin(πu)^1.5 du


def a_weight_power(f):
    """A-가중 파워 가중치 |A(f)|² (1 kHz 에서 1). f [Hz], numpy 또는 torch."""
    lib = torch if isinstance(f, torch.Tensor) else np
    f2 = f ** 2
    ra = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * lib.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
    return (ra / 0.79434639) ** 2
TAU_MIN, TAU_SPAN = 0.3e-3, 19.7e-3
SHIFT_MAX = 0.015
JITTER_MAX = 0.008
FFT_SIZES = (256, 512, 1024, 2048)          # 300 ms 창 기본값. 짧은 창은 fft_sizes 인자로 지정
ALL_WINDOWS = (128, 256, 512, 1024, 2048)
BAND_RANGE = (40., 20000.)
BANDS_PER_OCTAVE = 6


def log_band_matrix(n_fft, fs, lo=BAND_RANGE[0], hi=BAND_RANGE[1], per_octave=BANDS_PER_OCTAVE):
    """STFT bin → 로그 간격 대역 합산 행렬 (bands, bins). bin 이 하나도 없는 대역은 이웃과 합침."""
    f = np.arange(n_fft // 2 + 1) * fs / n_fft
    edges = lo * 2 ** (np.arange(0, np.log2(hi / lo) * per_octave + 1) / per_octave)
    rows, start = [], lo
    for e in edges[1:]:
        m = (f >= start) & (f < e)
        if m.sum() >= 1:
            rows.append(m.astype(np.float32)); start = e
    return torch.tensor(np.stack(rows))


class DiffImpact(nn.Module):
    LEGACY_DEFAULTS = dict(n_bands=1, shared_w=False, tau_feat=-1, corr_idx=(), band_split_hz=700., band_width_oct=.5,
                           stochastic=False, stoch_tau=False)
    LEGACY_IGNORED = ('stoch_span', 'stoch_knots')                    # 확률적 성분 제거 전 설정 (값 무관)

    def __init__(self, fs=48000, n_samples=14400, pre=0.05, n_modes=64, n_legs=4, env_len=2400,
                 noise_bins=1025, n_free=0, n_feat=0, seed=0, fft_sizes=FFT_SIZES,
                 amp_mode='phys', phys_idx=(-1, -1), phys_mu=(0., 0.), phys_sd=(1., 1.), v_ref=.5, phys_fix=None,
                 meff_idx=-1, meff_mu=0., meff_sd=1., foot_radius=.022, **legacy):
        super().__init__()
        for k, v in legacy.items():                                   # 예전 체크포인트 설정: 기본값일 때만 허용
            if k in self.LEGACY_IGNORED:
                continue
            if k not in self.LEGACY_DEFAULTS:
                raise TypeError(f'unknown config {k}')
            if (tuple(v) if isinstance(v, (list, tuple)) else v) != self.LEGACY_DEFAULTS[k]:
                raise ValueError(f'{k}={v}: 1차식·2대역·확률적 성분 모델은 더 이상 지원하지 않음')
        if amp_mode not in ('phys', 'phys_full'):
            raise ValueError(f'amp_mode={amp_mode}: phys / phys_full 만 지원 (1차식 모드 제거됨)')
        self.fs, self.N, self.pre = fs, n_samples, pre
        self.n_bands = 1                                              # 충격 크기는 1대역 (배열 차원만 유지)
        self.fft_sizes = tuple(fft_sizes)
        rng = np.random.default_rng(seed)
        f0 = np.exp(np.linspace(np.log(60.), np.log(16000.), n_modes) + rng.normal(0, .03, n_modes))
        d0 = 1. / np.exp(rng.uniform(np.log(.004), np.log(.08), n_modes))
        self.log_freq = nn.Parameter(torch.tensor(np.log(f0), dtype=torch.float32))
        self.log_decay = nn.Parameter(torch.tensor(np.log(d0), dtype=torch.float32))
        self.gain = nn.Parameter(torch.tensor(rng.normal(0, 1, (n_legs, n_modes)), dtype=torch.float32))
        self.tau_raw = nn.Parameter(torch.full((n_legs,), math.log(.137 / .863)))           # 3 ms (phys: τ0)
        self.shift_raw = nn.Parameter(torch.full((n_legs,), math.atanh(-.004 / SHIFT_MAX)))  # -4 ms
        self.env_tail = nn.Parameter(torch.zeros(env_len - 1))
        self.noise0 = nn.Parameter(torch.full((noise_bins,), -30.))
        self.n_free, self.n_feat = n_free, n_feat
        if n_free:
            self.free_log_amp = nn.Parameter(torch.zeros(n_free, 2, 1))
            self.free_jitter = nn.Parameter(torch.zeros(n_free, 2))
        # 충돌 물리 법칙 (예측 단계). 접촉 속도 v = −(발 vz + 몸통 vz) [m/s] (원 단위, 정규화 해제)
        #   phys     : A_충격 = m · (v/v_ref)^α (충격량 ∝ v, 이론 α = 1),  τ = τ0 · (v/v_ref)^(−β) (Hertz, 이론 β = 0.2)
        #              α ∈ [0.5, 1.5], β ∈ [0.05, 0.35] 로 학습하거나 phys_fix=(α, β) 로 고정
        #   phys_full: A_충격 = c · m_eff · v  (충격량 = m_eff v (1+e), (1+e)·마이크 감도는 c 에 흡수)
        #              τ = 2.87 · ( m_eff² / (R · E*² · v) )^(1/5)  (Hertz 전체 식, R 고정, E* 학습)
        #   공통     : A = sqrt(A_충격² + A0²)   A0 = 하중이 실리는 소리 (v → 0 에서도 남음), 에너지 합
        self.amp_mode = amp_mode
        if n_feat:
            self.feat_b = nn.Parameter(torch.zeros(n_legs, 1))      # log m (phys) / log c (phys_full)
            self.v_ref = float(v_ref)
            self.phys_idx = tuple(int(i) for i in phys_idx)
            self.register_buffer('phys_mu', torch.tensor(phys_mu, dtype=torch.float32))
            self.register_buffer('phys_sd', torch.tensor(phys_sd, dtype=torch.float32))
            self.phys_fix = None if phys_fix is None else (float(phys_fix[0]), float(phys_fix[1]))
            self.phys_alpha_raw = nn.Parameter(torch.zeros(n_legs))
            self.phys_beta_raw = nn.Parameter(torch.zeros(n_legs))
            self.phys_logA0 = nn.Parameter(torch.full((n_legs,), -3.))
            if amp_mode == 'phys_full':
                assert meff_idx >= 0, 'phys_full: m_eff 특징 필요 (--feature-set kin_body_imp_meff)'
                self.meff_idx, self.foot_radius = int(meff_idx), float(foot_radius)
                self.register_buffer('meff_ms', torch.tensor([meff_mu, meff_sd], dtype=torch.float32))
                self.phys_logE = nn.Parameter(torch.full((n_legs,), math.log(1e8)))
        t = torch.arange(n_samples, dtype=torch.float32) / fs
        self.register_buffer('t_ir', t)
        self.register_buffer('t_clip', t - pre)
        self.nfft = 2 ** math.ceil(math.log2(2 * n_samples + env_len))
        for n in ALL_WINDOWS:
            self.register_buffer(f'win{n}', torch.hann_window(n))
            self.register_buffer(f'band{n}', log_band_matrix(n, fs), persistent=False)

    # ------------------------------------------------------------ 결정적 충격음
    def tau(self):
        return TAU_MIN + TAU_SPAN * torch.sigmoid(self.tau_raw)

    def shift(self):
        return SHIFT_MAX * torch.tanh(self.shift_raw)

    def freqs(self):
        return torch.exp(self.log_freq).clamp(20., .49 * self.fs)

    def decays(self):
        return torch.exp(self.log_decay)

    def band_masks(self, f):
        """크기 대역 가중치 (1, len f) — 1대역."""
        return torch.ones(1, len(f), device=f.device)

    def modal_ir_bands(self):
        """모달 응답 (1, legs, N)."""
        basis = torch.exp(-self.decays()[:, None] * self.t_ir) * torch.sin(2 * math.pi * self.freqs()[:, None] * self.t_ir)
        return torch.einsum('lk,kn->ln', self.gain, basis)[None]

    def modal_ir(self):
        return self.modal_ir_bands().sum(0)                          # (legs, N)

    def env_ir(self):
        return torch.cat([torch.ones(1, device=self.env_tail.device), self.env_tail])

    def phys_on(self):
        return True

    def alpha(self):
        if self.amp_mode == 'phys_full':
            return torch.ones_like(self.phys_alpha_raw)                # 전체 식: 충격량 ∝ v
        if getattr(self, 'phys_fix', None) is not None:
            return torch.full_like(self.phys_alpha_raw, self.phys_fix[0])
        return 1. + .5 * torch.tanh(self.phys_alpha_raw)

    def beta(self):
        if self.amp_mode == 'phys_full':
            return torch.full_like(self.phys_beta_raw, .2)             # 전체 식: τ ∝ v^(−1/5)
        if getattr(self, 'phys_fix', None) is not None:
            return torch.full_like(self.phys_beta_raw, self.phys_fix[1])
        return .2 + .15 * torch.tanh(self.phys_beta_raw)

    def contact_speed(self, feats):
        """정규화된 특징 → 하강 접촉 속도 v [m/s] (B, 2), 양수 = 아래로."""
        i, j = self.phys_idx
        fz = feats[..., i] * self.phys_sd[0] + self.phys_mu[0]
        bz = feats[..., j] * self.phys_sd[1] + self.phys_mu[1]
        return (-(fz + bz)).clamp_min(1e-3)

    def eff_mass(self, feats):
        """정규화된 특징 → 발끝 유효 질량 m_eff [kg] (B, 2)."""
        return (feats[..., self.meff_idx] * self.meff_ms[1] + self.meff_ms[0]).clamp_min(1e-2)

    def log_amp(self, legs, idx=None, feats=None):
        """로그 충격 크기 (B, 2, 1)."""
        if feats is None:
            return self.free_log_amp[idx]
        if self.amp_mode == 'phys_full':
            log_imp = self.feat_b[legs] + torch.log(self.eff_mass(feats) * self.contact_speed(feats))[..., None]
        else:
            lv = torch.log(self.contact_speed(feats) / self.v_ref)[..., None]
            log_imp = self.feat_b[legs] + self.alpha()[legs][..., None] * lv
        la0 = self.phys_logA0[legs][..., None].expand_as(log_imp)
        return .5 * torch.logaddexp(2 * log_imp, 2 * la0)

    def impact_times(self, td, legs, idx=None, jitter=True):
        t = td + self.shift()[legs]
        if jitter and idx is not None and self.n_free:
            t = t + JITTER_MAX * torch.tanh(self.free_jitter[idx])
        return t

    def tau_of(self, legs, feats=None):
        """착지별 접촉 시간 τ (B,2) [s]. 식별 단계(feats 없음)는 다리별 상수."""
        if feats is None:
            return self.tau()[legs]
        if self.amp_mode == 'phys_full':
            E = torch.exp(self.phys_logE)[legs]
            tau = 2.87 * (self.eff_mass(feats) ** 2 / (self.foot_radius * E ** 2 * self.contact_speed(feats))) ** .2
        else:
            tau = self.tau()[legs] * (self.contact_speed(feats) / self.v_ref) ** (-self.beta()[legs])
        return tau.clamp(TAU_MIN, TAU_MIN + TAU_SPAN)

    def pulses(self, times, legs, amps, tau=None):
        tau = self.tau()[legs] if tau is None else tau               # (B,2)
        u = (self.t_clip - times[..., None]) / tau[..., None]        # (B,2,N)
        inside = (u > 0) & (u < 1)
        s = torch.sin(math.pi * u.clamp(0, 1)).clamp_min(1e-6) ** 1.5
        p = torch.where(inside, s, torch.zeros_like(s))
        return p * (amps / (tau * self.fs * PULSE_AREA))[..., None]

    def synth(self, times, legs, amps, tau=None):
        """amps (B,2,n_bands): 단위 펄스 * 대역별 모달 응답 에 대역별 크기를 곱해 합산."""
        P = torch.fft.rfft(self.pulses(times, legs, torch.ones_like(times), tau), n=self.nfft)     # (B,2,F)
        H = torch.fft.rfft(self.modal_ir_bands(), n=self.nfft)[:, legs].permute(1, 2, 0, 3)   # (B,2,nb,F)
        E = torch.fft.rfft(self.env_ir(), n=self.nfft)
        Y = (P[:, :, None] * amps[..., None] * H).sum((1, 2)) * E
        return torch.fft.irfft(Y, n=self.nfft)[:, :self.N]

    def forward(self, td, legs, idx=None, feats=None, jitter=True):
        """→ dict(y=착지 소리 파형 (B,N), times, legs, amps, tau)"""
        amps = torch.exp(self.log_amp(legs, idx, feats))
        times = self.impact_times(td, legs, idx, jitter)
        tau = self.tau_of(legs, feats)
        return dict(y=self.synth(times, legs, amps, tau), times=times, legs=legs, amps=amps, tau=tau)

    # ------------------------------------------------------------ 배경 소음
    def _interp(self, v, bins):
        pos = torch.linspace(0, len(v) - 1, bins, device=v.device)
        lo = pos.floor().long().clamp(max=len(v) - 2)
        w = pos - lo
        return v[lo] * (1 - w) + v[lo + 1] * w

    def expected_power(self, n_fft, n_frames, out=None):
        """배경 소음의 STFT 파워 기대값 (1, bins, 1). 정규화: 분산 σ²(f) 소음 → E|X|² = σ²(f) Σw².
        out 은 예전 호출과의 호환용 (쓰지 않음)."""
        hop = n_fft // 4
        bins = n_fft // 2 + 1
        winE = getattr(self, f'win{n_fft}').pow(2).sum()
        return torch.exp(self._interp(self.noise0, bins))[None, :, None] * winE

    def _shaped_noise(self, n, log_psd, generator):
        bins = self.N // 2 + 1
        w = torch.randn(n, self.N, generator=generator, device=log_psd.device)
        return torch.fft.irfft(torch.fft.rfft(w) * torch.exp(self._interp(log_psd, bins)).sqrt(), n=self.N)

    def sample_noise(self, n, generator=None):
        """배경 소음 실현값 (n, N)."""
        return self._shaped_noise(n, self.noise0, generator)

    def sample_impact(self, out, generator=None):
        """착지 소리 (배경 제외) (B, N). 확률적 성분이 없어 결정적 파형과 같다."""
        return out['y']

    def sample(self, out, generator=None):
        """한 번의 실현값: 착지 소리 + 배경 소음 (B, N). 듣기·레벨 비교용."""
        return self.sample_impact(out, generator) + self.sample_noise(len(out['y']), generator)

    # ------------------------------------------------------------ 보상용 기대 에너지
    def _weights(self, bins, weighting):
        f = torch.linspace(0, self.fs / 2, bins, device=self.noise0.device)
        return a_weight_power(f) if weighting == 'A' else torch.ones_like(f)

    def impact_energy(self, out, window=(0., .08), weighting='A'):
        """창 [window] (세트 첫 착지 기준) 의 착지 소리 평균 파워 (B,) — 배경 제외.
        weighting='A' 면 A-가중, None 이면 무가중."""
        n0 = int(round((self.pre + window[0]) * self.fs)); n1 = int(round((self.pre + window[1]) * self.fs))
        bins = self.N // 2 + 1
        W = self._weights(bins, weighting)
        y = torch.fft.irfft(torch.fft.rfft(out['y']) * W.sqrt(), n=self.N) if weighting else out['y']
        return y[:, n0:n1].pow(2).mean(1)

    def background_energy(self, weighting='A'):
        """배경소음 기대 평균 파워 (스칼라)."""
        bins = self.N // 2 + 1
        return (torch.exp(self._interp(self.noise0, bins)) * self._weights(bins, weighting)).mean()


# ---------------------------------------------------------------- 손실
def power_spec(x, n_fft, window):
    X = torch.stft(x, n_fft, hop_length=n_fft // 4, window=window, center=True, return_complex=True)
    return X.real ** 2 + X.imag ** 2                                 # (B,bins,frames)


def _terms(Sp, Sx, eps):
    """IS 발산 (지수분포 음의 로그우도 - 상수), 로그 스펙트럼 L1, spectral convergence — (B,) 값."""
    r = (Sx + eps) / (Sp + eps)
    is_div = (r - torch.log(r) - 1).mean((1, 2))
    lsd = torch.log(r).abs().mean((1, 2))
    sc = torch.linalg.norm((Sx.sqrt() - Sp.sqrt()).flatten(1), dim=1) / torch.linalg.norm(Sx.sqrt().flatten(1), dim=1)
    return is_div, lsd, sc


def spectral_terms(out, x, model, fft_sizes=None, bands=True):
    """해상도 평균 (IS, LSD, SC). out=None 이면 배경 소음만.

    bands=True (기본): 파워를 로그 간격 대역(40 Hz~20 kHz, 옥타브당 6개)으로 합산한 뒤 비교.
    선형 bin 으로 비교하면 bin 대부분이 소음이 지배하는 고주파라, 착지 소리 크기를 좌우하는
    50~1000 Hz 가 손실에서 거의 무시된다 (v3/v4 실험).

    배경 소음을 기대 파워로 더하므로 IS(=파워의 지수분포 우도)가 맞는 손실이다.
    로그 L1 은 랜덤 소음의 중앙값(평균의 ln2배, -1.6 dB)을 맞추게 돼 레벨이 낮게 치우친다.
    """
    res = []
    for n in (fft_sizes or model.fft_sizes):
        win = getattr(model, f'win{n}')
        Sx = power_spec(x, n, win)
        Sp = model.expected_power(n, Sx.shape[-1], out)
        if out is not None:
            Sp = Sp + power_spec(out['y'], n, win)
        Sp = Sp.expand_as(Sx)
        if bands:
            M = getattr(model, f'band{n}')
            Sx = torch.einsum('kf,bft->bkt', M, Sx); Sp = torch.einsum('kf,bft->bkt', M, Sp)
        res.append(_terms(Sp, Sx, 1e-14 * win.pow(2).sum()))
    return tuple(torch.stack(v).mean(0) for v in zip(*res))


def template_terms(x, templates, fft_sizes=FFT_SIZES, windows=None, band_mats=None):
    """기준선: 학습 세트 평균 파워 스펙트로그램을 그대로 예측. band_mats 가 있으면 대역 합산 후 비교."""
    res = []
    for n in fft_sizes:
        Sx = power_spec(x, n, windows[n]); Sp = templates[n].expand_as(Sx)
        if band_mats is not None:
            Sx = torch.einsum('kf,bft->bkt', band_mats[n], Sx); Sp = torch.einsum('kf,bft->bkt', band_mats[n], Sp)
        res.append(_terms(Sp, Sx, 1e-14 * windows[n].pow(2).sum()))
    return tuple(torch.stack(v).mean(0) for v in zip(*res))
