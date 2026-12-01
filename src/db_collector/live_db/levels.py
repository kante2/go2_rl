"""Microphone level math, shared units with QPace training (go2_qpace noise_condition.py).

  meansq_db  : A-weighted mean square of the raw mic signal [dB re FS²] (UMIK-1 S16 at 48 kHz)
  robot_db   : robot-only noise power in TARGET_DB units [dB re FS²/s]
               = 10·log10(max(P_total − P_background, 0)) − 10·log10(0.08)
               (background = robot standing, motors on: −63.2 dB re FS²; 0.08 s noise-model window)
  spl_dba    : approximate sound pressure level at the mic [dBA SPL] = meansq_db + 118.0 (±1–3 dB, uncalibrated)

A-weighting: digital bilinear A filter applied in the time domain (streaming FFT convolution), numpy only.
"""

import math

import numpy as np

FS = 48000
BACKGROUND_MEANSQ_DB = -63.2   # go2_qpace noise_condition.py (2026-11-30)
NOISE_MODEL_WINDOW_S = 0.08
WINDOW_OFFSET_DB = -10.0 * math.log10(NOISE_MODEL_WINDOW_S)  # +10.97 dB
SPL_OFFSET_DB = 118.0          # go2_qpace diffimpact.py (provisional UMIK-1 calibration)
FLOOR_DB = -120.0


def a_weight_response(freqs, fs=FS):
    """Complex response of the digital (bilinear-transform) IEC 61672 A-weighting filter, 0 dB at 1 kHz.

    Same filter as scipy bilinear_zpk + sosfilt of the analog A curve: it reproduces the documented
    background −63.2 dB (robot standing) and −89.9 dB (robot off) from the 11/26 recordings.
    """
    poles = np.array([-2 * np.pi * 20.598997] * 2 + [-2 * np.pi * 107.65265, -2 * np.pi * 737.86223]
                     + [-2 * np.pi * 12194.217] * 2)
    gain = (2 * np.pi * 12194.217) ** 2 * 10 ** (1.9997 / 20)
    k2 = 2.0 * fs
    # Bilinear zpk: 4 analog zeros at 0 → z = 1; the 2 extra zeros at infinity → z = −1.
    zeros_d = np.array([1.0] * 4 + [-1.0] * 2)
    poles_d = (k2 + poles) / (k2 - poles)
    gain_d = gain * np.real(k2 ** 4 / np.prod(k2 - poles))
    z = np.exp(2j * np.pi * np.asarray(freqs, dtype=np.float64) / fs)
    return gain_d * np.prod(z[:, None] - zeros_d, axis=1) / np.prod(z[:, None] - poles_d, axis=1)


def a_weight_impulse(length=12000, fs=FS):
    """Causal impulse response of the A filter, truncated to `length` samples (0.25 s at 48 kHz).

    The slowest poles (20.6 Hz, double) decay with τ ≈ 7.7 ms, so the dropped tail is negligible.
    """
    n = 1 << 18
    h = np.fft.irfft(a_weight_response(np.fft.rfftfreq(n, 1.0 / fs), fs), n)
    return h[:length]


class AWeightFilter:
    """Streaming A-weighting (overlap-add FFT convolution), int16 chunks in → float samples [FS] out."""

    def __init__(self, length=12000):
        self.h = a_weight_impulse(length)
        self.tail = np.zeros(len(self.h) - 1)
        self.spectra = {}

    def process(self, samples):
        x = np.asarray(samples, dtype=np.float64) / 32768.0
        if not len(x):
            return x
        size = 1 << int(np.ceil(np.log2(len(x) + len(self.h) - 1)))
        if size not in self.spectra:
            self.spectra[size] = np.fft.rfft(self.h, size)
        y = np.fft.irfft(np.fft.rfft(x, size) * self.spectra[size], size)[:len(x) + len(self.h) - 1]
        y[:len(self.tail)] += self.tail
        out, self.tail = y[:len(x)].copy(), y[len(x):].copy()  # tail is always len(h) − 1
        return out


def power_db(power):
    return 10.0 * math.log10(power) if power > 0 else FLOOR_DB


def robot_db(meansq, background_db=BACKGROUND_MEANSQ_DB):
    """Robot-only level in TARGET_DB units; None when not above the background."""
    excess = meansq - 10 ** (background_db / 10)
    return power_db(excess) + WINDOW_OFFSET_DB if excess > 0 else None
