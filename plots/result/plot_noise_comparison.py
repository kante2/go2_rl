#!/usr/bin/python3 -s
"""Render calibrated A-weighted sound levels for the three walking policies."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys

# On this Ubuntu workstation, system Matplotlib uses the system NumPy ABI.
if (__name__ == "__main__" and not sys.flags.no_user_site
        and sys.prefix == sys.base_prefix
        and Path(sys.executable).resolve() == Path("/usr/bin/python3").resolve()
        and Path("/usr/lib/python3/dist-packages/matplotlib").is_dir()):
    os.execv(sys.executable, [sys.executable, "-s", *sys.argv])

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt


import numpy as np


SRC_DIR = Path(__file__).resolve().parents[2] / "src"
DATA_DIR = SRC_DIR / "sim_to_real_data" / "real_sim"
CALIBRATION = SRC_DIR / "db_collector" / "config" / "7208479.txt"
CONTROLLER_TRIAL = SRC_DIR / "db_preprocessing/dataset/1104/test/0.6_5.npz"


@dataclass(frozen=True)
class Policy:
    name: str
    speed: float
    color: str
    style: str
    recordings: tuple


POLICIES = (
    Policy("Controller", 0.6, "#0072B2", "-.", (CONTROLLER_TRIAL,)),
    Policy("Baseline", 0.5, "#666666", "--", (
        DATA_DIR / "baseline_0.5_0.5_0.5_v1_20261127_194327.npz",
        DATA_DIR / "baseline_0.5_0.5_0.5_v2_20261127_194343.npz",
    )),
    Policy("QPace", 0.5, "#D55E00", "-", (
        DATA_DIR / "qpace_0.5_0.5_0.5_v3_20261127_193019.npz",
    )),
)
CONDITION_NOTE = "Nominal 0.5 m/s comparison. Controller commanded at 0.6 m/s."
GAIN_NOTE = "Controller estimate assumes the same recording gain."
BIN_EDGES = np.arange(50) * 0.1  # Seconds after the forward command.
BIN_CENTERS = (BIN_EDGES[1:] + BIN_EDGES[:-1]) / 2
OUTPUT = Path(__file__).with_name("noise_comparison.png")


def calibration():
    with CALIBRATION.open() as source:
        header = source.readline()
        sens = float(re.search(r"Sens Factor\s*=\s*([-+\d.]+)dB", header).group(1))
        frequencies, response = np.loadtxt(source, unpack=True)
    # Use the original plot's 0 dB capture gain. The Controller trial has no gain metadata.
    offset = 94.0 + 24.0 - sens
    return frequencies, response, offset


def a_weighting_gain(frequency):
    """Linear amplitude response of the A-weighting curve before normalization."""
    f2 = np.square(frequency)
    return (12194.217**2 * f2**2 /
            ((f2 + 20.598997**2) * np.sqrt((f2 + 107.65265**2) * (f2 + 737.86223**2))
             * (f2 + 12194.217**2)))


def recording_power(filename, speed, frequencies, response):
    with np.load(filename) as data:
        samples = data["audio"].astype(np.float64) / 32768.0  # Mono PCM16
        sample_rate = data["fs"].item()
        if "cmd_vel" in data:
            at_speed = np.isclose(data["cmd_vel"][:, 0], speed)
            start_time = data["cmd_t"][at_speed][0]
        else:
            if not np.isclose(json.loads(data["meta"].item())["vx"], speed):
                raise ValueError(f"{filename} has an unexpected forward command")
            start_time = data["ev_t"][data["ev_label"] == "move_start"].item()
        start = start_time - data["audio_t0"].item()
        edges = ((start + BIN_EDGES) / data["audio_slope"].item()).astype(int)
    if edges[0] < 0 or edges[-1] > len(samples):
        raise ValueError(f"{filename} does not cover the comparison interval")

    # Invert the microphone response, referenced to the 1 kHz sensitivity.
    # Filter the whole recording before dividing it into 100 ms RMS windows.
    fft_hz = np.fft.rfftfreq(len(samples), 1 / sample_rate)
    band = (fft_hz >= 20) & (fft_hz <= 20_000)
    log_hz = np.log(frequencies)
    response_db = np.interp(np.log(fft_hz[band]), log_hz, response)
    reference_db = np.interp(np.log(1000), log_hz, response)
    spectrum = np.fft.rfft(samples)
    spectrum[~band] = 0
    spectrum[band] *= 10 ** ((reference_db - response_db) / 20)
    spectrum[band] *= a_weighting_gain(fft_hz[band]) / a_weighting_gain(1000.0)
    corrected = np.fft.irfft(spectrum, n=len(samples))
    power = corrected ** 2
    bins = [power[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]
    return bins, power[edges[0]:edges[40]].mean()


def measurements():
    frequencies, response, offset = calibration()
    for policy in POLICIES:
        trials = [recording_power(f, policy.speed, frequencies, response) for f in policy.recordings]
        bins, summaries = zip(*trials)
        levels = offset + 10 * np.log10(np.mean(bins, axis=0))
        total = offset + 10 * np.log10(np.mean(summaries))
        yield policy, levels, total


def main():
    wine_font = Path.home() / ".wine/drive_c/windows/Fonts/times.ttf"
    if wine_font.is_file():
        font_manager.fontManager.addfont(str(wine_font))
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.65,
        "axes.grid": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "path.simplify": False,
    })

    fig, ax = plt.subplots(figsize=(7.0, 2.65))
    for policy, levels, total in measurements():
        ax.plot(BIN_CENTERS, levels, color=policy.color, linestyle=policy.style, linewidth=1.1,
                label=f"{policy.name} (4 s: {total:.2f} dBA)")
    ax.set(xlabel="Time since forward command (s)", ylabel="100 ms sound level (dBA)", xlim=(0, 4.9))
    ax.margins(y=0.04)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3,
              frameon=False, fontsize=8, handlelength=2.7, borderaxespad=0.15)
    fig.text(0.5, 0.015, CONDITION_NOTE + "\n" + GAIN_NOTE, ha="center", fontsize=8)
    fig.tight_layout(pad=0.3, rect=(0, 0.14, 1, 1))
    fig.savefig(OUTPUT, dpi=600)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
