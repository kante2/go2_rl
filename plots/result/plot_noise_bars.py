#!/usr/bin/python3 -s
"""Compare the calibrated four-second RMS levels of the three walking policies."""

import csv
import os
from pathlib import Path
import sys

# Use Ubuntu's matching system NumPy and Matplotlib, as in the time-series plot.
if (__name__ == "__main__" and not sys.flags.no_user_site
        and sys.prefix == sys.base_prefix
        and Path(sys.executable).resolve() == Path("/usr/bin/python3").resolve()
        and Path("/usr/lib/python3/dist-packages/matplotlib").is_dir()):
    os.execv(sys.executable, [sys.executable, "-s", *sys.argv])

if __package__:
    from .plot_noise_comparison import CONDITION_NOTE, GAIN_NOTE, measurements
else:
    from plot_noise_comparison import CONDITION_NOTE, GAIN_NOTE, measurements
from matplotlib import font_manager, pyplot as plt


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
        "ytick.direction": "in",
    })

    results = list(measurements())
    baseline = next(level for policy, _, level in results if policy.name == "Baseline")
    table = Path(__file__).with_name("noise_comparison.csv")
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Policy", "Nominal comparison speed (m/s)", "Command speed (m/s)",
                         "Recordings", "4 s LAeq (dBA)", "Difference from Baseline (dB)", "Note"])
        for policy, _, level in results:
            writer.writerow([policy.name, 0.5, policy.speed, len(policy.recordings),
                             f"{level:.2f}", f"{level - baseline:.2f}",
                             GAIN_NOTE if policy.name == "Controller" else ""])

    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    for policy, _, level in results:
        bars = ax.bar(policy.name, level, width=0.56, color=policy.color)
        ax.bar_label(bars, labels=[f"{level:.2f}"], padding=2, fontsize=9)

    ax.set(ylabel="4 s equivalent sound level (dBA)", ylim=(0, 75))
    ax.set_yticks(range(0, 71, 10))
    ax.tick_params(axis="x", length=0)
    ax.margins(x=0.15)
    fig.text(0.5, 0.015, CONDITION_NOTE + "\n" + GAIN_NOTE, ha="center", fontsize=8)
    fig.tight_layout(pad=0.3, rect=(0, 0.14, 1, 1))
    output = Path(__file__).with_name("noise_comparison_bars.png")
    fig.savefig(output, dpi=600)
    plt.close(fig)
    print(output)
    print(table)


if __name__ == "__main__":
    main()
