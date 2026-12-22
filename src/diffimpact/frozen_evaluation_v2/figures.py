"""Paper figures generated exclusively from the released tables."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from extract import OUT, RID, D1, D2, DIAG

orange = "#bc481b"
blue = "#126193"
navy = "#193447"
grey = "#607b8e"
teal = "#068073"
colors = [orange, blue]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a3b5be",
        "axes.grid": True,
        "grid.linewidth": 0.6,
        "grid.color": "#e0e8ec",
        "axes.axisbelow": True,
        "axes.titlesize": 11,
        "font.size": 10,
        "axes.titleweight": "bold",
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "lines.linewidth": 2,
    }
)
examples = [
    "tangent_peak_20_50",
    "mean_mass",
    "work_abs_0_20",
    "power_peak_0_20",
    "estimated_impulse_20_50",
    "gyro_peak_20_50",
    "front_reload",
    "front_knee",
]
short = [
    "Foot tangential speed · 20–50",
    "Effective mass · pre",
    "Absolute work · 0–20",
    "Peak power · 0–20",
    "Estimated impulse · 20–50",
    "Peak angular speed · 20–50",
    "Front reload · 20–50",
    "Front knee · pre",
]


def figlayout(r, c, h, title, subtitle, w=11.6, **kwargs):
    f, ax = plt.subplots(r, c, figsize=(w, h), **kwargs)
    f.suptitle(title, x=0.065, y=1 - 0.16 / h, fontsize=16, fontweight="bold", ha="left")
    f.text(0.065, 1 - 0.62 / h, subtitle, color=grey, fontsize=10)
    f.subplots_adjust(top=1 - 1.15 / h, left=0.085, right=0.97, bottom=0.6 / h, hspace=0.46, wspace=0.24)
    return f, ax


def save(f, out, name):
    for ext in ["pdf", "png"]:
        f.savefig(out / "figures" / f"{name}.{ext}", dpi=300)
    plt.close(f)


def focus(d):
    return d[(d.split == "Controller") & d.cmd.isin([0.6, 0.8])]


def lines(ax, x, cols, g):
    for diag, col in zip([D1, D2], colors):
        vals = g[g[DIAG] == diag][cols].values
        ax.plot(x, vals.mean(0), c=col, label=diag, marker="o", ms=3)
    ax.axvspan(25, 50, color="#e4eaee", alpha=0.65, zorder=-5)
    ax.set_xlim(0, 80)
    ax.set_xticks(np.arange(0, 81, 10))


def build(out):
    (out / "figures").mkdir(exist_ok=True)

    def read(k):
        return pd.read_csv(out / (k + ".csv"))

    d = read("recording_acoustics")
    ctr = d[d.split == "Controller"]
    cols = ["audio_" + str(i) + "ms" for i in range(0, 80, 5)]
    f, axs = figlayout(
        2,
        3,
        7.4,
        "01    Measured sound after first touchdown",
        "5 ms A-weighted windows  /  Equal weight per recording  /  Shading marks 25–50 ms  /  Speeds are forward commands.",
        sharex=True,
        sharey=True,
    )
    for i, (ax, (name, g)) in enumerate(
        zip(
            axs.flat,
            [("Held-out RL", d[d.split == "RL"])]
            + [(f"Controller   {v:.1f} m/s", x) for v, x in ctr.groupby("cmd")],
        )
    ):
        lines(ax, np.arange(2.5, 80, 5), cols, g)
        ax.set(title=f"{name}   ·   {g[RID].nunique()} rec.", ylim=(50, 80))
        if i % 3 == 0:
            ax.set_ylabel("Level (dBA)")
        if i >= 3:
            ax.set_xlabel("Time (ms)")
    axs[0, 0].legend(ncol=2, fontsize=9)
    save(f, out, "01_time_profiles")
    f, axs = figlayout(
        1,
        2,
        5.4,
        "02    Where the diagonal gap occurs",
        "Controller 0.6 and 0.8 m/s  /  12 recordings  /  FR+RL minus FL+RR  /  Whiskers show 95% recording bootstrap intervals.",
    )
    u = (
        read("diagonal_contrasts")
        .query("scope=='Focus'")
        .set_index("metric")
        .loc[["L0_10", "L10_25", "L25_50", "L50_80"]]
    )
    v = read("energy_decomposition").query("scope=='Focus'")
    for i, (ax, t) in enumerate(zip(axs, [u, v])):
        y = t["mean"] if not i else t.fraction * 100
        m = 100 if i else 1
        ax.bar(range(4), y, color=[grey, grey, orange, grey], width=0.62)
        ax.errorbar(
            range(4), y, yerr=[y - t.lo * m, t.hi * m - y], color=navy, fmt="none", capsize=4, lw=1.5
        )
        for j, val in enumerate(y):
            ax.text(
                j,
                t.hi.iloc[j] * m + (0.24 if not i else 2),
                f"{val:.1f}" + ("%" if i else ""),
                ha="center",
                weight="bold",
            )
        ax.set(
            xticks=range(4),
            xticklabels=["0–10", "10–25", "25–50", "50–80"],
            xlabel="Time window (ms)",
            ylim=(0, 90 if i else 10),
            ylabel="Share (%)" if i else "Mean difference (dB)",
            title="Share of the linear energy difference" if i else "Difference in measured level",
        )
    save(f, out, "02_energy_gap")
    f, axs = figlayout(
        2,
        2,
        7.9,
        "03    Frequency and time of the excess sound",
        "0.6 and 0.8 m/s  /  Averaged within-recording contrasts  /  STFT uses a 10 ms Hann window and a 2.5 ms hop.",
    )
    sp = pd.read_csv(out / "recording_stft.csv.gz")
    bands = read("band_contrasts").query("start_ms==25")
    for ax, s in zip(axs[0], [0.6, 0.8]):
        sub = sp[sp[RID].isin(ctr[ctr.cmd == s][RID])]
        a = sub.groupby(["hz", "ms", DIAG]).stft_db.mean().unstack()
        grid = (a[D1] - a[D2]).unstack().loc[100:8000]
        ax.grid(False)
        im = ax.imshow(
            grid.values,
            origin="lower",
            aspect="auto",
            extent=[3.75, 76.25, 0.05, 8.05],
            vmin=-12,
            vmax=12,
            cmap="RdBu_r",
            interpolation="nearest",
        )
        for x in [25, 50]:
            ax.axvline(x, color=navy, ls="--", lw=1)
        ax.set(
            xlabel="Time (ms)", ylabel="Frequency (kHz)", title=f"{s:.1f} m/s    ·    FR+RL minus FL+RR"
        )
        f.colorbar(im, ax=ax, label="dB", pad=0.02)
    for ax, k in zip(axs[1], ["mean", "fraction"]):
        for i, s in enumerate(["C0.6", "C0.8"]):
            b = bands[bands.scope == s]
            ax.bar(
                np.arange(9) + (i - 0.5) * 0.36,
                b[k],
                width=0.35,
                color=[teal, navy][i],
                label=s[1:] + " m/s",
            )
        ax.axhline(0, color=grey, lw=0.8)
        ax.set(
            xticks=np.arange(9),
            xticklabels=["125", "250", "500", "1k", "2k", "4k", "8k", "16k", "24k"],
            xlabel="Band upper edge (Hz)",
            ylabel="Contrast (dB)" if k == "mean" else "Energy share",
            title="25–50 ms    ·    "
            + ("level difference" if k == "mean" else "contribution to the difference"),
        )
        if k == "fraction":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    axs[1, 0].legend(
        ncol=2, loc="upper right", fontsize=8, facecolor="white", frameon=True, framealpha=0.95
    )
    save(f, out, "03_spectrum")
    z = focus(read("recording_traces"))
    f, axs = figlayout(
        3,
        2,
        9.5,
        "04    Contact dynamics and measured sound",
        "Controller 0.6 and 0.8 m/s  /  Pair-aligned recording means  /  Sensor loads are relative to the airborne reference.",
    )
    f.subplots_adjust(hspace=0.36)
    lines(axs[0, 0], np.arange(2.5, 80, 5), cols, focus(d))
    axs[0, 0].set_title("Measured level (dBA)")
    axs[0, 0].legend(ncol=2, fontsize=8)
    for ax, k, cap in zip(
        list(axs.flat)[1:],
        ["tangent", "front_load", "rear_load", "power", "gyro"],
        [
            "Mean body-relative foot speed in plane (m/s)",
            "Front foot sensor load (raw units)",
            "Rear foot sensor load (raw units)",
            "Sum of absolute joint power (W)",
            "Body angular speed (rad/s)",
        ],
    ):
        u = z.pivot(index=[RID, DIAG], columns="ms", values=k).reset_index()
        lines(ax, np.arange(0, 80, 2), list(range(0, 80, 2)), u)
        ax.set_title(cap)
    for ax in axs[-1]:
        ax.set_xlabel("Time after touchdown (ms)")
    save(f, out, "04_contact_traces")
    a = read("front_contact_audit")
    f, axs = figlayout(
        1,
        2,
        5.5,
        "05    Sensitivity to diagonal selection",
        "Controller  /  Right panel uses the front-foot onset for both selections. Single detections carry no model prediction.",
    )
    for name, col in [("FR", orange), ("FL", blue)]:
        v = a[a.leg == name].groupby("cmd").accepted.mean()
        axs[0].plot(v.index, v.values, "o-", color=col, label=name)
    axs[0].yaxis.set_major_formatter(PercentFormatter(1))
    axs[0].set(title="Accepted as a diagonal pair", ylabel="Fraction of front contacts", ylim=(0, 1.07))
    sensitivity = read("sensitivity")
    for k, t, c in [
        ("front_accepted", "Accepted only", navy),
        ("front_all", "All front contacts", teal),
    ]:
        v = sensitivity[sensitivity.check == k]
        axs[1].plot(v.cmd, v.measured_dba, "o-", label=t, color=c)
    axs[1].set(
        title="Front-right minus front-left", ylabel="Measured 0–80 ms difference (dB)", ylim=(0, 8.4)
    )
    for ax in axs:
        ax.set(xlabel="Command speed (m/s)", xticks=np.arange(0.2, 1.01, 0.2))
        ax.legend(loc="lower left", fontsize=9)
    save(f, out, "05_selection")
    f, axs = figlayout(
        1,
        2,
        6.2,
        "06    Which sensor signals follow underprediction?",
        "Partial rank correlations within recording and diagonal  /  95% recording intervals  /  Time windows in ms.",
        sharey=True,
    )
    f.subplots_adjust(left=0.255, wspace=0.14)
    r = read("residual_associations")
    for ax, (l1, l2), title in zip(
        axs, [("Train", "RL"), ("Controller", "Focus")], ["RL gait", "Controller gait"]
    ):
        for i, scope in enumerate([l1, l2]):
            z = r[r.scope == scope].set_index("feature").loc[examples]
            v = z.partial_rho
            ax.errorbar(
                v,
                np.arange(len(z)) + 0.20 * (i - 0.5),
                xerr=[v - z.lo, z.hi - v],
                fmt="o",
                color=[blue, orange][i],
                label={
                    "RL": "Held-out",
                    "Train": "Training",
                    "Controller": "All",
                    "Focus": "0.6 / 0.8 m/s",
                }[scope],
                ms=4,
                capsize=2,
                lw=1.4,
            )
        ax.axvline(0, color=grey, lw=1)
        ax.set(
            yticks=range(len(z)),
            yticklabels=short,
            xlim=(-0.55, 0.55),
            xlabel="Partial ρ",
            title=title,
            ylim=(8.5, -0.6),
        )
        ax.legend(loc="lower center", ncol=2, fontsize=9)
    save(f, out, "06_associations")
    f, axs = figlayout(
        2,
        2,
        8.4,
        "07    Transfer of physical features to simulation",
        "30 RL recording pairs  /  200 Hz on both sides  /  Points show recording medians, not simultaneous events.",
    )
    z = read("sim_real_recordings_200hz")
    for ax, k, cap in zip(
        axs.flat,
        [examples[j] for j in [0, 1, 2, 4]],
        [
            "Tangential speed, 20–50 ms (m/s)",
            "Effective mass (kg)",
            "Absolute work, 0–20 ms (J)",
            "Estimated impulse, 20–50 ms (N s)",
        ],
    ):
        a, b = z["real_" + k], z["sim_" + k]
        lo = min(a.min(), b.min())
        hi = max(a.max(), b.max())
        ax.plot([lo, hi], [lo, hi], "--", color=grey, lw=1)
        ax.scatter(a, b, color=blue, alpha=0.8, s=24)
        ax.set(title=cap, xlabel="Measured robot", ylabel="Simulation")
        ax.text(
            0.04,
            0.92,
            f'ρ = {a.corr(b,method="spearman"):.2f}',
            transform=ax.transAxes,
            backgroundcolor="white",
        )
    save(f, out, "07_transfer")


if __name__ == "__main__":
    build(OUT)
