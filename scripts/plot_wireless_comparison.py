"""Plot real Go2 wireless walking trials. Rebuild with python3 -s scripts/plot_wireless_comparison.py."""
import argparse
import csv
import hashlib
import json
import re
import sys
import textwrap
import wave
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from db_collector.live_db.levels import AWeightFilter, FS, power_db
from db_preprocessing.scripts.leg_odometry import estimate_leg_odometry


SPEEDS = (0.2, 0.4, 0.6, 0.8, 1.0)
MIC_FILE = ROOT / "src/db_collector/7208479.txt"
SPORT_DATA = ROOT / "src/db_preprocessing/dataset/1104"
SPORT_QUALITY = ROOT / "src/db_preprocessing/preprocessed/1104"
WINDOW = 0.5  # Non-overlapping seconds within each settled segment, for descriptive IQRs.
# Checkpoint, recorded experiment condition and figure color.
MODELS = {
    "Baseline": ("model_34997.pt", None, "#238ed2"),
    "QuietPaw": ("model_quietpaw_15_low.pt", "quietness=0.5", "#489e32"),
    "QPace": ("model_qpace_7500.pt", "target_db=-52.2", "#df5277"),
    "Go2 Sport Mode": (None, None, "#63449b"),
}
METRICS = {
    "estimated_laeq_dba": ("walking_noise_level", "Estimated sound level, $L_{Aeq}$ (dBA)"),
    "tracking_mae_mps": ("velocity_tracking_error", "Velocity tracking MAE (m/s)"),
}


class MicCalibration:
    """UMIK-1 on-axis response and the project's provisional ALSA 0 dB / 18 dB internal gain scale."""
    def __init__(self, path):
        with path.open() as stream:
            header = stream.readline()
            match = re.search(r"Sens Factor\s*=\s*([-+.\d]+)\s*dB,\s*SERNO:\s*(\d+)", header)
            if not match:
                raise ValueError(f"Missing UMIK sensitivity or serial in {path}")
            self.sensitivity = float(match[1])
            self.serial = match[2]
            freq, response = np.loadtxt(stream, unpack=True)
        if (not np.isfinite([freq, response]).all() or freq[0] <= 0 or not np.all(np.diff(freq) > 0)
                or not freq[0] <= 1000 <= freq[-1]):
            raise ValueError(f"Invalid microphone response in {path}")
        self.log_freq = np.log(freq)
        self.response_db = response - np.interp(np.log(1000), self.log_freq, response)
        # See src/diffimpact/README.md. The fixed -0.3 dB landing-noise approximation
        # there is replaced by correction of this recording's actual spectrum below.
        self.spl_offset = 94.0 + 24.0 - self.sensitivity

    def correct(self, signal):
        """Invert the measured response, log-interpolating dB and holding the endpoints."""
        if not len(signal):
            return signal
        pad = min(FS // 2, len(signal))
        padded = np.pad(signal, pad, mode="symmetric")
        n = next_fast_len(len(padded), real=True)
        freq = rfftfreq(n, 1 / FS)
        log_freq = np.log(np.maximum(freq, np.exp(self.log_freq[0])))
        gain = 10 ** (-np.interp(log_freq, self.log_freq, self.response_db) / 20)
        return irfft(rfft(padded, n) * gain, n)[pad:pad + len(signal)]


def select_takes(data_dir):
    """Prefer a saved live run over a partial run, then the highest recorder take number."""
    selected = {}
    for path in sorted(data_dir.glob("*/metadata.json")):
        meta = json.loads(path.read_text())
        status = meta["status"]
        if status not in ("saved", "partial") or not meta["execute"]:
            continue
        for model, (checkpoint, condition, _) in MODELS.items():
            if checkpoint is None or meta["model"] != checkpoint:
                continue
            if condition and condition not in (meta["condition"] or "").split():
                continue
            speed = meta["start_vx_limit"]
            if speed not in SPEEDS:
                continue
            number = int(path.parent.name.rsplit("_", 1)[1])
            rank = (status == "saved", number)
            key = model, speed
            if key not in selected or rank > selected[key][0]:
                selected[key] = rank, path.parent, meta
    return {key: [(folder.name, folder, meta)] for key, (_, folder, meta) in selected.items()}


def sport_metadata(path, delay):
    with np.load(path, allow_pickle=False) as data:
        settings = json.loads(data["meta"].item())
        speed = settings["vx"]
        if not settings["move"] or speed not in SPEEDS or settings["vy"] != 0 or settings["vyaw"] != 0:
            raise ValueError(f"{path}: expected a forward Sport Move trial")
        times = data["ev_t"]
        labels, api = data["ev_label"], data["ev_api"]
        starts = times[(labels == "move_start") & (api == 1008)]
        stops = times[(labels == "move_stop") & (api == 1003)]
        if len(starts) != 1 or len(stops) != 1 or not starts[0] < stops[0]:
            raise ValueError(f"{path}: expected one Move followed by one StopMove")
        step = data["audio_slope"].item()
        # The 1104 preprocessor dates PCM[0] at t0 + step and looks up
        # raw audio at robot_time + delay (apply_audio_delay).
        audio_start = data["audio_t0"].item() + step - delay
    return speed, dict(archive=path, status="saved", condition="Sport Move", stop_reason="StopMove",
                       start_monotonic=starts.item(), end_monotonic=stops.item(),
                       audio_start_monotonic=audio_start, audio_seconds_per_sample=step)


def select_sport_takes():
    by_speed = {}
    raw_files = json.loads((SPORT_QUALITY / "split.json").read_text())["raw_files"]
    digests = {(entry["split"], entry["trial"]): entry["sha256"] for entry in raw_files}
    for split in ("train", "test"):
        with (SPORT_QUALITY / split / "quality.csv").open(newline="") as stream:
            report = list(csv.DictReader(stream))
        names = [row["trial"] for row in report]
        if sorted(names) != sorted(name for group, name in digests if group == split):
            raise ValueError(f"{split}: 1104 quality report disagrees with the recording manifest")
        for row in report:
            if row["status"] != "pass" or row["included_in_all_trials"] != "True":
                continue
            trial = row["trial"]
            path = SPORT_DATA / split / f"{trial}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != digests[split, trial]:
                raise ValueError(f"{path}: raw recording differs from the synchronization report")
            speed, meta = sport_metadata(path, float(row["audio_delay_s"]))
            by_speed.setdefault(("Go2 Sport Mode", speed), []).append(
                (path.relative_to(SPORT_DATA).as_posix(), path.parent, meta))
    return by_speed


def steady_intervals(t, cmd, sequence, target, record_end):
    """Return [first row, past-last row, end time) for each settled command interval."""
    if len(t) < 2:
        return []
    dt = np.diff(t)
    if not np.all(np.isfinite(t)) or np.any(dt <= 0):
        raise ValueError("Policy timestamps must increase strictly")
    continuous = (dt <= 0.05) & (np.diff(sequence) == 1)
    good = ((np.abs(cmd[:, 0] - target) <= 0.02 + 1e-9)
            & (np.abs(cmd[:, 1]) <= 0.02) & (np.abs(cmd[:, 2]) <= 0.05))
    starts = np.flatnonzero(good & ~np.r_[False, good[:-1] & continuous])
    stops = np.flatnonzero(good & ~np.r_[good[1:] & continuous, False]) + 1
    intervals = []
    for first, stop in zip(starts, stops):
        start = np.searchsorted(t, t[first] + 0.5)
        if start >= stop:
            continue
        # A command applies until the next sample. Do not fill an unobserved gap.
        end = t[stop] if stop < len(t) else record_end
        if stop == len(t) or not continuous[stop - 1]:
            end = min(end, t[stop - 1] + 0.02)
        intervals.append((start, stop, min(end, record_end)))
    return intervals


def load_sport_take(meta, target):
    path = meta["archive"]
    with np.load(path, allow_pickle=False) as data:
        state_t = data["ls_t"]
        if not np.isfinite(state_t).all() or np.any(np.diff(state_t) <= 0):
            raise ValueError(f"{path}: LowState timestamps must increase strictly")
        # One actual LowState per 20 ms bin to match the recorded RL policy cadence.
        # Retain bin numbers so the shared estimators see any missed bins as gaps.
        start, stop = meta["start_monotonic"], meta["end_monotonic"]
        active = np.flatnonzero((state_t >= start) & (state_t < stop))
        bins = np.floor((state_t[active] - start) / .02).astype(int)
        sequence, first = np.unique(bins, return_index=True)
        indices = active[first]
        t = state_t[indices]
        rows = {key: data[key][indices] for key in ("ls_tick", "ls_ff", "ls_q", "ls_dq", "ls_gyro")}
        odom = estimate_leg_odometry(dict(rows, policy_t=t, sequence=sequence))
        cmd = np.zeros((len(t), 3))
        cmd[:, 0] = target
        intervals = steady_intervals(t, cmd, sequence, target, stop)
        pcm = data["audio"]
        if data["fs"].item() != FS or pcm.ndim != 1 or pcm.dtype != np.int16:
            raise ValueError(f"{path}: expected mono 16-bit PCM at {FS} Hz")
        clock_step = meta["audio_seconds_per_sample"]
        if not np.isfinite([meta["audio_start_monotonic"], clock_step]).all() or clock_step <= 0:
            raise ValueError(f"{path}: invalid fitted audio clock")
    return t, np.abs(target - odom["leg_odom_vx"]), odom["leg_odom_valid"], intervals, pcm


def load_wireless_take(folder, meta, target):
    with np.load(folder / "velocity.npz", allow_pickle=False) as data:
        t = data["policy_t"]
        cmd = data["policy_cmd"]
        # Takes recorded before leg odometry can still contribute an audio measurement.
        velocity = data.get("leg_odom_vx", np.full(len(t), np.nan))
        valid = data.get("leg_odom_valid", np.zeros(len(t), dtype=bool)) & np.isfinite(velocity)
        error = np.abs(cmd[:, 0] - velocity)
        intervals = steady_intervals(t, cmd, data["sequence"], target, meta["end_monotonic"])
    with wave.open(str(folder / "audio.wav"), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, FS):
            raise ValueError(f"{folder}: expected mono 16-bit PCM at {FS} Hz")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    if len(pcm) != meta["audio_samples"]:
        raise ValueError(f"{folder}: WAV length disagrees with metadata")
    return t, error, valid, intervals, pcm


def measure(folder, meta, target, calibration):
    if "archive" in meta:
        t, error, valid, intervals, pcm = load_sport_take(meta, target)
    else:
        t, error, valid, intervals, pcm = load_wireless_take(folder, meta, target)

    # Filter continuously, before masking, to preserve filter history at the start of each interval.
    filtered = AWeightFilter().process(pcm)
    corrected = calibration.correct(filtered)
    audio_start = meta["audio_start_monotonic"]
    step = meta["audio_seconds_per_sample"]
    if audio_start is None or not len(pcm):
        intervals = []  # No timestamps shared with the recording for this take.
    mask = np.zeros(len(t), dtype=bool)
    energy = 0.0
    calibrated_energy = 0.0
    noise_windows = []
    tracking_windows = []
    samples = 0
    for first, stop, end in intervals:
        left = max(t[first], meta["start_monotonic"], audio_start)
        right = min(end, audio_start + len(pcm) * step)
        if right <= left:
            continue
        i, j = np.clip(np.ceil((np.array([left, right]) - audio_start) / step).astype(int), 0, len(pcm))
        if j <= i:
            continue
        section = filtered[i:j]
        energy += np.sum(section ** 2)
        calibrated_energy += np.sum(corrected[i:j] ** 2)
        samples += j - i
        mask[first:stop] = (t[first:stop] >= left) & (t[first:stop] < right)
        # Do not bridge turns or gaps. Short remainders still contribute to the main markers.
        edges = left + np.arange(int((right - left) / WINDOW) + 1) * WINDOW
        pcm_edges = np.clip(np.ceil((edges - audio_start) / step).astype(int), i, j)
        policy_edges = np.searchsorted(t, edges)
        for k in range(len(edges) - 1):
            block = corrected[pcm_edges[k]:pcm_edges[k + 1]]
            noise_windows.append(power_db(np.mean(block ** 2)) + calibration.spl_offset)
            window = slice(policy_edges[k], policy_edges[k + 1])
            errors = error[window][valid[window]]
            if len(errors):
                tracking_windows.append(errors.mean())
    usable = mask & valid
    result = dict(steady_seconds=samples * step, steady_policy_samples=int(mask.sum()),
                valid_velocity_samples=int(usable.sum()), audio_samples=samples,
                tracking_mae_mps=float(error[usable].mean()) if usable.any() else None,
                noise_a_dbfs=power_db(energy / samples) if samples else None,
                estimated_laeq_dba=(power_db(calibrated_energy / samples) + calibration.spl_offset
                                    if samples else None))
    return result, {"estimated_laeq_dba": noise_windows, "tracking_mae_mps": tracking_windows}


def measure_group(takes, speed, calibration):
    results = []
    windows = {key: [] for key in METRICS}
    for _, folder, meta in takes:
        result, blocks = measure(folder, meta, speed, calibration)
        if "archive" in meta and any(result[key] is None for key in METRICS):
            raise ValueError(f"{meta['archive']}: no usable paired noise and velocity measurement")
        results.append(result)
        for key in METRICS:
            windows[key].extend(blocks[key])

    combined = results[0].copy()
    if len(results) > 1:
        for key in ("steady_seconds", "steady_policy_samples", "valid_velocity_samples", "audio_samples"):
            combined[key] = sum(result[key] for result in results)
        combined["tracking_mae_mps"] = np.mean([result["tracking_mae_mps"] for result in results])
        # Give each trial equal weight in linear power, independent of its usable duration.
        for key in ("estimated_laeq_dba", "noise_a_dbfs"):
            levels = np.array([result[key] for result in results])
            combined[key] = power_db(np.mean(10 ** (levels / 10)))
    for key, values in windows.items():
        combined[key + "_windows"] = len(values)
        if len(values) >= 2:
            combined[key + "_p25"], combined[key + "_p75"] = np.percentile(values, [25, 75])
    return combined


def summarize(data_dir, calibration):
    selected = select_takes(data_dir)
    selected.update(select_sport_takes())
    if not selected:
        raise ValueError(f"No matching wireless walking runs in {data_dir}")
    rows = []
    for model, (checkpoint, _, _) in MODELS.items():
        source = SPORT_DATA if checkpoint is None else data_dir
        source = source.relative_to(ROOT) if source.is_relative_to(ROOT) else source
        for speed in SPEEDS:
            row = dict(model=model, checkpoint=checkpoint, command_speed_mps=speed, status="missing",
                       take=None, take_count=0, condition=None, stop_reason=None, steady_seconds=0.,
                       source=str(source),
                       steady_policy_samples=0, valid_velocity_samples=0, audio_samples=0,
                       tracking_mae_mps=None, noise_a_dbfs=None, estimated_laeq_dba=None,
                       mic_calibration_file=MIC_FILE.name, mic_serial=calibration.serial,
                       mic_sens_db=calibration.sensitivity,
                       assumed_alsa_gain_db=0, assumed_internal_gain_db=18, spl_offset_db=calibration.spl_offset)
            for key in METRICS:
                row.update({key + "_windows": 0, key + "_p25": None, key + "_p75": None})
            if (model, speed) in selected:
                takes = selected[model, speed]
                meta = takes[0][2]
                row.update(status=meta["status"], take=";".join(name for name, _, _ in takes),
                           take_count=len(takes), condition=meta["condition"], stop_reason=meta["stop_reason"])
                row.update(measure_group(takes, speed, calibration))
            rows.append(row)
    return rows


def draw_panel(ax, rows, metric):
    for model, (_, _, color) in MODELS.items():
        series = [row for row in rows if row["model"] == model]
        if not series:
            continue
        def saved_values(key):
            return np.array([r[key] if r["status"] == "saved" else None for r in series], dtype=float)
        ax.fill_between(SPEEDS, saved_values(metric + "_p25"), saved_values(metric + "_p75"),
                        facecolor=color, edgecolor="none", alpha=.17)
        ax.plot(SPEEDS, saved_values(metric), color=color, marker="s", markersize=5,
                linewidth=1.35, markeredgewidth=.6, label=model)
        for row in series:
            if row["status"] == "partial" and row[metric] is not None:
                ax.plot(row["command_speed_mps"], row[metric], marker="s", ms=6, ls="none",
                        markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.6)
    ax.set(xlim=(.16, 1.04), xticks=SPEEDS, xlabel="Commanded forward speed (m/s)", ylabel=METRICS[metric][1])
    ax.set_xticklabels([f"{v:.1f}" for v in SPEEDS])
    if metric == "tracking_mae_mps":
        ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(True, color="#b8b8b8", linewidth=.65)
    ax.tick_params(direction="out", length=3.5, width=.85)
    ax.set_axisbelow(True)


def save_figure(rows, metrics, name, out_dir):
    paired = len(metrics) == 2
    fig, axes = plt.subplots(1, len(metrics), figsize=(8.6 if paired else 5.6, 4.65), squeeze=False)
    fig.subplots_adjust(left=.09 if paired else .15, right=.98, bottom=.29, top=.85, wspace=.33)
    for ax, metric in zip(axes[0], metrics):
        draw_panel(ax, rows, metric)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .98), ncol=len(labels),
                        handlelength=1.7, handletextpad=.55, columnspacing=1.4,
                        frameon=True, fancybox=False, borderpad=.45)
    legend.get_frame().set(edgecolor="#c3c3c3", linewidth=.7, facecolor="white")
    counts = [str(r["take_count"]) for r in rows if r["model"] == "Go2 Sport Mode"]
    notes = []
    if counts:
        notes.append(f"Sport Mode (1104) averages {', '.join(counts)} runs in ascending speed order.")
    notes.append("Shading shows the middle 50% of 0.5 s windows.")
    if "tracking_mae_mps" in metrics:
        notes.append("Forward speed is estimated from stance-leg kinematics.")
    if "estimated_laeq_dba" in metrics:
        notes.append(f"UMIK-1 #{rows[0]['mic_serial']} SPL estimate assumes 0 dB capture gain and 18 dB internal gain.")
    missing = [f"{r['model']} {r['command_speed_mps']:.1f} m/s" for r in rows if r["status"] == "missing"]
    if any(r["status"] == "partial" for r in rows):
        notes.append("Open square indicates a partial take.")
    if missing:
        notes.append("Missing measurement at " + ", ".join(missing) + ".")
    caption = textwrap.fill(" ".join(notes), width=113 if paired else 74)
    fig.text(.06 if paired else .08, .045, caption, va="bottom", fontsize=8.5, linespacing=1.35,
             fontfamily="DejaVu Serif", color="#292929")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "scripts/wireless_control/data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "plots/result")
    args = parser.parse_args()
    calibration = MicCalibration(MIC_FILE)
    rows = summarize(args.data_dir, calibration)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    for metric in METRICS:
        save_figure(rows, [metric], METRICS[metric][0], args.out_dir)
    policy_rows = [row for row in rows if row["checkpoint"] is not None]
    save_figure(policy_rows, list(METRICS), "walking_noise_and_tracking", args.out_dir)
    with (args.out_dir / "comparison_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote individual and paired figures (PNG/PDF) and comparison_summary.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
