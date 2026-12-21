"""Offline, paired recontact ablation using the frozen 1026 evaluation ensembles."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "policy_evaluation"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/go2-recontact-mpl")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
import numpy as np
import pandas as pd
import torch

from common import FEATURES, OFFSET, OUT as BASE, SECTIONS, digest, write_json
import train_diffimpact as T
from diffimpact_model import DiffImpact, a_weight_power

OUT = BASE.parent / "diffimpact_recontact_ablation"
WINDOWS = {"full": (0.0, 0.080), "early": (0.0, 0.025), "late": (0.025, 0.080)}
TOL_DB = 1e-6


def load_inputs():
    roster = pd.read_csv(BASE / "dataset/dataset_split.csv")
    inference = [json.loads((BASE / s / "inference.json").read_text()) for s in SECTIONS.values()]
    assert inference[0] == inference[1]
    info = inference[0]
    train_config = BASE / "training/training_config.json"
    assert digest(train_config.read_bytes()) == info["training_config_sha256"]
    assert set(json.loads(train_config.read_text())["fit_recordings"]) == set(
        roster.query("split=='train'").recording_id
    )
    models = []
    for seed, fingerprint in zip(info["seeds"], info["checkpoint_sha256"]):
        path = BASE / "training/checkpoints" / f"seed{seed}.pt"
        assert digest(path.read_bytes()) == fingerprint
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["features"] == list(FEATURES) and ck["config"]["amp_mode"] == "phys"
        model = DiffImpact(**ck["config"])
        T.load_state(model, ck["state"])
        models.append((model.eval(), ck["feat_mu"], ck["feat_sd"]))
    refs = pd.concat(
        [pd.read_csv(BASE / sub / "event_predictions.csv") for sub in SECTIONS.values()], ignore_index=True
    )
    assert not refs.duplicated(["recording_id", "pair_index"]).any()
    assert refs.groupby("policy").size().to_dict() == {"RL": 143, "Controller": 2107}
    return roster, refs, models, info


def load_record(row, refs):
    path = BASE / "cache" / row.pair_cache
    data = T.load_pairs(path, features=list(FEATURES))
    table = refs[refs.recording_id == row.recording_id].sort_values("pair_index").reset_index(drop=True)
    np.testing.assert_array_equal(table.pair_index, np.arange(len(data["td"])))
    with np.load(path) as z:
        np.testing.assert_allclose(z["t0_abs"], table.touchdown_timestamp_s, atol=1e-7, rtol=0)
        np.testing.assert_array_equal(z["pair_legs"], table[["front_foot", "rear_foot"]])
    return data, table


def energy_average_db(levels):
    return 10 * np.log10(np.mean(10 ** (np.asarray(levels) / 10), axis=0)) + OFFSET


def evaluated_draws(model, mu, sd, data):
    scaled = dict(td=data["td"], legs=data["legs"], feats=((data["feats"] - mu) / sd).astype(np.float32))
    return T.evaluate(model, scaled, "cpu", draws=8)


@torch.no_grad()
def verify_baseline(roster, refs, models):
    differences = []
    for row in roster.query("split!='train'").itertuples():
        data, table = load_record(row, refs)
        levels = []
        for model, mu, sd in models:
            draws = evaluated_draws(model, mu, sd, data)["samples"]
            levels.append(T.predicted_level(model, draws))
        difference = np.abs(energy_average_db(levels) - table.predicted_dba.to_numpy())
        measured = T.level_window(data["audio"], models[0][0]) + OFFSET
        np.testing.assert_allclose(measured, table.measured_dba, atol=TOL_DB, rtol=0)
        if difference.max() > TOL_DB:
            raise ValueError(f"{row.recording_id}: baseline mismatch {difference.max()} dB")
        differences.append(
            dict(
                recording_id=row.recording_id,
                policy=row.policy,
                n=len(table),
                max_abs_difference_db=difference.max(),
            )
        )
    df = pd.DataFrame(differences)
    print(
        "Baseline reproduced:",
        df.groupby("policy").agg(n=("n", "sum"), max_db=("max_abs_difference_db", "max")).to_dict(),
        flush=True,
    )
    return df


def weighted_wave(x, model):
    """Same full-clip DC removal and frequency-domain A weighting as T.level_window."""
    x = np.asarray(x, dtype=np.float64)
    freq = np.fft.rfftfreq(model.N, 1 / model.fs)
    gain = np.sqrt(a_weight_power(np.maximum(freq, 1.0)))
    return np.fft.irfft(np.fft.rfft(x - x.mean(axis=-1, keepdims=True), axis=-1) * gain, n=model.N, axis=-1)


def draw_levels(weighted, model, window):
    left, right = [int(round((model.pre + s) * model.fs)) for s in window]
    energy = np.mean(weighted[..., left:right] ** 2, axis=-1)
    return 10 * np.log10(energy + 1e-20)


def extra_signal(data, model, mu, sd, confirmed):
    extra = np.zeros_like(data["audio"])
    if confirmed.empty:
        return extra
    ids = confirmed.pair_index.to_numpy(dtype=int)
    slots = confirmed.slot.to_numpy(dtype=int)
    features = data["feats"][ids, slots].copy()
    # Only these two coordinates enter the calibrated phys amplitude and duration.
    for col in ("foot_vz_pre", "body_vz_pre"):
        features[:, FEATURES.index(col)] = confirmed[col].to_numpy()
    x = torch.as_tensor(((features - mu) / sd).astype(np.float32))[:, None, :]
    td = torch.as_tensor(confirmed.pair_offset_ms.to_numpy() / 1000, dtype=torch.float32)[:, None]
    legs = torch.as_tensor(confirmed.leg.to_numpy(), dtype=torch.long)[:, None]
    wave = model(td, legs, None, x, jitter=False)["y"].numpy()
    np.add.at(extra, ids, wave)
    return extra


@torch.no_grad()
def compare_record(row, refs, models, contacts, representative):
    data, table = load_record(row, refs)
    confirmed = contacts[contacts.status == "confirmed"]
    model = models[0][0]
    measured = weighted_wave(data["audio"], model)
    output = table[
        [
            "recording_id",
            "pair_index",
            "policy",
            "motion",
            "time_s",
            "touchdown_timestamp_s",
            "actual_speed_mps",
        ]
    ].copy()
    seeds = {}
    curves = {}
    chosen = None
    if row.recording_id == representative["recording_id"]:
        chosen = int(representative["pair_index"])
        curves["measured"] = np.sqrt(np.mean(measured[chosen].reshape(-1, 48) ** 2, axis=1))
    for label in WINDOWS:
        output["measured_" + label + "_dba"] = draw_levels(measured, model, WINDOWS[label]) + OFFSET
    for model, mu, sd in models:
        ev = evaluated_draws(model, mu, sd, data)
        extra = extra_signal(data, model, mu, sd, confirmed)
        for variant in ("a", "b"):
            wave = ev["y"] if variant == "a" else ev["y"] + extra
            # Same actual samples (not just the same distribution of noise).
            samples = ev["samples"] if variant == "a" else ev["samples"] + extra[None, :, :]
            weighted = weighted_wave(samples, model)
            for label, window in WINDOWS.items():
                db = draw_levels(weighted, model, window).mean(axis=0)
                seeds.setdefault(f"{variant}_{label}_dba", []).append(db)
                impact = model.impact_energy({"y": torch.from_numpy(wave)}, window=window).numpy()
                seeds.setdefault(f"{variant}_{label}_impact_power", []).append(impact)
            if chosen is not None:
                env = np.mean(weighted[:, chosen].reshape(8, -1, 48) ** 2, axis=(0, 2))
                curves.setdefault(variant, []).append(env)
    for key, values in seeds.items():
        if key.endswith("power"):
            output[key.replace("power", "db")] = 10 * np.log10(np.mean(values, axis=0) + 1e-20)
        else:
            output[key] = energy_average_db(values)
    np.testing.assert_allclose(output.a_full_dba, table.predicted_dba, rtol=0, atol=TOL_DB)
    np.testing.assert_allclose(output.a_full_impact_db, table.impact_cost_db, rtol=0, atol=1e-4)
    np.testing.assert_allclose(output.measured_full_dba, table.measured_dba, rtol=0, atol=TOL_DB)
    output["recontact_count"] = (
        output.pair_index.map(confirmed.groupby("pair_index").size()).fillna(0).astype(int)
    )
    output["sensor_ambiguous"] = output.pair_index.isin(
        contacts.loc[contacts.uncertain_reasons != "", "pair_index"]
    )
    output["possible_late_anchor"] = output.pair_index.isin(
        contacts.loc[contacts.prior_short_load_ms.notna(), "pair_index"]
    )
    no_event = output.recontact_count == 0
    for label in WINDOWS:
        for unit in ("dba", "impact_db"):
            np.testing.assert_array_equal(
                output.loc[no_event, f"a_{label}_{unit}"], output.loc[no_event, f"b_{label}_{unit}"]
            )
        for variant in ("a", "b"):
            output[f"{variant}_{label}_error_db"] = (
                output[f"{variant}_{label}_dba"] - output[f"measured_{label}_dba"]
            )
    if chosen is not None:
        curves["measured"] = 20 * np.log10(curves["measured"] + 1e-20) + OFFSET
        for key in ("a", "b"):
            curves[key] = 10 * np.log10(np.mean(curves[key], axis=0) + 1e-20) + OFFSET
    return output, curves


def choose_example(events):
    confirmed = events[events.status == "confirmed"].copy()
    controller = confirmed[confirmed.policy == "Controller"]
    candidates = controller.copy() if len(controller) else confirmed
    if candidates.empty:
        return events.sort_values(["recording_id", "pair_index", "slot"]).iloc[0].to_dict()
    candidates["distance"] = (candidates.delay_same_foot_ms - candidates.delay_same_foot_ms.median()).abs()
    return candidates.sort_values(["distance", "recording_id", "pair_index", "slot"]).iloc[0].to_dict()


def main():
    from contacts import fit_detector, audit_record
    from metrics import metric_tables, N_BOOT, SEED
    from presentation import make_figures, write_report

    roster, refs, models, info = load_inputs()
    data_dir = OUT / "data"
    metrics_dir = OUT / "metrics"
    for directory in (data_dir, metrics_dir, OUT / "figures"):
        directory.mkdir(parents=True, exist_ok=True)
    baseline = verify_baseline(roster, refs, models)
    baseline.to_csv(metrics_dir / "baseline_reproduction.csv", index=False)
    rules, training_stats = fit_detector(roster)
    training_stats.to_csv(metrics_dir / "detector_calibration.csv", index=False)
    train_events = pd.read_csv(BASE / "cache/events.csv").query("split=='train'")
    assert set(train_events.recording_id) == set(rules["fit_recordings"])
    loud = float(train_events.measured_dba.quantile(0.95))
    test = roster[roster.split != "train"]
    config = dict(
        reference=str(BASE),
        output=str(OUT),
        baseline_tolerance_db=TOL_DB,
        baseline_max_error_db=float(baseline.max_abs_difference_db.max()),
        frozen_inference=info,
        source_split_sha256=digest((BASE / "dataset/dataset_split.csv").read_bytes()),
        split=dict(
            train=rules["fit_recordings"],
            rl_test=sorted(test[test.policy == "RL"].recording_id),
            controller_test=sorted(test[test.policy == "Controller"].recording_id),
        ),
        versions=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            pandas=pd.__version__,
            torch=str(torch.__version__),
        ),
        experiment_code_sha256={f.name: digest(f.read_bytes()) for f in sorted(HERE.glob("*.py"))},
        detector=rules,
        level_windows_s=WINDOWS,
        loud_min_dba=loud,
        loud_definition="pooled 95th percentile over 659 RL training pairs",
        bootstrap=dict(
            seed=SEED,
            replicates=N_BOOT,
            unit="whole recording; paired variants; within stratum; percentile B-A",
        ),
        representative_rule="Confirmed Controller contact nearest median same-foot delay; tie by recording ID, pair and slot; fallback RL then earliest available.",
        raw_sensor_sha256=dict(zip(roster.recording_id, roster.raw_sha256)),
        original_evaluation_csv_sha256={
            s: digest((BASE / s / "event_predictions.csv").read_bytes()) for s in SECTIONS.values()
        },
    )
    write_json(OUT / "experiment_config.json", config)
    rows = []
    excluded = []
    counts = []
    for row in test.itertuples():
        logs, removed, sizes = audit_record(row, rules)
        rows.extend(logs)
        excluded.extend(removed)
        counts.append(
            dict(
                recording_id=row.recording_id,
                policy=row.policy,
                total_legacy_groups=sum(sizes.values()),
                one_contact=sizes.get(1, 0),
                two_contacts=sizes.get(2, 0),
                three_or_more=len(removed),
                cached_pairs=row.n_pairs,
            )
        )
    contacts = pd.DataFrame(rows)
    for column in (
        "release_s",
        "recontact_s",
        "pair_offset_ms",
        "delay_same_foot_ms",
        "low_span_ms",
        "release_to_reload_ms",
        "foot_vz_pre",
        "body_vz_pre",
        "contact_speed_mps",
    ):
        if column not in contacts:
            contacts[column] = np.nan
    contacts.to_csv(data_dir / "recontact_events.csv", index=False)
    exclusions = pd.DataFrame(
        excluded,
        columns=[
            "recording_id",
            "policy",
            "group",
            "timestamp_s",
            "legs",
            "n_contacts",
            "n_distinct",
            "repeated_same_foot",
            "diagonal_with_repeat",
        ],
    )
    exclusions.to_csv(data_dir / "excluded_multicontact_groups.csv", index=False)
    if len(exclusions) and exclusions.diagonal_with_repeat.any():
        raise ValueError(
            "Legacy rejected repeated-foot diagonals present; reconstruct these separately before interpreting the ablation."
        )
    pd.DataFrame(columns=["recording_id", "original_group", "recovery_reason", "n_events"]).to_csv(
        data_dir / "restored_events.csv", index=False
    )
    counts = pd.DataFrame(counts)
    example = choose_example(contacts)
    frames = []
    figure_data = None
    for row in test.itertuples():
        c = contacts[contacts.recording_id == row.recording_id]
        result, curves = compare_record(row, refs, models, c, example)
        frames.append(result)
        if curves:
            figure_data = (row, curves, c[c.pair_index == example["pair_index"]])
    frame = pd.concat(frames, ignore_index=True)
    frame["loud"] = frame.measured_full_dba >= loud
    frame.to_csv(data_dir / "event_predictions_ab.csv", index=False)
    detail = frame.groupby("recording_id").agg(
        n_confirmed_pairs=("recontact_count", lambda x: (x > 0).sum()),
        n_recontacts=("recontact_count", "sum"),
        uncertain_pairs=("sensor_ambiguous", "sum"),
        possible_late_anchor_pairs=("possible_late_anchor", "sum"),
    )
    delay = (
        contacts[contacts.status == "confirmed"]
        .groupby("recording_id")
        .delay_same_foot_ms.agg(["min", "median", "max"])
    )
    counts = counts.join(detail, on="recording_id").join(delay.add_prefix("delay_ms_"), on="recording_id")
    counts.to_csv(metrics_dir / "sensor_summary.csv", index=False)
    print(
        "Sensor audit:",
        counts.groupby("policy")[
            ["n_recontacts", "uncertain_pairs", "possible_late_anchor_pairs", "three_or_more"]
        ]
        .sum()
        .to_dict(),
        flush=True,
    )
    summary, individual = metric_tables(frame, WINDOWS)
    summary.to_csv(metrics_dir / "paired_metrics.csv", index=False)
    individual.to_csv(metrics_dir / "recording_metrics.csv", index=False)
    make_figures(OUT, figure_data, example, rules, summary)
    write_report(OUT, baseline, contacts, counts, frame, summary, example, loud)
    from verify import verify
    from comparison_figures import render

    render(BASE, OUT)
    verify(OUT)
    print("Wrote", OUT, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-figures", action="store_true",
                        help="Render the five comparison figures from saved event predictions.")
    if parser.parse_args().comparison_figures:
        from comparison_figures import render

        render(BASE, OUT)
    else:
        main()
