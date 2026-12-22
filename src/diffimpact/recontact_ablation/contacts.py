"""Sensor-only threshold selection, replay of original grouping, and same-foot recontact audit."""

import numpy as np
import pandas as pd
import extract_touchdowns as E
from common import OUT as BASE, ROOT, digest


def read_force(row):
    path = ROOT / row.source
    if not path.exists() and path.parent == BASE / "cache/raw_1118":
        from dataset import restore_1118

        restore_1118(BASE)
    if digest(path.read_bytes()) != row.raw_sha256:
        raise ValueError(f"Changed sensor source: {path}")
    with np.load(path) as z:
        t, f, tick = z["ls_t"], z["ls_ff"].astype(float), z["ls_tick"]
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"Non-increasing LowState arrival times: {row.recording_id}")
    # Repeated delivery of a single device tick does not prove sustained load.
    keep = np.r_[True, np.diff(tick) != 0]
    return t, f, t[keep], f[keep]


def fit_detector(roster):
    stats = []
    for row in roster.query("split=='train'").itertuples():
        _, _, t, f = read_force(row)
        with np.load(BASE / "cache" / row.pair_cache) as z:
            times = z["t0_abs"][:, None] + z["td_offset_ms"].astype(float) / 1000
            legs = z["leg_index"]
        for leg, name in enumerate(E.LEGS):
            blocks = [
                f[t.searchsorted(s - 0.030) : t.searchsorted(s - 0.010), leg] for s in times[legs == leg]
            ]
            air = np.concatenate(blocks) if blocks else np.empty(0)
            if air.size:
                stats.append(
                    dict(
                        recording_id=row.recording_id,
                        foot=name,
                        air_samples=air.size,
                        median_air=np.median(air),
                        upper_air=np.quantile(air, 0.95),
                        dt_ms=1000 * np.median(np.diff(t)),
                    )
                )
    stats = pd.DataFrame(stats)
    assert stats.recording_id.nunique() == 25
    # All calibration recordings have equal weight for each foot. One extra raw
    # sensor count allows for quantization; retain at least the legacy hysteresis width.
    off, on = {}, {}
    for name, g in stats.groupby("foot"):
        off[name] = float(np.ceil(g.upper_air.median()) + 1)
        width = max(E.ON_DELTA - E.OFF_DELTA, 2 * (g.upper_air - g.median_air).median())
        on[name] = float(off[name] + np.ceil(width))
    dt = round(float(stats.groupby("recording_id").dt_ms.first().median()), 1)
    rules = dict(
        off=off,
        on=on,
        nominal_dt_ms=dt,
        min_release_ms=3 * dt,
        min_loaded_ms=2 * dt,
        min_release_samples=4,
        min_loaded_samples=3,
        max_gap_ms=4 * dt,
        anchor_slack_ms=5.0,
        fit_recordings=sorted(stats.recording_id.unique()),
    )
    return rules, stats


def original_groups(t, f, row, pairs):
    state = E.downsample_hold(dict(t=t, ls_ff=f), 200)
    grid, force = state["t"], state["ls_ff"]
    air = np.percentile(force, 5, axis=0)
    rows = []
    for i, name in enumerate(E.LEGS):
        for hit in E.detect_leg(grid, force[:, i], air[i]):
            rows.append(dict(t_abs=grid[hit["idx"]], cross=grid[hit["cross_idx"]], leg=name))
    tab = E.group(pd.DataFrame(rows).sort_values("t_abs").reset_index(drop=True))
    anchors = {}
    for hit in tab.itertuples():
        anchors[int(hit.group), hit.leg] = hit.cross
    excluded = []
    saved = set(pairs["group"])
    for gid, g in tab.groupby("group"):
        if len(g) < 3:
            continue
        assert gid not in saved
        repeated = g.leg.duplicated().any()
        is_diag = set(g.leg) in ({"FR", "RL"}, {"FL", "RR"})
        excluded.append(
            dict(
                recording_id=row.recording_id,
                policy=row.policy,
                group=gid,
                timestamp_s=g.t_abs.min(),
                legs=" + ".join(g.leg),
                n_contacts=len(g),
                n_distinct=g.leg.nunique(),
                repeated_same_foot=repeated,
                diagonal_with_repeat=bool(is_diag and repeated),
            )
        )
    for i, gid in enumerate(pairs["group"]):
        original = tab[tab.group == gid]
        assert len(original) == 2 and set(original.leg) == set(pairs["pair_legs"][i])
        np.testing.assert_allclose(original.t_abs.min(), pairs["t0_abs"][i], atol=1e-7, rtol=0)
    counts = tab.groupby("group").size().value_counts().to_dict()
    return anchors, excluded, counts


def spans(mask, times, min_samples, dwell):
    """Each entry contains the first/last inclusive index and the dwell verdict."""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [
        (a, b - 1, b - a >= min_samples and times[b - 1] - times[a] >= dwell - 1e-9)
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]


def detect_foot(t_raw, force_raw, start, cross, end, name, rules):
    """Times are local to the pair (seconds); event membership is half open [0,80ms)."""
    slack = rules["anchor_slack_ms"] / 1000
    pad = rules["min_loaded_ms"] / 1000 + rules["max_gap_ms"] / 1000
    left = t_raw.searchsorted(start - slack)
    right = t_raw.searchsorted(max(end, cross) + pad, side="right")
    t = t_raw[left:right]
    f = force_raw[left:right]
    off, on = rules["off"][name], rules["on"][name]
    reasons = set()
    if (
        len(t) < 3
        or t[-1] < end
        or not np.isfinite(f).all()
        or np.any(np.diff(t) > rules["max_gap_ms"] / 1000)
    ):
        return [], {"missing_or_gapped_sensor"}
    highs = spans(f >= on, t, rules["min_loaded_samples"], rules["min_loaded_ms"] / 1000)
    lows = spans(f <= off, t, rules["min_release_samples"], rules["min_release_ms"] / 1000)
    initial = next(
        (h for h in highs if h[2] and t[h[1]] >= max(start, cross - slack) and t[h[0]] <= cross + slack),
        None,
    )
    if initial is None:
        return [], {"initial_load_uncertain"}
    hits = []
    cursor = initial[1]
    for a, b, release_ok in lows:
        if a <= cursor or t[a] >= end:
            continue
        subsequent = [h for h in highs if h[0] > b and t[h[0]] < end]
        if not subsequent:
            # No observed reload inside this analysis window.
            continue
        reload = subsequent[0]
        if not release_ok:
            reasons.add("brief_low_excursion")
            continue
        if not reload[2]:
            reasons.add("brief_reload")
            continue
        # Require uninterrupted release evidence leading to this reload. If the
        # foot entered another low run first, handle that run on its own.
        if any(b < c < reload[0] for c, _, _ in lows):
            reasons.add("interrupted_release")
            continue
        hits.append(
            dict(
                raw_initial_load_s=t[initial[0]],
                release=t[a],
                recontact=t[reload[0]],
                low_span_ms=1000 * (t[b] - t[a]),
                release_to_reload_ms=1000 * (t[reload[0]] - t[a]),
            )
        )
        cursor = reload[1]
    return hits, reasons


def earlier_short_load(t, f, initial, name, rules):
    """Sensor-only check for a short loaded bout, then unload, before a saved anchor.
    A possible late anchor is never moved and is never added to model B.
    """
    s = t.searchsorted(initial - 0.080)
    e = t.searchsorted(initial)
    t, f = t[s:e], f[s:e]
    if len(t) < 5 or np.any(np.diff(t) > rules["max_gap_ms"] / 1000):
        return np.nan
    lows = spans(f <= rules["off"][name], t, rules["min_release_samples"], rules["min_release_ms"] / 1000)
    highs = spans(f >= rules["on"][name], t, rules["min_loaded_samples"], rules["min_loaded_ms"] / 1000)
    for a, b, ok in reversed(highs):
        if not ok or a == 0 or t[b] - t[a] >= E.MIN_STANCE:
            continue
        if any(before and stop < a for _, stop, before in lows) and any(
            after and b < begin and initial - t[begin] < E.MIN_SWING and t[stop] >= initial - 0.008
            for begin, stop, after in lows
        ):
            return (initial - t[a]) * 1000
    return np.nan


def audit_record(row, rules):
    source_t, source_f, t, f = read_force(row)
    with np.load(BASE / "cache" / row.pair_cache) as z:
        pairs = {
            k: z[k]
            for k in (
                "group",
                "t0_abs",
                "td_offset_ms",
                "pair_legs",
                "leg_index",
                "foot_vel",
                "body_vel",
                "diagonal",
                "t_rel_ms",
            )
        }
    anchors, excluded, sizes = original_groups(source_t, source_f, row, pairs)
    rows = []
    for i, (gid, origin) in enumerate(zip(pairs["group"], pairs["t0_abs"])):
        for slot, (name, leg) in enumerate(zip(pairs["pair_legs"][i], pairs["leg_index"][i])):
            offset = pairs["td_offset_ms"][i, slot] / 1000
            initial = origin + offset
            cross = anchors[int(gid), name]
            hits, reasons = detect_foot(t, f[:, leg], initial, cross, origin + 0.080, name, rules)
            base = dict(
                recording_id=row.recording_id,
                policy=row.policy,
                pair_index=i,
                original_group=int(gid),
                foot=name,
                leg=int(leg),
                slot=slot,
                pair_onset_s=origin,
                first_contact_s=initial,
                original_on_cross_s=cross,
                first_contact_ms=1000 * offset,
                prior_short_load_ms=earlier_short_load(t, f[:, leg], initial, name, rules),
                uncertain_reasons="|".join(sorted(reasons)),
            )
            if not hits:
                rows.append(dict(base, status="uncertain" if reasons else "no_confirmed_recontact"))
            for hit in hits:
                lag = (hit["recontact"] - origin) * 1000
                query = lag - np.arange(1, 11)
                # Use the same ten pre-impact 1-ms values and opposite diagonal
                # support estimator as train_diffimpact.load_pairs.
                other = 1 if pairs["diagonal"][i].startswith("FR") else 0
                grid = pairs["t_rel_ms"]
                fz = np.interp(query, grid, pairs["foot_vel"][i, :, slot, 2]).mean()
                bz = np.interp(query, grid, pairs["body_vel"][i, :, other, 2]).mean()
                rows.append(
                    dict(
                        base,
                        status="confirmed",
                        raw_initial_load_s=hit["raw_initial_load_s"],
                        release_s=hit["release"],
                        recontact_s=hit["recontact"],
                        pair_offset_ms=lag,
                        delay_same_foot_ms=lag - 1000 * offset,
                        release_to_reload_ms=hit["release_to_reload_ms"],
                        low_span_ms=hit["low_span_ms"],
                        foot_vz_pre=fz,
                        body_vz_pre=bz,
                        contact_speed_mps=max(-(fz + bz), 0.001),
                    )
                )
    return rows, excluded, sizes
