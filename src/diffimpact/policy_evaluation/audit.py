"""Check duplicate and cropped sources by content before using the partitions."""

import hashlib
import subprocess
import numpy as np
import pandas as pd
from common import MODEL, ROOT, digest, write_json
from extract_touchdowns import trial_key


def audit(out):
    from dataset import restore_1118

    restore_1118(out)
    roster = pd.read_csv(out / "dataset/dataset_split.csv")
    assert roster.recording_id.is_unique and roster.raw_sha256.is_unique
    assert roster.audio_sha256.is_unique and roster.sensor_sha256.is_unique
    index = {}
    command_companions = {}
    n = 0
    for row in roster.itertuples():
        source = ROOT / row.source
        assert digest(source.read_bytes()) == row.raw_sha256, f"Changed original: {source}"
        if row.command_source == "synchronized simulator command":
            matches = [
                path for path in source.parent.glob("*_sim.npz") if trial_key(path) == trial_key(source)
            ]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous command companion for {row.recording_id}: {matches}")
            companion = matches[0]
            command_companions[row.recording_id] = dict(
                source=(
                    str(companion.relative_to(ROOT))
                    if companion.is_relative_to(ROOT)
                    else str(companion)
                ),
                sha256=digest(companion.read_bytes()),
            )
        with np.load(source, allow_pickle=False) as z:
            audio = z["audio"]
            q = z["ls_q"]
        assert digest(audio.tobytes()) == row.audio_sha256 and digest(q.tobytes()) == row.sensor_sha256
        # Content-defined anchors retain alignment when continuous excerpts start at
        # different sample indices. Require a full bit-identical non-silent PCM block.
        a = audio.astype(np.int64)
        anchors = np.flatnonzero(
            ((a[:-2] * 73856093 + a[1:-1] * 19349663 + a[2:] * 83492791) % 1021) == 0
        )
        local = {
            hashlib.blake2b(audio[i : i + 256].tobytes(), digest_size=16).digest()
            for i in anchors
            if i + 256 <= len(audio) and np.ptp(a[i : i + 256]) > 12
        }
        # Also catch identical moving joint windows even when audio was re-encoded.
        for i in range(0, len(q) - 32):
            if int(abs(q[i, 0]) * 1.0e6) % 101 == 0 and np.ptp(q[i : i + 32, 0]) > 0.002:
                local.add(hashlib.blake2b(q[i : i + 32].tobytes(), digest_size=16).digest())
        others = {index[k] for k in local if k in index}
        if others:
            raise ValueError(f"Derived recording overlap: {row.recording_id} with {sorted(others)}")
        for k in local:
            index[k] = row.recording_id
        n += len(local)
    # Chronological command extracts and simulations are feature sources, never independent test samples.
    write_json(
        out / "dataset/provenance.json",
        dict(
            recordings=len(roster),
            hash_signatures=n,
            full_audio_and_joint_duplicates=0,
            shared_pcm_or_joint_fingerprints=0,
            command_companions=command_companions,
            reference_commit="58ca928dd9f1739cca852e4a0904fb55a49bb105",
            restored_baseline_1118_commit=subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "e26423f"]
            )
            .decode()
            .strip(),
            source_hashes={
                f: digest((MODEL / f).read_bytes())
                for f in (
                    "extract_touchdowns.py",
                    "make_pairs.py",
                    "diffimpact_model.py",
                    "train_diffimpact.py",
                    "eval_external.py",
                    "extract_motor_noise.py",
                )
            },
            auxiliary_source_hashes={
                rel: digest((ROOT / rel).read_bytes())
                for rel in (
                    "src/db_prediction/preprocessing/go2_kinematics.py",
                    "src/db_prediction/preprocessing/models/go2_description.urdf",
                    "src/db_preprocessing/scripts/go2_kinematics.py",
                    "src/db_preprocessing/scripts/leg_odometry.py",
                    "src/db_preprocessing/models/go2_description.urdf",
                    "src/db_collector/7208479.txt",
                )
            },
            checks="Full PCM and joint arrays; content-defined non-silent 256-sample PCM and moving 32-frame joint windows. "
            "Does not prove independence of repeat trials in the same laboratory.",
        ),
    )
