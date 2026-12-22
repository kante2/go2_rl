"""Shared local paths for the DiffImpact evaluation releases."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREDICTION = ROOT / "plots/prediction"
EXPERIMENTS = PREDICTION / "03_experiments"
ARCHIVE = PREDICTION / "05_archive"
ORIGINAL = ARCHIVE / "original_evaluation"
PREVIOUS_SLIDES = ARCHIVE / "previous_presentations"
M10_COMPARISON = ARCHIVE / "m10_multi_domain"
VERSIONS = {
    1: EXPERIMENTS / "ver1_baseline",
    2: EXPERIMENTS / "ver2_residual_analysis",
    3: EXPERIMENTS / "ver3_physics_features",
    4: EXPERIMENTS / "ver4_impact_analysis",
    5: EXPERIMENTS / "ver5_touchdown_detection",
    6: EXPERIMENTS / "ver6_joint_analysis",
    7: EXPERIMENTS / "ver7_group_dro",
    8: EXPERIMENTS / "ver8_physics_constrained",
}

# Ver.2 stores a release ID. Ver.8 pins the entire Ver.7 provenance file,
# including the original relative identifiers for the Ver.2 and Ver.3 inputs.
RELEASE_IDS = {
    "frozen_diffimpact_evaluation" + (f"_ver{i}" if i > 1 else ""): path
    for i, path in VERSIONS.items()
}


def v7_source_id(path):
    for key, directory in RELEASE_IDS.items():
        if path.is_relative_to(directory):
            return str(Path("plots/prediction") / key / path.relative_to(directory))
    raise ValueError(path)
