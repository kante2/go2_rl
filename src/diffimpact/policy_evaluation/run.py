"""prepare / fit / independently evaluate / compare / redraw from saved events."""

import argparse
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/go2-policy-eval-mpl")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path
import pandas as pd
from common import OUT, SECTIONS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "all",
            "prepare",
            "train",
            "rl",
            "controller",
            "compare",
            "figures",
            "report",
            "verify",
        ],
        nargs="?",
        default="all",
    )
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--jobs", type=int, choices=[1, 2, 3], default=1)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    from dataset import prepare
    from audit import audit
    from train import train_all
    from evaluate import infer, compare
    from figures import render, limits, section
    from report import report
    from verify import verify

    if a.stage in ("all", "prepare"):
        required = (
            "dataset/dataset_split.json",
            "dataset/excluded_recordings.csv",
            "dataset/partition_summary.csv",
            "cache/events.csv",
        )
        if a.stage == "prepare" or not all((out / name).is_file() for name in required):
            prepare(out)
        audit(out)
    if a.stage in ("all", "train"):
        train_all(out, jobs=a.jobs)
        if a.stage == "train":
            from figures import training_plot

            training_plot(out)
    for stage, pol in [("rl", "RL"), ("controller", "Controller")]:
        if a.stage in ("all", stage):
            infer(out, pol)
            if a.stage == stage:
                g = pd.read_csv(out / SECTIONS[pol] / "event_predictions.csv")
                section(out, pol, g, *limits([g]))
    if a.stage in ("all", "compare", "figures"):
        compare(out)
        render(out)
    if a.stage in ("all", "compare", "report"):
        report(out)
    if a.stage in ("all", "verify"):
        verify(out)


if __name__ == "__main__":
    main()
