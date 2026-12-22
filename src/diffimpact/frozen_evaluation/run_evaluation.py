"""CLI for the frozen QPace study. Never trains or writes to the source datasets."""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/frozen_mpl")
sys.dont_write_bytecode = True
from inputs import ROOT, prepare, checkpoint
from inference import predict
from prediction_paths import VERSIONS
from matching import matching
from estimates import tables
from charts import make
from diagnostics import explore
import pandas as pd


def run(stage, out):
    out.mkdir(parents=True, exist_ok=True)
    if stage == "all" and any(out.iterdir()):
        raise FileExistsError("Use --out with a fresh directory for a new run")
    if stage == "audit":
        checkpoint(out)
    if stage in ("prepare", "all"):
        prepare(out)
    if stage in ("predict", "all"):
        predict(out)
    if stage in ("analyze", "all"):
        d = pd.read_csv(out / "event_predictions.csv")
        matching(d, out)
        tables(d, out)
    if stage in ("figures", "all"):
        make(out)
        explore(pd.read_csv(out / "event_predictions.csv"), out)
    if stage in ("report", "all"):
        from report_ko import report

        report(out)
    if stage in ("verify", "all"):
        from checks import verify

        verify(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["all", "audit", "prepare", "predict", "analyze", "figures", "report", "verify"]
    )
    parser.add_argument(
        "--out", type=Path, default=VERSIONS[1]
    )
    args = parser.parse_args()
    run(args.stage, args.out.resolve())
