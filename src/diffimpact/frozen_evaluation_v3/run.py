"""Rebuild the comparison in an empty directory or verify an existing run."""

import os
import argparse
from pathlib import Path
import pandas as pd
import sys

sys.dont_write_bytecode = True
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(key, "1")
from ablation import OUT, HERE, prepare, train_addons, predict
from evaluate_v3 import evaluate
from patterns import patterns
from charts_v3 import charts
from verify_v3 import verify


def report(out):
    doc = (HERE / "report_template.md").read_text()
    s = pd.read_csv(out / "summary.csv")
    # The narrative describes the pinned data and estimators only.
    checks = s.query("scope in ['RL','Controller']").mae.round(4).tolist()
    if checks != [0.9243, 0.8693, 0.8472, 0.8876, 0.8600, 2.8645, 2.9472, 2.6808, 2.5138, 2.6132]:
        raise RuntimeError("Unexpected input or metrics. Recheck the interpretation before publishing.")
    rows = []
    for r in s[s.scope.isin(["RL", "Controller"])].itertuples():
        rows.append(
            f"|{r.scope}|{r.model}|{r.mae:.3f}|{r.rmse:.3f}|{r.bias:+.3f}|{r.r2:.3f}|{r.rho:.3f}|{r.centered_rho:.3f}|{r.macro_rho:.3f}|{r.under3:.1%}|{r.under5:.1%}|"
        )
    doc = doc.replace("{{table}}", "\n".join(rows))
    for rel in [
        "../../../../src/diffimpact/frozen_evaluation_v3/README.md",
        "../ver1_baseline/evaluation_report_ko.md",
        "../ver2_residual_analysis/evaluation_report_ko.md",
    ]:
        doc = doc.replace("](" + rel + ")", "](" + os.path.relpath((OUT / rel).resolve(), out) + ")")
    (out / "evaluation_report_ko.md").write_text(doc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["all", "verify"])
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    out = args.out.resolve()
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.action == "all":
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Use a new or empty directory")
        prepare(out)
        train_addons(out)
        predict(out)
        evaluate(out)
        patterns(out)
        charts(out)
        report(out)
    verify(out)


if __name__ == "__main__":
    main()
