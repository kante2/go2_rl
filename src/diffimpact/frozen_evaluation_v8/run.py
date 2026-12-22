"""Ver.8 entry point, run from the go2_rl checkout with the existing local environment."""

import argparse, os
from train8 import HERE, OUT, train
from evaluate8 import infer, evaluate
from diagnostics8 import diagnostics
from figures8 import figures
from verify8 import verify
from pathlib import Path
import pandas as pd


def report(out):
    rows = []
    for r in pd.read_csv(out / "comparison_table.csv").itertuples():
        rows.append(
            f"| {r.model} | {r.RL_mae:.3f} | {r.Controller_mae:.3f} | {r.gap:.3f} | {r.rmse:.3f} | {r.bias:+.3f} | {r.r2:.3f} | {r.rho:.3f} | {r.centered_rho:.3f} | {r.under5:.2%} | {r.over5:.2%} |"
        )
    text = (HERE / "report.md").read_text().replace("{{table}}", "\n".join(rows))
    (out / "evaluation_report_ko.md").write_text(
        text.replace("{{code}}", os.path.relpath(HERE / "README.md", out))
    )


def main():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["all", "verify"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.action == "all":
        train(out)
        infer(out)
        evaluate(out)
        diagnostics(out)
        figures(out)
        report(out)
    verify(out)


if __name__ == "__main__":
    main()
