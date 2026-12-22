"""Reproduce or verify the V7 experiments from the project checkout."""

from pathlib import Path
import argparse, os, subprocess
import pandas as pd
from cohort7 import OUT, HERE, extract
from net7 import fit, infer
from evaluate7 import evaluate
from risk7 import risk, extremes
from charts7 import charts


def build(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty destination, found {out}")
    extract(out)
    fit(out)
    infer(out)
    evaluate(out)
    risk(out)
    extremes(out)
    charts(out)


def report(out):
    pdfs = [
        f
        for folder in ["figures", "comparison/figures", "mixed_comparison/figures"]
        for f in sorted((out / folder).glob("*.pdf"))
    ]
    assert len(pdfs) == 14
    subprocess.run(["pdfunite", *pdfs, out / "presentation.pdf"], check=True)
    df = pd.read_csv(out / "summary.csv")
    rows = []
    for row in df.itertuples():
        if row.scope not in ["RL", "Controller"]:
            continue
        if row.design != "rl_only" and row.model not in ["M0", "M9", "M10", "MD_MLP", "M7"]:
            continue
        if row.design == "mixed_fixed" and row.scope == "RL" and row.model not in ["M10", "MD_MLP"]:
            continue
        rows.append(
            f"|{row.design}|{row.scope}|{row.model}|{row.recordings}|{row.n}|{row.mae:.3f}|{row.rmse:.3f}|{row.bias:+.3f}|{row.r2:.3f}|{row.rho:.3f}|{row.centered_rho:.3f}|{row.macro_rho:.3f}|{row.under5:.2%}|"
        )
    text = (
        (HERE / "report.md")
        .read_text()
        .replace("{{table}}", "\n".join(rows))
        .replace("{{code}}", os.path.relpath(HERE / "README.md", out))
    )
    (out / "evaluation_report_ko.md").write_text(text)


def main():
    from verify7 import verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["all", "verify"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.action == "all":
        build(out)
        report(out)
    verify(out)


if __name__ == "__main__":
    main()
