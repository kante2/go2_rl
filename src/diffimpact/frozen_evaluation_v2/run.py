"""End-to-end evaluation. Use a new result directory for a full run."""

from pathlib import Path
import argparse
import sys
import os

sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", "/tmp/diff_v2_mpl")
from extract import OUT, extract
from audit_contacts import run as audit
from analysis_v2 import analyze
from supplement import run as supplement
from figures import build
from verify_v2 import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "extract", "analyze", "figures", "report", "verify"])
    parser.add_argument("--out", type=Path, default=OUT)
    a = parser.parse_args()
    out = a.out.resolve()
    if a.stage == "all" and out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose a fresh --out for all")
    if a.stage in ["all", "extract"]:
        extract(out)
        audit(out)
    if a.stage in ["all", "analyze"]:
        analyze(out)
        supplement(out)
    if a.stage in ["all", "figures"]:
        build(out)
    if a.stage in ["all", "report"]:
        from report import report

        report(out)
    if a.stage in ["all", "verify"]:
        verify(out)


if __name__ == "__main__":
    main()
