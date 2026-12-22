"""Experiment 4. Also accepts --figures-only."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_all import main, run


def execute(figures_only=False):
    run(4, figures_only)


if __name__ == "__main__":
    sys.argv[1:1] = ["--experiment", "4"]
    main()
