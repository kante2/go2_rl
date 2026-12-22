"""QPace offline appendix. No training, ROS, network, or robot access."""

import sys

sys.dont_write_bytecode = True
from config import *
import argparse, subprocess, traceback, json
from importlib import import_module


def run(i, figures_only=False):
    from utils import figures
    from utils.recordings import first, second, third
    from utils.risk import fourth, fifth
    from utils.transfer import sixth

    if not figures_only:
        [first, second, third, fourth, fifth, sixth][i - 1]()
    [figures.one, figures.two, figures.three, figures.four, figures.five, figures.six][i - 1]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=int, choices=range(1, 7))
    parser.add_argument(
        "--figures-only", action="store_true", help="Use saved appendix metrics without model inference"
    )
    args = parser.parse_args()
    if not args.figures_only:
        branch = subprocess.check_output(
            ["git", "-C", str(ROOT), "branch", "--show-current"], text=True
        ).strip()
        if branch != "Final":
            parser.error("Run from the Final checkout.")
    jobs = [args.experiment] if args.experiment else [4, 5, 6, 1, 2, 3]
    S.mkdir(exist_ok=True)
    failed = []
    for i in jobs:
        status = "PARTIAL" if i == 5 else "COMPLETED"
        note = "Offline sensitivity only. No matched RL training logs." if i == 5 else ""
        try:
            print(f"Running {directory(i).name}", flush=True)
            import_module(directory(i).name + ".run").execute(args.figures_only)
            from utils.publish import verify

            verify(i)
            if i == 5:
                from utils.risk import matched_logs

                logs = directory(5) / "metrics/training_log_means.csv"
                if (not args.figures_only and matched_logs()) or (args.figures_only and logs.exists()):
                    status, note = "COMPLETED", "Matched log means available."

        except Exception as exc:
            status = "BLOCKED"
            note = f"{type(exc).__name__} {exc}. See README.md for inputs. Retry python appendix/run_all.py --experiment {i}"
            failed.append(i)
            traceback.print_exc()
        (directory(i) / "status.json").write_text(
            json.dumps(dict(experiment=i, status=status, note=note), indent=2) + "\n"
        )
        print(f"{i} {status}", flush=True)
    from utils.publish import publish

    publish(args.figures_only, jobs)
    if failed:
        raise SystemExit(f"Check experiments {failed}")


if __name__ == "__main__":
    main()
