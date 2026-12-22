from pathlib import Path
import os, sys

A = Path(__file__).resolve().parent
ROOT = A.parent
D = ROOT / "src/diffimpact"
sys.path.append(str(D))
from prediction_paths import PREDICTION as P, ORIGINAL as E, VERSIONS

V1, V2, V7, V8 = [VERSIONS[i] for i in (1, 2, 7, 8)]
N = ROOT / "src/locomotion_rl/go2_qpace/step_02_learning"
R = D / "runs/compare/figures"
S = A / "summary"
SEED, B = 20261222, 1200
KS = [0, 0.25, 0.5, 1, 1.5, 2]
SHA = "8f0677f6a03f0789f496da35777c7fbb9d02c7fa"
sys.dont_write_bytecode = True
sys.path[:0] = [str(D / "frozen_evaluation_v8"), str(D / "frozen_evaluation"), str(N)]
os.environ.update(
    MPLCONFIGDIR=str(A / ".mpl"),
    MPLBACKEND="Agg",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def directory(i):
    return next(A.glob(f"experiment_{i:02}_*"))
