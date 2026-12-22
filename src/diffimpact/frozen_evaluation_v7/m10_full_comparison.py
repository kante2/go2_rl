"""Render M10 on held-out RL recordings and out-of-fold Controller events."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "presentation_comparison"))
from charts import LIM, LABELS, N, panel, plt, save
from data import PLOT, Y, Z, ID, RID, metrics, selected

from prediction_paths import M10_COMPARISON as DEST, VERSIONS

SRC = VERSIONS[7]
STEM = "M10_RL_walking_vs_Controller_test"


def load_panels():
    splits = pd.read_csv(SRC / "splits.csv")
    summary = pd.read_csv(SRC / "summary.csv").set_index(["design", "scope", "model"])
    events = pd.read_csv(SRC / "rl_only_events.csv").set_index(ID)
    panels = []
    for policy, design, n, recordings in [
        ("RL", "mixed_fixed", 155, 6),
        ("Controller", "mixed_loco", 2107, 29),
    ]:
        d = pd.read_csv(SRC / f"{design}_events.csv")
        d = d.loc[d.split == policy].copy()
        ref = events.loc[events.split == policy]
        assert len(d) == n and d[RID].nunique() == recordings
        assert d[ID].is_unique and set(d[ID]) == set(ref.index)
        np.testing.assert_allclose(d[Y], ref.loc[d[ID], Y], atol=1e-9, rtol=0)
        assert d.fold.nunique() == (1 if policy == "RL" else 5)
        for fold, g in d.groupby("fold"):
            s = splits.loc[splits.fold == fold]
            fit = s.loc[s.role == "fit"]
            assert not set(fit[RID]).intersection(g[RID])
            ev = s[(s.role == "evaluation") & (s.split == policy)]
            assert ev.set_index(RID).n.to_dict() == g.groupby(RID).size().to_dict()
            if policy == "Controller":
                assert g.cmd.eq(float(fold.removeprefix("loco_"))).all()
                assert not fit.loc[fit.split == policy, "cmd"].isin(g.cmd).any()
        h = selected(d, "M10").assign(design=design, fold=d.fold, cmd=d.cmd)
        assert h.policy.eq(policy).all()
        assert h[Y].between(*LIM).all() and h[Z].between(*LIM).all()
        m = metrics(h)
        r = summary.loc[design, policy, "M10"]
        np.testing.assert_allclose(
            [m["mae_db"], m["rmse_db"], m["r2"], m["spearman_rho"]],
            [r.mae, r.rmse, r.r2, r.rho], atol=1e-10, rtol=0,
        )
        panels.append(h)
    return panels


def main():
    panels = load_panels()
    fig = plt.figure(figsize=(10, 5.15))
    ticks = np.arange(55, 77, 2.5)
    for i, (h, subtitle) in enumerate(zip(panels, [
        "M10  ·  Fixed split  ·  6 recordings",
        "M10  ·  5-fold command-speed cross-validation  ·  29 recordings",
    ])):
        policy = h.policy.iat[0]
        ax = fig.add_axes([.084 + .5*i, .19, .361, 3.61/5.15])
        panel(ax, h, policy, "")
        ax.set(xticks=ticks, yticks=ticks)
        ax.tick_params(labelsize=9)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
        ax.texts[0].set_fontsize(9)
        ax.collections[-1].set_sizes([9])
        ax.collections[-1].set_alpha(.53 if i else .57)
        ax.set_title(LABELS[policy], fontsize=11.5, pad=16)
        ax.text(.5, 1.013, subtitle, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=7.7, color="#435772")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.164),
                  ncol=3, fontsize=8.5, handlelength=2, columnspacing=1.9)
        ax.grid(color=N, alpha=.11, linewidth=.8)
    save(fig, DEST, STEM)
    pd.concat(panels, ignore_index=True).to_csv(DEST / f"{STEM}.csv", index=False)
    with Image.open(DEST / f"{STEM}.png") as im:
        assert im.size == (3000, 1545)
        np.testing.assert_allclose(im.info["dpi"], (300, 300), atol=.1)
        im.verify()


if __name__ == "__main__":
    main()
