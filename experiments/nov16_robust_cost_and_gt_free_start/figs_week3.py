"""Figures for the week-3 experiments. Usage: python figs_week3.py <out_dir>"""
import os, sys, logging, warnings
warnings.filterwarnings("ignore"); logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = sys.argv[1]; OK_MM = 2.0
BG, Y, G, L, R, GOLD = "#000000", "#FFD60A", "#8A8A8A", "#EDEDED", "#FF6B35", "#C9A227"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.edgecolor": G,
                     "axes.labelcolor": L, "xtick.color": L, "ytick.color": L, "text.color": L, "font.size": 14,
                     "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "legend.labelcolor": L,
                     "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name): fig.savefig(os.path.join(OUT, name), dpi=130, bbox_inches="tight", pad_inches=0.15); plt.close(fig)
def load(n): return pd.read_csv(os.path.join(OUT, n))


def grid(df, rows, cols, rkey, ckey, fname, collabels=None, w=12, note="cell = success rate / median RMS TRE"):
    g = df.groupby([rkey, ckey]).rms_tre
    succ = g.apply(lambda v: (v < OK_MM).mean() * 100).unstack(); med = g.median().unstack()
    fig, ax = plt.subplots(figsize=(w, 0.72 * len(rows) + 1.1))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            s, m = succ.loc[r, c], med.loc[r, c]
            ax.add_patch(plt.Rectangle((j, i), .96, .92, color=Y if s == 100 else (R if s < 50 else GOLD)))
            ax.text(j + .48, i + .46, f"{s:.0f}%\n{m:.2f} mm" if m < 10 else f"{s:.0f}%\n{m:.0f} mm", ha="center", va="center",
                    color=BG, fontsize=12, fontweight="bold")
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(rows), 0); ax.tick_params(length=0); ax.xaxis.tick_top()
    ax.set_xticks(np.arange(len(cols)) + .48, collabels or cols, fontsize=12); ax.set_yticks(np.arange(len(rows)) + .46, rows, fontsize=12)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.text(len(cols), len(rows) + .3, note, color=G, fontsize=10, ha="right")
    save(fig, fname)


# 1 -- robust costs
d = load("w3_costs.csv")
grid(d, list(dict.fromkeys(d.condition)), ["best 4", "best 3", "capped error", "best 3 + refine"], "condition", "method",
     "w3_1_costs.png", ["best 4\nper view", "best 3\nper view", "capped\nerror", "best 3 +\ngated refine"])

# 2 -- ground-truth-free start
d = load("w3_free_init.csv"); conds = list(dict.fromkeys(d.condition))
fig, ax = plt.subplots(figsize=(12, 4.8)); jit = np.random.default_rng(0)
for i, c in enumerate(conds):
    v = d[d.condition == c].rms_tre.clip(lower=.05).values; ok = v < OK_MM
    ax.scatter(i + jit.uniform(-.17, .17, len(v)), v, s=34, color=np.where(ok, Y, R), lw=0, alpha=.9)
    ax.plot([i - .28, i + .28], [np.median(v)] * 2, color=L, lw=2.5)
    ax.text(i, .96, f"{ok.mean() * 100:.0f}%", ha="center", color=Y if ok.all() else R, fontweight="bold", transform=ax.get_xaxis_transform())
ax.set_yscale("log"); ax.set_ylim(.05, max(10, d.rms_tre.max()) * 30); ax.axhline(OK_MM, color=R, ls="--", lw=1.3)
ax.set_xticks(range(len(conds)), [c.replace(", ", "\n", 1).replace(" + ", " +\n") for c in conds], fontsize=11)
ax.set_ylabel("RMS TRE per trial (mm)"); ax.set_xlim(-.6, len(conds) - .4)
ax.text(-.55, .9, "success rate", color=G, fontsize=10, va="top", transform=ax.get_xaxis_transform())
save(fig, "w3_2_free_init.png")

# 3 -- two-view stress test
d = load("w3_two_view.csv"); d["col"] = d.visible.astype(str) + " of 5 visible\n" + d.noise_px.map("{:g} px".format)
cols = [f"{v} of 5 visible\n{n:g} px" for v in (5, 3) for n in (0.5, 1.0, 2.0)]
grid(d, list(dict.fromkeys(d.views)), cols, "views", "col", "w3_3_two_view.png")

# 4 -- view-pair check on fresh data
d = load("w3_pair_check.csv"); conds = list(dict.fromkeys(d.condition))
pal = dict(zip(conds, [Y, "#FFF1A8", G, R, L, "#5FB3FF"]))
fig, ax = plt.subplots(figsize=(11, 4.8))
for c in conds:
    m = d.condition == c; ax.scatter(d.pair_spread[m], d.tre_3view[m], s=46, color=pal[c], lw=0, alpha=.9, label=c)
lo, hi = min(d.pair_spread.min(), d.tre_3view.min()) * .7, max(d.pair_spread.max(), d.tre_3view.max()) * 1.4
ax.plot([lo, hi], [lo, hi], color=G, lw=1, ls=":"); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.axhline(OK_MM, color=R, ls="--", lw=1.2); ax.axvline(2.0, color=L, ls="--", lw=1.2)
ax.text(2.1, lo * 1.15, "flag threshold\n(fixed last week)", color=L, fontsize=10)
ax.set_xlabel("disagreement between view-pair solutions (mm), no ground truth"); ax.set_ylabel("RMS TRE of 3-view solve (mm)")
ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.grid(color="#262626")
save(fig, "w3_4_pair_check.png")
print("figures written")
