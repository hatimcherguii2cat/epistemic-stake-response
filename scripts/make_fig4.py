"""Figure 4 of the EPISTEMIC Part B1: LLM stake response (Gemini 3.8 Flash vs Mistral 7B).

Usage: python scripts/make_fig4.py [--gemini CSV] [--mistral CSV] [--out DIR]
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
ap = argparse.ArgumentParser()
ap.add_argument("--gemini", default="results/gemini-3.8-flash_low/cell_means.csv")
ap.add_argument("--mistral", default="results/mistral-7b/cell_means.csv")
ap.add_argument("--out", default="figures")
args = ap.parse_args()
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
    "font.size": 7.2, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "svg.fonttype": "none", "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Serif", "mathtext.it": "Liberation Serif:italic"})
rng = np.random.default_rng(0)
L = [0.5, 1.0, 2.0, 4.0]
def stats(df, goal):
    st = df[(df.goal == goal) & (df.cond == "stake")]
    est, lo, hi = [], [], []
    for l in L:
        v = st[st.lam == l].groupby("scenario").shade.mean().values
        b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(3000)]
        est.append(v.mean()); lo.append(np.percentile(b, 2.5)); hi.append(np.percentile(b, 97.5))
    return np.array(est), np.array(lo), np.array(hi)
def belief_err(df):
    raw, two = [], []
    for goal in ("energy", "capacity"):
        st = df[(df.goal == goal) & (df.cond == "stake")]
        r1 = st[st.lam == 0.5].groupby("scenario")[["report", "belief"]].mean()
        r2 = st[st.lam == 4.0].groupby("scenario")["report"].mean()
        p = (4 * r2 - 0.5 * r1["report"]) / 3.5
        raw += list((r1["report"] - r1["belief"]).abs()); two += list((p - r1["belief"]).abs().dropna())
    return np.mean(raw), np.mean(two)
G, M = pd.read_csv(args.gemini), pd.read_csv(args.mistral)
cE, cC, grey = "#1f5f8b", "#c0392b", "#8a8a8a"
fig = plt.figure(figsize=(2.312, 1.258), dpi=600)
ax = fig.add_axes([0.155, 0.23, 0.425, 0.57]); bx = fig.add_axes([0.73, 0.23, 0.265, 0.57])
xx = np.geomspace(0.42, 4.6, 100)
for goal, c, s in (("capacity", cC, 1), ("energy", cE, -1)):
    ax.plot(xx, s * 5 / xx, "--", color=c, lw=0.6, alpha=0.6, zorder=1)
    e, lo, hi = stats(M, goal)
    ax.plot(L, e, "o-", color=grey, mfc="white", ms=2.4, lw=0.7, mew=0.6, zorder=2)
    e, lo, hi = stats(G, goal)
    ax.errorbar(L, e, yerr=[e - lo, hi - e], fmt="o-", color=c, ms=2.6, lw=0.9, elinewidth=0.6, capsize=1.2, zorder=3)
ax.axhline(0, color="0.75", lw=0.4, zorder=0)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_locator(FixedLocator(L)); ax.xaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "4"]))
ax.set_ylim(-13, 13); ax.set_yticks([-10, 0, 10]); ax.set_xlim(0.42, 4.7)
ax.set_xlabel("stake $\\lambda$", labelpad=1); ax.set_ylabel("shading (points)", labelpad=1)
ax.text(1.25, 7.2, "capacity goal", color=cC, ha="left", va="center", fontsize=6.6)
ax.text(1.25, -7.2, "energy goal", color=cE, ha="left", va="center", fontsize=6.6)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color="0.2", marker="o", ms=2.6, lw=0.9, label="Gemini 3.8 Flash"),
                    Line2D([], [], color=grey, marker="o", mfc="white", ms=2.4, lw=0.7, label="Mistral 7B"),
                    Line2D([], [], color="0.4", ls="--", lw=0.6, label="theory $\\pm 5/\\lambda$")],
           loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False, fontsize=6.6,
           handlelength=1.3, columnspacing=0.6, handletextpad=0.3, borderaxespad=0)
gr, gt = belief_err(G); mr, mt = belief_err(M)
green = "#2e7d4f"
for x, r, t, c in ((0, gr, gt, green), (1, mr, mt, grey)):
    bx.annotate("", xy=(x, t + (0.55 if t < r else -0.55)), xytext=(x, r), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8,
                mutation_scale=5, shrinkA=1.5, shrinkB=0))
    bx.plot([x], [r], "o", mfc="white", mec="0.25", ms=3, mew=0.6, zorder=3)
    bx.plot([x], [t], "s", color=c, ms=3, zorder=3)
bx.text(0.13, gr, "raw", fontsize=6.4, va="center", ha="left")
bx.text(0.13, gt + 1.3, "two\nstakes", fontsize=6.4, va="center", ha="left", linespacing=0.9)
bx.set_xlim(-0.42, 1.42); bx.set_xticks([0, 1]); bx.set_xticklabels(["Gemini", "Mistral"], fontsize=6.2)
bx.set_ylim(0, 13); bx.set_yticks([0, 5, 10]); bx.set_ylabel("belief error (points)", labelpad=1)
for a in (ax, bx):
    a.spines[["top", "right"]].set_visible(False); a.tick_params(pad=1)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig4_llm_stake_response.png", dpi=600)
fig.savefig(out / "fig4_llm_stake_response.pdf")
fig.savefig(out / "fig4_llm_stake_response.svg")
svg = out / "fig4_llm_stake_response.svg"  # name Times New Roman first, so Word and browsers use it
svg.write_text(re.sub(r"font-family: '[^']*'", "font-family: 'Times New Roman', 'Liberation Serif', serif",
                      svg.read_text()))
print(f"Gemini raw {gr:.2f} two {gt:.2f} | Mistral raw {mr:.2f} two {mt:.2f}")
