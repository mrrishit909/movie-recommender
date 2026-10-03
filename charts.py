"""Step 6: charts.   ./venv/bin/python charts.py -> charts/00_cover.png, 01_scores.png, 02_activity.png, 03_concentration.png, 04_coverage.png, 05_most.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
SC, BA, CO, MO, SM = (pd.read_csv(R / f"{f}.csv") for f in ("scores", "by_activity", "concentration", "most_recommended", "summary")); SM = SM.set_index("key")["value"]
MODELS = ["random", "popularity", "item neighbours", "PureSVD"]; COLORS = {"random": DIM, "popularity": GRAY, "item neighbours": BLUE, "PureSVD": ORANGE}
NAMES = {"random": "random picks", "popularity": "most popular", "item neighbours": "item neighbours", "PureSVD": "PureSVD"}


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def scores(ax, size=9):
    x = np.arange(len(MODELS)); w = 0.38
    for dx, proto, alpha in ((-w / 2, "last item", 1.0), (w / 2, "random item", 0.5)):
        t = SC[SC["protocol"] == proto].set_index("model").loc[MODELS]; v = 100 * t["hr10"].to_numpy()
        ax.bar(x + dx, v, width=w * 0.92, color=[COLORS[m] for m in MODELS], alpha=alpha)
        lo, hi = 100 * t["hr10_low"].to_numpy(), 100 * t["hr10_high"].to_numpy()
        for xi, vi, l, h, m in zip(x + dx, v, lo, hi, MODELS):
            if m != "random":
                ax.vlines(xi, l, h, color=INK, alpha=0.7, linewidth=1.2)
            ax.text(xi, (h if m != "random" else vi) + 0.5, f"{vi:.1f}%", ha="center", fontsize=size, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in MODELS]); ax.set_ylim(0, 28); ax.set_ylabel("hidden movie in the top 10 (% of 6,040 users)"); ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(color=GRAY, label="hidden: the user's last rating"), Patch(color=GRAY, alpha=0.5, label="hidden: a random rating")], frameon=False, labelcolor=INK, fontsize=9, loc="upper left")


def activity(ax):
    t = BA[BA["model"] == "popularity"].sort_values("fifth"); labels = [f"{int(r.ratings_min)} to {int(r.ratings_max)}" for r in t.itertuples()]; x = np.arange(5)
    for m in MODELS[1:]:
        v = 100 * BA[BA["model"] == m].sort_values("fifth")["hr10"].to_numpy(); ax.plot(x, v, marker="o", color=COLORS[m], linewidth=2, label=NAMES[m])
        ax.text(4.08, v[-1] + {"popularity": -0.55, "item neighbours": 0.55, "PureSVD": 0.0}[m], f"{v[-1]:.1f}%", va="center", fontsize=9, color=COLORS[m]); ax.text(-0.08, v[0], f"{v[0]:.1f}%", va="center", ha="right", fontsize=9, color=COLORS[m])
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_xlim(-0.5, 4.5); ax.set_ylim(0, 19); ax.set_xlabel("ratings the user has given before the hidden one (fifths of users)"); ax.set_ylabel("hidden movie in the top 10 (%)"); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right"); ax.set_title("Who the recommenders help: the last rating hidden")


def concentration(ax):
    for m in MODELS[1:]:
        t = CO[CO["model"] == m]; ax.plot(t["top_k_movies"], 100 * t["share_of_recommendations"], marker="o", color=COLORS[m], linewidth=2, label=NAMES[m])
        for k, v in zip(t["top_k_movies"], 100 * t["share_of_recommendations"]):
            if k in (10, 100):
                ax.text(k, v + 3.2, f"{v:.0f}%", ha="center", fontsize=8.5, color=COLORS[m])
    ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 50, 100, 500]); ax.set_xticklabels(["1", "5", "10", "50", "100", "500"]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_ylim(0, 108)
    ax.set_xlabel("the most-recommended movies (log scale)"); ax.set_ylabel("share of all recommendation slots (%)"); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower right"); ax.set_title("How few movies take the recommendation slots")


def coverage(axes):
    t = SC[(SC["protocol"] == "last item") & (SC["model"] != "random")].set_index("model").loc[MODELS[1:]]; x = np.arange(3)
    axes[0].bar(x, 100 * t["coverage10"], color=[COLORS[m] for m in MODELS[1:]], width=0.6)
    for xi, v in zip(x, 100 * t["coverage10"]):
        axes[0].text(xi, v + 0.8, f"{v:.0f}%", ha="center", fontsize=10, color=INK)
    axes[0].set_xticks(x); axes[0].set_xticklabels([NAMES[m] for m in MODELS[1:]]); axes[0].set_ylim(0, 40); axes[0].set_ylabel("% of the 3,706 movies recommended to anyone"); axes[0].set_title("Coverage of the catalogue", fontsize=12); axes[0].grid(axis="x", visible=False)
    axes[1].bar(x, t["mean_popularity_of_recommendations"], color=[COLORS[m] for m in MODELS[1:]], width=0.6)
    for xi, v in zip(x, t["mean_popularity_of_recommendations"]):
        axes[1].text(xi, v + 40, f"{v:,.0f}", ha="center", fontsize=10, color=INK)
    axes[1].set_xticks(x); axes[1].set_xticklabels([NAMES[m] for m in MODELS[1:]]); axes[1].set_ylim(0, 3000); axes[1].set_ylabel("ratings the average recommended movie has"); axes[1].set_title("How popular what they recommend is", fontsize=12); axes[1].grid(axis="x", visible=False)


def most(axes):
    for ax, m in zip(axes, ("popularity", "PureSVD")):
        t = MO[MO["model"] == m].sort_values("rank").iloc[::-1]; y = np.arange(len(t)); ax.barh(y, 100 * t["share_of_users"], color=COLORS[m], height=0.68)
        for yi, v in zip(y, 100 * t["share_of_users"]):
            ax.text(v + 0.8, yi, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y); ax.set_yticklabels([s if len(s) < 34 else s[:31] + "..." for s in t["title"]], fontsize=8.5); ax.set_xlim(0, 72); ax.grid(axis="y", visible=False); ax.set_xlabel("% of the 6,040 users it is recommended to"); ax.set_title(f"Most recommended: {NAMES[m]}", fontsize=12)


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14, 8)); g = fig.add_gridspec(1, 2, width_ratios=[1.15, 1]); a = fig.add_subplot(g[0]); b = fig.add_subplot(g[1])
    scores(a, 10); a.set_title("Hit rate in the top 10, by how the movie was hidden", fontsize=14); concentration(b); b.set_title("How few movies take the recommendation slots", fontsize=14)
    fig.suptitle(f"Does any recommender beat 'most popular'? Yes, up to {SM['svd_over_popularity_last']:.1f}×; the test can double any score", x=0.01, ha="left", fontsize=20, color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.9)); scores(ax); ax.set_title("Hit rate in the top 10, by recommender and by how the movie was hidden"); save(fig, "01_scores.png")
    fig, ax = plt.subplots(figsize=(10, 3.8)); activity(ax); save(fig, "02_activity.png")
    fig, ax = plt.subplots(figsize=(10, 3.8)); concentration(ax); save(fig, "03_concentration.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8)); coverage(axes); save(fig, "04_coverage.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2)); most(axes); save(fig, "05_most.png")


if __name__ == "__main__":
    main()
