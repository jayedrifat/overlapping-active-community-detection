import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = pd.concat([pd.read_csv("results/raw.csv"), pd.read_csv("results/raw_ablation.csv")], ignore_index=True)
assert d.error.fillna("").eq("").all(), d[d.error.notna()]
ORDER = ["Proposed", "BNMF (raw interaction weights)", "BNMF (structure only)", "SLPA", "CPM", "DEMON", "BigCLAM"]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MK = ["o", "s", "^", "D", "v", "P", "X"]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#333333", "xtick.color": "#666666", "ytick.color": "#666666"})

def panel(ax, exp, metric, xlabel, methods, xcol="x"):
    sub = d[d.exp == exp]
    for m in methods:
        i = ORDER.index(m)
        g = sub[sub.method == m].groupby(xcol)[metric].agg(["mean", "std"]).reset_index()
        ax.errorbar(g[xcol], g["mean"], yerr=g["std"], color=COL[i], marker=MK[i], ms=4.5, lw=2 if i == 0 else 1.3,
                    capsize=2, elinewidth=0.8, label=m)
    ax.set_xlabel(xlabel); ax.set_ylim(-0.02, 1.02)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)

def fig(exp, xlabel, methods, fname, xcol="x"):
    f, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    panel(axs[0], exp, "onmi", xlabel, methods, xcol); axs[0].set_ylabel("Overlapping NMI")
    panel(axs[1], exp, "omega", xlabel, methods, xcol); axs[1].set_ylabel("Omega index")
    h, l = axs[0].get_legend_handles_labels()
    f.legend(h, l, loc="lower center", ncol=4 if len(methods) > 3 else 3, frameon=False, fontsize=8)
    f.tight_layout(rect=(0, 0.17 if len(methods) > 3 else 0.1, 1, 1))
    f.savefig(f"results/{fname}.png", dpi=220); plt.close(f)

# x axis for the mu sweep: the realised mixing measured on each network
mu_real = d[d.exp == "mu"].groupby(["x", "seed"]).mu_real.first()
d.loc[d.exp == "mu", "mu_real"] = [mu_real[(x, s)] for x, s in zip(d[d.exp == "mu"].x, d[d.exp == "mu"].seed)]
d["mu_bin"] = d.x
fig("mu", "Mixing parameter μ", ORDER, "fig_mu")
fig("overlap", "Fraction of overlapping users", ORDER, "fig_overlap")
fig("signal", "Activity probability of cross-community ties, q", ORDER[:3], "fig_signal")

# summary tables
summ = {}
for exp in ["mu", "overlap", "signal", "alpha"]:
    sub = d[d.exp == exp]
    t = sub.groupby(["method", "x"]).agg(onmi=("onmi", "mean"), onmi_sd=("onmi", "std"), omega=("omega", "mean"),
                                         omega_sd=("omega", "std"), k=("n_comms", "mean"), ktrue=("true_comms", "mean"),
                                         sec=("seconds", "mean"), n=("seed", "count")).reset_index()
    summ[exp] = t.to_dict(orient="records")
summ["mu_real"] = d[d.exp == "mu"].groupby("x").mu_real.mean().to_dict()
json.dump(summ, open("results/summary.json", "w"), indent=1, default=float)
print("ok")
