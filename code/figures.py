#!/usr/bin/env python3
"""Figures of the paper.  python figures.py <results_dir> <tables_dir> <fig_dir> [LD2011_2014.txt]"""
import glob, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R, T, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300})
COL = {"fedavg": "#1f77b4", "fedprox": "#17becf", "fedadam": "#2ca02c", "clip": "#9467bd", "central": "#ff7f0e",
       "client": "#d62728"}
LAB = {"fedavg": "FedAvg", "fedprox": "FedProx", "fedadam": "FedAdam", "clip": "Clipping only",
       "central": "DP, calibrated noise", "client": "Per-client noise"}


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


# convergence
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for m in LAB:
    hs = [pd.read_csv(f) for f in glob.glob(f"{R}/history_{m}_s*.csv")]
    if hs:
        ax.plot(hs[0]["round"], np.mean([h.val_pinball for h in hs], 0), label=LAB[m], color=COL[m], lw=1.4)
ax.set_xlabel("Communication round"); ax.set_ylabel("Validation pinball loss (standardised units)")
ax.legend(frameon=False, ncol=2)
save(fig, "fig_convergence")

# privacy-utility
sw = pd.read_csv(f"{T}/sweep.csv"); acc = pd.read_csv(os.path.join(T, "privacy_accounting.csv")).set_index("sigma")
pooled = pd.read_csv(f"{T}/pooled.csv").set_index("model")
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for mech, col, lab in (("central", "central_aggregate_view", "Calibrated noise"), ("client", "client_aggregate_view", "Per-client noise")):
    d = sw[sw.mechanism == mech]
    x = [acc.loc[s, col] for s in d.sigma]
    ax.errorbar(x, d.rmse, yerr=d.rmse_ci95, marker="o", color=COL[mech if mech == "client" else "central"], label=lab, capsize=3)
    for xi, yi, s in zip(x, d.rmse, d.sigma):
        ax.annotate(f"σ={s:g}", (xi, yi), textcoords="offset points", xytext=(3, 5), fontsize=7)
ax.axhline(pooled.loc["fedadam", "RMSE"], ls="--", color=COL["fedadam"], lw=1, label="FedAdam, no clipping or noise")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("ε for an observer of the aggregate (δ = 1e-5; smaller is more private)"); ax.set_ylabel("Pooled test RMSE (kW)")
ax.legend(frameon=False)
save(fig, "fig_privacy_utility")

# coverage and pinball by horizon
hz = pd.read_csv(f"{T}/horizon.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for m in ("fedadam", "clip", "central", "client"):
    d = hz[(hz.model == m) & (hz.variant == "raw")]
    axs[0].plot(d.h, d.coverage, color=COL[m], label=LAB[m]); axs[1].plot(d.h, d.pinball, color=COL[m], label=LAB[m])
    d = hz[(hz.model == m) & (hz.variant == "cqr")]
    axs[0].plot(d.h, d.coverage, color=COL[m], ls=":")
axs[0].axhline(.8, color="k", lw=.8, ls="--"); axs[0].set_ylabel("Coverage of the 80% interval"); axs[0].set_ylim(0, 1)
axs[1].set_ylabel("Pooled pinball loss (kW)"); axs[1].set_yscale("log")
for a in axs:
    a.set_xlabel("Forecast step (h)")
axs[0].legend(frameon=False, fontsize=7, loc="lower left")
save(fig, "fig_horizon")

# client-level NRMSE distributions
clients = pd.read_csv(f"{R}/clients.csv")
I = dict(n=0, se=1)


def nrmse(m):
    v = []
    for f in glob.glob(f"{R}/eval_{m}_s*.npz"):
        a = np.load(f)["raw"].sum(1); v.append(np.sqrt(a[:, I["se"]] / a[:, I["n"]]) / clients.train_sd_kw.values)
    return np.mean(v, 0)


names = [("snaive24", "Seasonal naive"), ("ridge", "Ridge"), ("local", "Local only"), ("fedadam", "FedAdam"),
         ("clip", "Clipping only"), ("central", "DP calibrated"), ("client", "Per-client noise")]
fig, ax = plt.subplots(figsize=(6.8, 3.3))
ax.boxplot([nrmse(m) for m, _ in names], showfliers=False, widths=.55)
ax.set_xticks(range(1, len(names) + 1), [n for _, n in names], rotation=20)
ax.set_ylabel("Client RMSE / training-set std. dev.")
save(fig, "fig_client_nrmse")


# architecture diagram
def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc=fc, ec="#333333", lw=.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2)


def arrow(ax, a, b, text="", off=(0, 0)):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=.9, color="#333333"))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, fontsize=7.2, ha="center", style="italic")


fig, ax = plt.subplots(figsize=(7.4, 4.4)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, .02, .70, .29, .24, "317 smart-meter clients\nhourly demand (kW)\nchronological 70/15/15 split\nper-client standardisation", "#dbe9f6")
box(ax, .37, .70, .29, .24, "Local training of the\nPatch-Transformer\n(168 h → 24 h,\n10/50/90% quantiles)", "#dbe9f6")
box(ax, .72, .70, .26, .24, "Update clipping\n‖u‖ ≤ C\n(Eq. 21)", "#fde3c8")
box(ax, .72, .36, .26, .24, "Aggregation\nGaussian noise on the sum\n(secure aggregation or\ntrusted server, Eq. 22)", "#fde3c8")
box(ax, .37, .36, .29, .24, "FedAdam server update\n(Eqs. 17–20)\nglobal model", "#e2f0d9")
box(ax, .02, .36, .29, .24, "Client selection\nuniform / loss-based /\nactor–critic policy\n(Eqs. 24–27)", "#ece2f4")
box(ax, .16, .04, .31, .21, "Personalisation\none local fine-tuning epoch\n(Eq. 28)", "#e2f0d9")
box(ax, .55, .04, .31, .21, "Quantile Forecast\nnon-negativity and conformal\nadjustment fitted on validation", "#f2f2f2")
arrow(ax, (.31, .82), (.37, .82)); arrow(ax, (.66, .82), (.72, .82)); arrow(ax, (.85, .70), (.85, .60))
arrow(ax, (.72, .48), (.66, .48)); arrow(ax, (.37, .48), (.31, .48), "validation\nloss", (0, .02))
arrow(ax, (.17, .60), (.45, .70), "selected clients", (-.07, .01))
arrow(ax, (.46, .36), (.36, .25)); arrow(ax, (.47, .145), (.55, .145)); arrow(ax, (.56, .36), (.67, .25))
save(fig, "fig_architecture")

# data figures from the raw file (also the example forecast)
if len(sys.argv) > 4:
    df = pd.read_csv(sys.argv[4], sep=";", decimal=",", index_col=0, parse_dates=True, low_memory=False).fillna(0.0)
    h = df.resample("1h").mean()[clients.client.tolist()]
    g = h.mean(axis=1)
    fig, ax = plt.subplots(figsize=(7, 2.6)); ax.plot(g.index[:720], g.iloc[:720], lw=.9)
    ax.set_ylabel("Mean demand (kW)"); ax.set_xlabel("Date (January 2011)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d Jan"))
    save(fig, "fig_load30")
    prof = h.iloc[:int(.7 * len(h))]; prof = prof.groupby(prof.index.hour).mean().mean(axis=1)
    fig, ax = plt.subplots(figsize=(5, 2.6)); ax.plot(prof.index, prof.values, marker="o", ms=3)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean demand (kW)")
    save(fig, "fig_intraday")
    m = np.sort(h.mean().values)
    fig, ax = plt.subplots(figsize=(6, 2.6)); ax.plot(np.arange(1, len(m) + 1), m); ax.set_yscale("log")
    ax.set_xlabel("Client rank by mean demand"); ax.set_ylabel("Mean demand (kW, log scale)")
    save(fig, "fig_heterogeneity")

    # example forecast: client MT_001, first window of the test segment
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fedgridformer as fg
    fg.DEV = "cpu"
    x = h["MT_001"].values; tr = int(.7 * len(x)); va = int(.85 * len(x)); mu, sd = x[:tr].mean(), x[:tr].std()
    z = torch.tensor((x[va:va + 168] - mu) / sd, dtype=torch.float32)[None]
    fig, ax = plt.subplots(figsize=(6.5, 3.2)); hours = np.arange(1, 25)
    ax.plot(hours, x[va + 168:va + 192], color="k", label="Observed")
    for name in ("fedadam", "central"):
        model = fg.PatchTransformer(); model.load_state_dict(torch.load(f"{R}/ckpt_{name}_s42.pt", map_location="cpu")); model.eval()
        with torch.no_grad():
            q = np.clip(model(z)[0].numpy() * sd + mu, 0, None)
        ax.plot(hours, q[:, 1], color=COL[name], label=f"{LAB[name]}: median")
        ax.fill_between(hours, q[:, 0], q[:, 2], color=COL[name], alpha=.18, label=f"{LAB[name]}: 80% interval")
    ax.set_xlabel("Forecast step (h)"); ax.set_ylabel("Demand (kW)"); ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, "fig_example")
print("figures written to", OUT)
