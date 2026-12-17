#!/usr/bin/env python3
"""Compute every table of the study from the files written by fedgridformer.py.
   python analyze.py <results_dir> <tables_dir>"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
STAT = ["n", "se", "ae", "sy", "sy2", "sabs", "smape", "sape", "nape", "cov", "width", "wink", "pin", "neg", "bias"]
I = {k: j for j, k in enumerate(STAT)}
TOP2 = ["MT_362", "MT_196"]

clients = pd.read_csv(f"{R}/clients.csv")
NAMES = clients.client.tolist()
C = len(NAMES)
order = np.argsort(clients.train_mean_kw.values, kind="stable")
TIER = np.empty(C, object)
for name, g in zip(("small", "medium", "large"), np.array_split(order, 3)):
    TIER[g] = name
ELIGIBLE = clients.train_zero_fraction.values <= 0.35
NOTTOP = ~clients.client.isin(TOP2).values
ALL = np.ones(C, bool)

EV = {}                                   # (tag, seed) -> dict of arrays
for f in glob.glob(f"{R}/eval_*_s*.npz"):
    m = re.match(r"eval_(.+)_s(\d+)\.npz", os.path.basename(f))
    EV[(m.group(1), int(m.group(2)))] = dict(np.load(f))


def seeds(tag):
    return sorted(s for t, s in EV if t == tag)


def arr(tag, seed, var="raw"):
    return EV[(tag, seed)][var]                 # (clients, H, stats)


def pooled(a, mask=None, hz=None):
    if mask is not None:
        a = a[mask]
    if hz is not None:
        a = a[:, hz:hz + 1]
    t = a.sum((0, 1))
    n = t[I["n"]]
    var = t[I["sy2"]] / n - (t[I["sy"]] / n) ** 2
    rmse = np.sqrt(t[I["se"]] / n)
    return dict(MAE=t[I["ae"]] / n, RMSE=rmse, sMAPE=100 * t[I["smape"]] / n,
                safeMAPE=100 * t[I["sape"]] / max(t[I["nape"]], 1), R2=1 - t[I["se"]] / (n * var),
                NRMSE=rmse / max(np.sqrt(var), t[I["sabs"]] / n), coverage=t[I["cov"]] / n, width=t[I["width"]] / n,
                winkler=t[I["wink"]] / n, pinball=t[I["pin"]] / n, negative=t[I["neg"]] / n, bias=t[I["bias"]] / n)


def per_client(a):
    t = a.sum(1)
    n = t[:, I["n"]]
    var = t[:, I["sy2"]] / n - (t[:, I["sy"]] / n) ** 2
    mse = t[:, I["se"]] / n
    scale = np.maximum(np.maximum(clients.train_sd_kw.values, t[:, I["sabs"]] / n), 1e-3)
    r2 = np.where(np.sqrt(np.maximum(var, 0)) > 0.02 * scale, 1 - mse / np.maximum(var, 1e-12), np.nan)
    return dict(rmse=np.sqrt(mse), nrmse=np.sqrt(mse) / clients.train_sd_kw.values, r2=r2, mse=mse, sse=t[:, I["se"]],
                bias2_share=(t[:, I["bias"]] / n) ** 2 / np.maximum(mse, 1e-12), coverage=t[:, I["cov"]] / n)


def over_seeds(tag, fn):
    rows = [fn(arr(tag, s)) for s in seeds(tag)]
    d = pd.DataFrame(rows)
    out = {k: d[k].mean() for k in d}
    out.update({k + "_sd": d[k].std(ddof=1) if len(d) > 1 else np.nan for k in d})
    out["seeds"] = len(d)
    return out


def ci95(x):
    x = np.asarray(x, float)
    return float(stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


MODELS = ["snaive24", "snaive168", "ridge", "xgboost", "local", "central_lstm", "central_patch",
          "fedavg", "fedprox", "fedadam", "clip", "central", "client",
          "sel-uniform", "sel-loss", "sel-policy", "nn-uniform", "nn-loss", "nn-policy"]
have = [m for m in MODELS if seeds(m)]

# 1 pooled metrics
pd.DataFrame([dict(model=m, **over_seeds(m, pooled)) for m in have]).to_csv(f"{OUT}/pooled.csv", index=False)

# 2 client-level metrics (computed per seed, then averaged)
def client_level(a):
    p = per_client(a)
    ref = per_client(arr("snaive24", seeds("snaive24")[0]))
    skill = 1 - p["mse"] / ref["mse"]
    return dict(median_rmse=np.median(p["rmse"]), q25_rmse=np.quantile(p["rmse"], .25), q75_rmse=np.quantile(p["rmse"], .75),
                median_nrmse=np.median(p["nrmse"]), median_skill=np.median(skill), share_skill_neg=np.mean(skill < 0),
                median_r2=np.nanmedian(p["r2"]), mean_r2=np.nanmean(p["r2"]), share_r2_neg=np.nanmean(p["r2"] < 0),
                median_bias_share=np.median(p["bias2_share"]))


pd.DataFrame([dict(model=m, **over_seeds(m, client_level)) for m in have]).to_csv(f"{OUT}/client_level.csv", index=False)

# 3 load tiers and the two largest clients
def tiers(a):
    d = {f"rmse_{t}": pooled(a, TIER == t)["RMSE"] for t in ("small", "medium", "large")}
    d.update({f"nrmse_med_{t}": np.median(per_client(a)["nrmse"][TIER == t]) for t in ("small", "medium", "large")})
    d["rmse_all"] = pooled(a)["RMSE"]
    d["rmse_excl_top2"] = pooled(a, NOTTOP)["RMSE"]
    d["r2_excl_top2"] = pooled(a, NOTTOP)["R2"]
    s = per_client(a)["sse"]
    d["top2_sse_share"] = s[~NOTTOP].sum() / s.sum()
    d["rmse_eligible"] = pooled(a, ELIGIBLE)["RMSE"]
    return d


pd.DataFrame([dict(model=m, **over_seeds(m, tiers)) for m in have]).to_csv(f"{OUT}/tiers.csv", index=False)

# 4 privacy-utility sweep
rows = []
for mech in ("central", "client"):
    for sg in (0.5, 0.8, 1.0, 1.5, 2.0):
        tag = mech if sg == 1.0 else f"{mech}{sg}"
        if not seeds(tag):
            continue
        v = [pooled(arr(tag, s)) for s in seeds(tag)]
        rm = [x["RMSE"] for x in v]
        rows.append(dict(mechanism=mech, sigma=sg, seeds=len(rm), rmse=np.mean(rm), rmse_ci95=ci95(rm),
                         mae=np.mean([x["MAE"] for x in v]), r2=np.mean([x["R2"] for x in v]),
                         median_nrmse=np.mean([np.median(per_client(arr(tag, s))["nrmse"]) for s in seeds(tag)]),
                         coverage=np.mean([x["coverage"] for x in v])))
pd.DataFrame(rows).to_csv(f"{OUT}/sweep.csv", index=False)

# 5 selection comparisons (paired over seeds and over clients)
rows, seedrows = [], []
for prefix in ("sel", "nn"):
    base = f"{prefix}-uniform"
    for other in (f"{prefix}-loss", f"{prefix}-policy"):
        ss = sorted(set(seeds(base)) & set(seeds(other)))
        if len(ss) < 2:
            continue
        a = np.array([pooled(arr(base, s))["RMSE"] for s in ss]); b = np.array([pooled(arr(other, s))["RMSE"] for s in ss])
        for s, x, y in zip(ss, a, b):
            seedrows.append(dict(regime=prefix, selector=other.split("-")[1], seed=s, uniform=x, other=y, diff=y - x))
        ca = np.mean([per_client(arr(base, s))["rmse"] for s in ss], 0); cb = np.mean([per_client(arr(other, s))["rmse"] for s in ss], 0)
        ssea = np.mean([per_client(arr(base, s))["sse"] for s in ss], 0); sseb = np.mean([per_client(arr(other, s))["sse"] for s in ss], 0)
        dsse = sseb - ssea
        top = np.argsort(-np.abs(dsse))[:5]
        w = stats.wilcoxon(cb, ca)
        d = b - a
        rows.append(dict(regime=prefix, selector=other.split("-")[1], seeds=len(ss), uniform_rmse=a.mean(), rmse=b.mean(),
                         diff=d.mean(), diff_ci95=ci95(d), seeds_worse=int((d > 0).sum()), t_p=stats.ttest_rel(b, a).pvalue,
                         wilcoxon_W=w.statistic, wilcoxon_p=w.pvalue, median_client_diff_pct=100 * np.median((cb - ca) / ca),
                         share_clients_worse=np.mean(cb > ca), delta_sse_total=dsse.sum(),
                         top5_clients=";".join(np.array(NAMES)[top]), top5_share_of_delta=dsse[top].sum() / dsse.sum()))
pd.DataFrame(rows).to_csv(f"{OUT}/selection.csv", index=False)
pd.DataFrame(seedrows).to_csv(f"{OUT}/selection_by_seed.csv", index=False)

part = []
for m in ("sel-uniform", "sel-loss", "sel-policy", "nn-uniform", "nn-loss", "nn-policy"):
    for s in seeds(m):
        p = np.load(f"{R}/participation_{m}_s{s}.npy")
        h = pd.read_csv(f"{R}/history_{m}_s{s}.csv")
        part.append(dict(model=m, seed=s, distinct_clients=int((p > 0).sum()), max_participation=int(p.max()),
                         mean_sel_train_kw=h.mean_sel_train_kw.mean(), share_large=float(p[TIER == "large"].sum() / p.sum())))
pd.DataFrame(part).to_csv(f"{OUT}/participation.csv", index=False)

# 6 calibration
rows, hz = [], []
for m in have:
    if "cqr" not in EV[(m, seeds(m)[0])]:
        continue
    for var in ("raw", "nonneg", "cqr"):
        v = [pooled(arr(m, s, var)) for s in seeds(m)]
        d = {k: np.mean([x[k] for x in v]) for k in ("coverage", "width", "winkler", "pinball", "negative")}
        for t in ("small", "medium", "large"):
            g = [pooled(arr(m, s, var), TIER == t) for s in seeds(m)]
            for k in ("coverage", "width", "winkler", "pinball"):
                d[f"{k}_{t}"] = np.mean([x[k] for x in g])
        rows.append(dict(model=m, variant=var, **d))
        for h in range(24):
            v = [pooled(arr(m, s, var), hz=h) for s in seeds(m)]
            hz.append(dict(model=m, variant=var, h=h + 1,
                           **{k: np.mean([x[k] for x in v]) for k in ("coverage", "width", "winkler", "pinball", "RMSE", "MAE", "sMAPE", "R2")}))
    vp = np.mean([EV[(m, s)]["val_pinball_raw_nonneg"] for s in seeds(m)], 0)
    rows.append(dict(model=m, variant="validation_pinball_over_sd", coverage=np.nan, width=vp[0], winkler=vp[1]))
pd.DataFrame(rows).to_csv(f"{OUT}/calibration.csv", index=False)
pd.DataFrame(hz).to_csv(f"{OUT}/horizon.csv", index=False)

# 7 personalization
rows = []
for g in ("fedadam", "central", "client"):
    ss = sorted(set(seeds(g)) & set(seeds(f"pers-{g}")) & set(seeds("local")))
    if not ss:
        continue
    sh = np.mean([per_client(arr(g, s))["rmse"] for s in ss], 0)
    pe = np.mean([per_client(arr(f"pers-{g}", s))["rmse"] for s in ss], 0)
    lo = np.mean([per_client(arr("local", s))["rmse"] for s in ss], 0)
    imp = 100 * (sh - pe) / sh
    rows.append(dict(global_model=g, seeds=len(ss),
                     pooled_shared=np.mean([pooled(arr(g, s))["RMSE"] for s in ss]),
                     pooled_pers=np.mean([pooled(arr(f"pers-{g}", s))["RMSE"] for s in ss]),
                     pooled_local=np.mean([pooled(arr("local", s))["RMSE"] for s in ss]),
                     med_shared=np.median(sh), med_pers=np.median(pe), med_local=np.median(lo),
                     med_improvement=np.median(imp), q25_improvement=np.quantile(imp, .25), q75_improvement=np.quantile(imp, .75),
                     min_improvement=imp.min(), max_improvement=imp.max(), share_improved=np.mean(pe < sh),
                     share_worse=np.mean(pe > sh), share_pers_beats_local=np.mean(pe < lo), share_shared_beats_local=np.mean(sh < lo),
                     wilcoxon_p=stats.wilcoxon(pe, sh).pvalue))
    pd.DataFrame(dict(client=NAMES, tier=TIER, shared=sh, personalized=pe, local=lo, improvement_pct=imp)).to_csv(
        f"{OUT}/personalization_clients_{g}.csv", index=False)
pd.DataFrame(rows).to_csv(f"{OUT}/personalization.csv", index=False)

# 8 temporal splits and the training-only eligibility panel
rows = []
for split in ("main", "early1", "early2"):
    for m in ("fedadam", "clip", "central", "client", "sel-uniform", "sel-policy"):
        tag = m if split == "main" else f"{m}@{split}"
        ss = [s for s in seeds(tag) if s <= 44]
        if not ss:
            continue
        v = [pooled(arr(tag, s)) for s in ss]
        rows.append(dict(split=split, model=m, seeds=len(ss), rmse=np.mean([x["RMSE"] for x in v]),
                         rmse_sd=np.std([x["RMSE"] for x in v], ddof=1) if len(v) > 1 else np.nan,
                         r2=np.mean([x["R2"] for x in v]), coverage=np.mean([x["coverage"] for x in v])))
pd.DataFrame(rows).to_csv(f"{OUT}/splits.csv", index=False)
rows = []
for m in ("fedadam", "central", "client"):
    tag = f"{m}@traineligible"
    if not seeds(tag):
        continue
    rows.append(dict(model=m, clients_retrained=int(ELIGIBLE.sum()),
                     rmse_retrained=np.mean([pooled(arr(tag, s))["RMSE"] for s in seeds(tag)]),
                     r2_retrained=np.mean([pooled(arr(tag, s))["R2"] for s in seeds(tag)]),
                     rmse_fullpanel_model_same_clients=np.mean([pooled(arr(m, s), ELIGIBLE)["RMSE"] for s in seeds(tag)])))
pd.DataFrame(rows).to_csv(f"{OUT}/eligibility.csv", index=False)

# 9 training diagnostics
rows = []
for f in glob.glob(f"{R}/history_*_s*.csv"):
    m = re.match(r"history_(.+)_s(\d+)\.csv", os.path.basename(f))
    if m.group(1).startswith("central_"):
        continue
    h = pd.read_csv(f)
    rows.append(dict(model=m.group(1), seed=int(m.group(2)), final_val=h.val_pinball.iloc[-1], update_norm=h.mean_update_norm.mean(),
                     frac_clipped=h.frac_clipped.mean(), mean_selected=h.n_selected.mean(), reward_mean=h.reward.mean(), reward_sd=h.reward.std()))
pd.DataFrame(rows).groupby("model").mean(numeric_only=True).to_csv(f"{OUT}/training.csv")
print("tables written to", OUT)
