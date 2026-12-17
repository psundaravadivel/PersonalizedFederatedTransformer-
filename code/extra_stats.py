"""Paired client-level tests between the main configurations and summary facts quoted in the text."""
import sys, numpy as np, pandas as pd
from scipy import stats
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(open(__file__.replace("extra_stats.py", "analyze.py"), encoding="utf-8").read().split("MODELS = [")[0])
def m(tag, key):
    return np.mean([per_client(arr(tag, s))[key] for s in seeds(tag)], 0)
rows = []
for a, b in [("fedadam", "fedavg"), ("fedadam", "clip"), ("central", "clip"), ("client", "central"), ("central", "local"),
             ("fedavg", "local"), ("fedavg", "ridge"), ("central_patch", "ridge"), ("fedavg", "central_patch")]:
    x, y = m(a, "rmse"), m(b, "rmse")
    pa = [pooled(arr(a, s))["RMSE"] for s in seeds(a)]; pb = [pooled(arr(b, s))["RMSE"] for s in seeds(b)]
    r = dict(a=a, b=b, pooled_a=np.mean(pa), pooled_b=np.mean(pb), median_diff_pct=100 * np.median((x - y) / y),
             share_a_worse=np.mean(x > y), wilcoxon_p=stats.wilcoxon(x, y).pvalue)
    if len(pa) == len(pb) == 5:
        r["paired_diff"] = np.mean(np.subtract(pa, pb)); r["paired_ci95"] = ci95(np.subtract(pa, pb)); r["t_p"] = stats.ttest_rel(pa, pb).pvalue
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/pairs.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
r2 = m("client", "r2"); print("client-noise clients with R2<0 by tier", {t: float(np.mean(r2[TIER == t] < 0)) for t in ("small", "medium", "large")})
for tag in ("central", "client"):
    print(tag, "median bias share", np.median(m(tag, "bias2_share")))
print("eligible", int(ELIGIBLE.sum()), "zero_train=0.357 share", np.mean(np.isclose(clients.train_zero_fraction, 0.357, atol=0.002)))
from scipy.stats import binom
print(binom.median(50, 40/317), binom.ppf(.99, 50, 40/317))
