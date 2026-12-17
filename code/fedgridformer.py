#!/usr/bin/env python3
"""
FedGridFormer-RL experiments on UCI ElectricityLoadDiagrams2011-2014.

All client models of one communication round are trained in parallel with batched
("stacked") parameters, so every table of the study can be regenerated on a free
GPU. Every evaluation writes per-client x per-horizon sufficient statistics; the
tables are computed from those files by analyze.py.

  python fedgridformer.py --data LD2011_2014.txt --out results          # everything
  python fedgridformer.py --smoke --out smoke                           # synthetic check
"""
import argparse, json, math, os, subprocess, sys, time, glob
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

LB, H, PL, ST = 168, 24, 24, 12
D, NH, NL = 96, 8, 3
NP = 1 + (LB - PL) // ST
LR, BATCH, WINDOWS, LOCAL_EPOCHS, ROUNDS, K = 5e-4, 128, 800, 2, 50, 40
CLIP = 1.0
EVAL_W = 500
SEEDS = [42, 43, 44, 45, 46]
STAT = ["n", "se", "ae", "sy", "sy2", "sabs", "smape", "sape", "nape", "cov", "width", "wink", "pin", "neg", "bias"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ data
def load_hourly(path, smoke=False):
    if smoke and path is None:
        rng = np.random.default_rng(0); T = 24 * 90; t = np.arange(T); X = {}
        for i in range(12):
            a = 10 ** rng.uniform(1, 3)
            s = a * (1 + .4 * np.sin(2 * np.pi * t / 24 + rng.uniform(0, 6)) + .2 * np.sin(2 * np.pi * t / 168)
                     + rng.normal(0, .1, T))
            X[f"MT_{i+1:03d}"] = np.clip(s, 0, None)
        df = pd.DataFrame(X); return df, list(df.columns)
    df = pd.read_csv(path, sep=";", decimal=",", index_col=0, parse_dates=True, low_memory=False)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0).sort_index()
    # activity filter of the study: zero fraction on every 20th 15-minute row, full recording, <= 0.35
    scan = df.iloc[19::20]
    zf = (scan == 0).mean()
    panel = sorted(zf[zf <= 0.35].index.tolist())
    return df.resample("1h").mean(), panel


class Data:
    """Per-client scaled series on the device. split = (train_end, val_end, test_end) as fractions."""
    def __init__(self, hourly, clients, split=(0.70, 0.85, 1.0)):
        x = hourly[clients].values.astype(np.float64).T            # C x T, kW
        T = x.shape[1]
        self.tr, self.va, self.te = int(split[0] * T), int(split[1] * T), int(round(split[2] * T))
        self.clients = clients; self.C = len(clients)
        mu = x[:, :self.tr].mean(1); sd = x[:, :self.tr].std(1)
        sd = np.where(sd < 1e-8, 1.0, sd)
        self.mu_np, self.sd_np = mu, sd
        self.zero_train = (x[:, :self.tr] == 0).mean(1)
        self.mu = torch.tensor(mu, device=DEV, dtype=torch.float64)
        self.sd = torch.tensor(sd, device=DEV, dtype=torch.float64)
        self.s = torch.tensor((x - mu[:, None]) / sd[:, None], device=DEV, dtype=torch.float32)
        self.bounds = {"train": (0, self.tr), "val": (self.tr, self.va), "test": (self.va, self.te)}

    def starts(self, split, m):
        a, b = self.bounds[split]; nv = (b - a) - LB - H + 1
        st = np.arange(nv) if m is None or m >= nv else np.linspace(0, nv - 1, m).astype(int)
        return torch.tensor(st + a, device=DEV, dtype=torch.long)

    def windows(self, cidx, pos):
        """cidx: (n,) client indices, pos: (n, B) absolute start indices -> x (n,B,LB), y (n,B,H)."""
        n, B = pos.shape
        off = torch.arange(LB + H, device=DEV)
        idx = (pos.unsqueeze(-1) + off).view(n, -1)
        w = torch.gather(self.s[cidx], 1, idx).view(n, B, LB + H)
        return w[..., :LB], w[..., LB:]


# ------------------------------------------------------------------ model
class PatchTransformer(nn.Module):
    """Reference definition (used for initialisation and for the centralized baseline)."""
    def __init__(self):
        super().__init__()
        self.patch_proj = nn.Linear(PL, D); self.pos = nn.Parameter(torch.randn(1, NP, D) * .02)
        layer = nn.TransformerEncoderLayer(D, NH, 4 * D, 0.1, batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, NL, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D); self.head = nn.Linear(D, H * 3)

    def forward(self, x):
        z = self.patch_proj(x.unfold(1, PL, ST)) + self.pos
        z = self.norm(self.encoder(z).mean(1))
        return quantiles(self.head(z).view(x.size(0), H, 3))


def quantiles(o):
    q10 = o[..., 0]; q50 = q10 + F.softplus(o[..., 1]); q90 = q50 + F.softplus(o[..., 2])
    return torch.stack([q10, q50, q90], -1)


def init_state(seed):
    torch.manual_seed(seed)
    return {k: v.detach().to(DEV) for k, v in PatchTransformer().state_dict().items()}


def stack(state, M):
    return {k: v.unsqueeze(0).expand(M, *v.shape).clone() for k, v in state.items()}


def lin(x, W, b):                       # x (M,n,in), W (M,out,in), b (M,out)
    return torch.baddbmm(b.unsqueeze(1), x, W.transpose(1, 2))


def ln(x, w, b):                        # per-client layer norm over the last dim
    return F.layer_norm(x, (x.shape[-1],)) * w.unsqueeze(1) + b.unsqueeze(1)


def forward(P, x, train):
    """P: stacked parameters (M, ...), x: (M,B,LB) -> (M,B,H,3)."""
    M, B, _ = x.shape
    drop = lambda t: F.dropout(t, 0.1, train)
    z = lin(x.unfold(2, PL, ST).reshape(M, B * NP, PL), P["patch_proj.weight"], P["patch_proj.bias"])
    z = (z.view(M, B, NP, D) + P["pos"].view(M, 1, NP, D)).reshape(M, B * NP, D)
    dh = D // NH
    for l in range(NL):
        g = f"encoder.layers.{l}."
        y = ln(z, P[g + "norm1.weight"], P[g + "norm1.bias"])
        qkv = lin(y, P[g + "self_attn.in_proj_weight"], P[g + "self_attn.in_proj_bias"])
        q, k, v = (t.reshape(M * B, NP, NH, dh).transpose(1, 2) for t in qkv.split(D, -1))
        a = drop(torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(dh), -1))
        o = (a @ v).transpose(1, 2).reshape(M, B * NP, D)
        z = z + drop(lin(o, P[g + "self_attn.out_proj.weight"], P[g + "self_attn.out_proj.bias"]))
        y = ln(z, P[g + "norm2.weight"], P[g + "norm2.bias"])
        f = drop(F.gelu(lin(y, P[g + "linear1.weight"], P[g + "linear1.bias"])))
        z = z + drop(lin(f, P[g + "linear2.weight"], P[g + "linear2.bias"]))
    h = ln(z.view(M, B, NP, D).mean(2), P["norm.weight"], P["norm.bias"])
    return quantiles(lin(h, P["head.weight"], P["head.bias"]).view(M, B, H, 3))


def pinball_each(pred, y):
    """mean pinball per client: pred (M,B,H,3), y (M,B,H) -> (M,)."""
    q = torch.tensor([.1, .5, .9], device=pred.device)
    e = y.unsqueeze(-1) - pred
    return torch.maximum(q * e, (q - 1) * e).mean((1, 2, 3))


# ------------------------------------------------------------------ vectorised local training
def local_train(data, state, cidx, epochs, gen, lr=LR, windows=None, mu=0.0, init=None, opt=None):
    """Train len(cidx) independent client models in parallel. Returns stacked parameters.
    AdamW (weight decay 0.01) and gradient-norm clipping at 1.0 are applied per client."""
    M = len(cidx)
    P = {k: v.clone() for k, v in init.items()} if init is not None else stack(state, M)
    for p in P.values():
        p.requires_grad_(True)
    keys = list(P)
    st = data.starts("train", windows or WINDOWS)
    n = len(st)
    if opt is None:
        opt = {"t": 0, "m": {k: torch.zeros_like(P[k]) for k in keys}, "v": {k: torch.zeros_like(P[k]) for k in keys}}
    for _ in range(epochs):
        perm = torch.rand(M, n, generator=gen, device=DEV).argsort(1)
        for b in range(0, n, BATCH):
            x, y = data.windows(cidx, st[perm[:, b:b + BATCH]])
            loss = pinball_each(forward(P, x, True), y).sum()
            grads = list(torch.autograd.grad(loss, [P[k] for k in keys]))
            with torch.no_grad():
                if mu > 0:
                    grads = [g + mu * (P[k] - state[k]) for k, g in zip(keys, grads)]
                norm = torch.sqrt(sum(g.reshape(M, -1).pow(2).sum(1) for g in grads))
                coef = (1.0 / (norm + 1e-6)).clamp(max=1.0)
                grads = [g * coef.view(M, *([1] * (g.dim() - 1))) for g in grads]
                opt["t"] += 1
                t = opt["t"]
                ps = [P[k] for k in keys]; ms = [opt["m"][k] for k in keys]; vs = [opt["v"][k] for k in keys]
                torch._foreach_mul_(ps, 1 - lr * 0.01)
                torch._foreach_mul_(ms, 0.9); torch._foreach_add_(ms, grads, alpha=0.1)
                torch._foreach_mul_(vs, 0.999); torch._foreach_addcmul_(vs, grads, grads, value=0.001)
                den = torch._foreach_sqrt(vs); torch._foreach_div_(den, math.sqrt(1 - 0.999 ** t)); torch._foreach_add_(den, 1e-8)
                torch._foreach_addcdiv_(ps, ms, den, value=-lr / (1 - 0.9 ** t))
    return {k: v.detach() for k, v in P.items()}


@torch.no_grad()
def val_losses(data, state, cidx, windows=128, chunk=40):
    """pinball loss of one global model on the validation windows of each client in cidx."""
    st = data.starts("val", windows); out = []
    for i in range(0, len(cidx), chunk):
        c = cidx[i:i + chunk]; x, y = data.windows(c, st.expand(len(c), -1))
        P = {k: v.unsqueeze(0).expand(len(c), *v.shape) for k, v in state.items()}
        out.append(pinball_each(forward(P, x, False), y))
    return torch.cat(out)


# ------------------------------------------------------------------ selectors
class Policy:
    """Actor-critic client selection with a Plackett-Luce policy: K clients are sampled without
    replacement (Gumbel top-K) and the actor follows the exact likelihood gradient of that sample."""
    def __init__(self, data, seed, lr=3e-4):
        torch.manual_seed(1000 + seed)
        self.actor = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1)).to(DEV)
        self.critic = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)).to(DEV)
        self.oa = torch.optim.Adam(self.actor.parameters(), lr); self.oc = torch.optim.Adam(self.critic.parameters(), lr)
        self.lm = torch.log1p(torch.tensor(data.mu_np, dtype=torch.float32, device=DEV).clamp(min=0))
        self.ls = torch.log1p(torch.tensor(data.sd_np, dtype=torch.float32, device=DEV))
        self.last = torch.zeros(data.C, device=DEV)

    def obs(self, t, loss):
        x = torch.stack([loss, self.lm, self.ls, ((t - self.last) / 10).clamp(max=1)], 1)
        med = x.median(0).values
        mad = (x - med).abs().median(0).values
        return (x - med) / torch.maximum(mad, 0.05 * med.abs() + 1e-2)

    def select(self, o, k, gen):
        s = self.actor(o).squeeze(-1)
        u = torch.rand(len(s), generator=gen, device=DEV).clamp(1e-9, 1 - 1e-9)
        order = torch.argsort(s.detach() - torch.log(-torch.log(u)), descending=True)
        # log-likelihood of the ordered sample without replacement
        so = s[order]
        tail = torch.logcumsumexp(so.flip(0), 0).flip(0)
        logp = (so[:k] - tail[:k]).sum()
        return order[:k], logp

    def update(self, o, logp, reward, t, chosen):
        value = self.critic(o.mean(0, keepdim=True)).squeeze()
        adv = (reward - value).detach()
        self.oa.zero_grad(); (-adv * logp).backward(); nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0); self.oa.step()
        self.oc.zero_grad(); ((value - reward) ** 2).backward(); nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0); self.oc.step()
        self.last[chosen] = t
        return float(adv)


# ------------------------------------------------------------------ federated engine
def run_fl(data, seed, server="fedadam", privacy="none", sigma=0.0, selector="poisson", mu=0.0,
           rounds=ROUNDS, log=None):
    """server: fedavg | fedadam.  privacy: none | clip | central | client.
    central: Gaussian noise of sd sigma*C added once to the sum of clipped updates (equal in distribution to
             per-client shares of sd sigma*C/sqrt(|S_t|) under secure aggregation).
    client:  noise of sd sigma*C added by every client (not calibrated to the aggregate).
    selector: poisson (q = K/N) | uniform (exactly K) | loss (K largest validation losses) | policy."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    ngen = torch.Generator(device=DEV).manual_seed(seed + 500)
    state = init_state(seed)
    N = data.C; k = min(K, N)
    everyone = torch.arange(N, device=DEV)
    reward_set = torch.tensor(np.sort(np.random.default_rng(10_000 + seed).choice(N, min(32, N), replace=False)), device=DEV)
    m = {n: torch.zeros_like(v) for n, v in state.items()}; vv = {n: torch.zeros_like(v) for n, v in state.items()}
    policy = Policy(data, seed) if selector == "policy" else None
    prev = float(val_losses(data, state, reward_set, 256).mean())
    hist = []; part = np.zeros(N, int)
    for t in range(1, rounds + 1):
        logp = obs = None
        if selector == "poisson":
            sel = np.flatnonzero(rng.random(N) < k / N)
        elif selector == "uniform":
            sel = rng.choice(N, k, replace=False)
        else:
            loss = val_losses(data, state, everyone)            # refreshed for every client, every round
            if selector == "loss":
                sel = torch.topk(loss, k).indices.cpu().numpy()
            else:
                obs = policy.obs(t, loss)
                chosen, logp = policy.select(obs, k, gen)
                sel = chosen.cpu().numpy()
        cidx = torch.tensor(np.asarray(sel), device=DEV, dtype=torch.long)
        part[sel] += 1
        M = len(sel)
        P = local_train(data, state, cidx, LOCAL_EPOCHS, gen, mu=mu)
        with torch.no_grad():
            delta = {n: P[n] - state[n] for n in P}
            norms = torch.sqrt(sum(d.reshape(M, -1).pow(2).sum(1) for d in delta.values()))
            if privacy != "none":
                f = (CLIP / (norms + 1e-12)).clamp(max=1.0)
                delta = {n: d * f.view(M, *([1] * (d.dim() - 1))) for n, d in delta.items()}
            if privacy == "client":
                delta = {n: d + sigma * CLIP * torch.randn(d.shape, generator=ngen, device=DEV) for n, d in delta.items()}
            total = {n: d.sum(0) for n, d in delta.items()}
            if privacy == "central":
                total = {n: s + sigma * CLIP * torch.randn(s.shape, generator=ngen, device=DEV) for n, s in total.items()}
            if server == "fedavg":
                state = {n: state[n] + total[n] / M for n in state}
            else:
                for n in state:
                    a = total[n] / k                             # constant divisor K
                    m[n] = 0.9 * m[n] + 0.1 * a; vv[n] = 0.99 * vv[n] + 0.01 * a * a
                    state[n] = state[n] + 0.01 * (m[n] / (1 - 0.9 ** t)) / (torch.sqrt(vv[n] / (1 - 0.99 ** t)) + 1e-3)
        cur = float(val_losses(data, state, reward_set, 256).mean())
        rew = prev - cur
        adv = policy.update(obs, logp, rew, t, cidx) if policy is not None else float("nan")
        prev = cur
        hist.append(dict(round=t, n_selected=M, val_pinball=cur, reward=rew, advantage=adv,
                         mean_update_norm=float(norms.mean()), frac_clipped=float((norms > CLIP).float().mean()),
                         mean_sel_train_kw=float(data.mu_np[sel].mean())))
    return state, pd.DataFrame(hist), part


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict(data, params, cidx, starts, stacked):
    """quantile predictions (n_clients, W, H, 3) in scaled units."""
    n, W = len(cidx), len(starts)
    out = torch.empty(n, W, H, 3, device=DEV)
    step = 8 if n > 8 else n
    for i in range(0, n, step):
        c = cidx[i:i + step]
        P = {k: (v[i:i + step] if stacked else v.unsqueeze(0).expand(len(c), *v.shape)) for k, v in params.items()}
        x, _ = data.windows(c, starts.expand(len(c), -1))
        for j in range(0, W, 250):
            out[i:i + len(c), j:j + 250] = forward(P, x[:, j:j + 250], False)
    return out


@torch.no_grad()
def truth(data, cidx, starts):
    x, y = data.windows(cidx, starts.expand(len(cidx), -1))
    mu, sd = data.mu[cidx].view(-1, 1, 1), data.sd[cidx].view(-1, 1, 1)
    return x.double() * sd + mu, y.double() * sd + mu


def suff(y, q50, q10, q90, sd):
    """sufficient statistics per (client, horizon); inputs (n,W,H) in kW."""
    e = q50 - y; W = y.shape[1]
    mask = y.abs() > 0.01 * sd.view(-1, 1, 1)
    pin = sum(torch.maximum(t * (y - q), (t - 1) * (y - q)) for t, q in ((.1, q10), (.5, q50), (.9, q90))) / 3
    wink = (q90 - q10) + 10 * (q10 - y).clamp(min=0) + 10 * (y - q90).clamp(min=0)
    cols = [torch.full_like(y[:, 0], W), e.pow(2).sum(1), e.abs().sum(1), y.sum(1), y.pow(2).sum(1), y.abs().sum(1),
            (2 * e.abs() / (y.abs() + q50.abs() + 1e-6)).sum(1), torch.where(mask, e.abs() / y.abs(), 0.).sum(1),
            mask.double().sum(1), ((y >= q10) & (y <= q90)).double().sum(1), (q90 - q10).sum(1), wink.sum(1),
            pin.sum(1), (q50 < 0).double().sum(1), e.sum(1)]
    return torch.stack(cols, -1).cpu().numpy()          # (n, H, len(STAT))


@torch.no_grad()
def evaluate(data, params, stacked=False, calibrate=False, chunk=32):
    """Test statistics for every client on the same EVAL_W evenly spaced windows.
    calibrate=True also returns non-negativity clipping and split-conformal adjustment fitted on validation."""
    te, va = data.starts("test", EVAL_W), data.starts("val", EVAL_W)
    res = {"raw": []}
    if calibrate:
        res.update(nonneg=[], cqr=[]); offsets = []; val_pin = np.zeros(2)
    for i in range(0, data.C, chunk):
        c = torch.arange(i, min(i + chunk, data.C), device=DEV)
        P = {k: v[i:i + chunk] for k, v in params.items()} if stacked else params
        sd = data.sd[c]; mu = data.mu[c]
        kw = lambda p: p.double() * sd.view(-1, 1, 1, 1) + mu.view(-1, 1, 1, 1)
        q = kw(predict(data, P, c, te, stacked)); _, y = truth(data, c, te)
        res["raw"].append(suff(y, q[..., 1], q[..., 0], q[..., 2], sd))
        if calibrate:
            qv = kw(predict(data, P, c, va, stacked)); _, yv = truth(data, c, va)
            for j, z in enumerate((qv, qv.clamp(min=0))):
                e = yv.unsqueeze(-1) - z
                t = torch.tensor([.1, .5, .9], device=DEV, dtype=torch.float64)
                val_pin[j] += float((torch.maximum(t * e, (t - 1) * e).mean((1, 2, 3)) / sd).sum())
            qc = q.clamp(min=0); qv = qv.clamp(min=0)
            res["nonneg"].append(suff(y, qc[..., 1], qc[..., 0], qc[..., 2], sd))
            E = torch.maximum(qv[..., 0] - yv, yv - qv[..., 2])                     # (n,W,H)
            W = E.shape[1]; lvl = min(1.0, math.ceil((W + 1) * 0.8) / W)
            off = torch.quantile(E, lvl, dim=1, interpolation="higher")              # (n,H)
            lo = torch.minimum(qc[..., 0] - off.unsqueeze(1), qc[..., 1]).clamp(min=0)
            hi = torch.maximum(qc[..., 2] + off.unsqueeze(1), qc[..., 1])
            res["cqr"].append(suff(y, qc[..., 1], lo, hi, sd))
    out = {k: np.concatenate(v) for k, v in res.items()}
    if calibrate:
        out["val_pinball_raw_nonneg"] = val_pin / data.C
    return out


# ------------------------------------------------------------------ baselines
def baselines(data, out, seed=42):
    te = data.starts("test", EVAL_W); allc = torch.arange(data.C, device=DEV)
    res = {}
    sd = data.sd
    parts = {k: [] for k in ("snaive24", "snaive168", "ridge")}
    tr = data.starts("train", None)
    for i in range(0, data.C, 16):
        c = allc[i:i + 16]
        xk, y = truth(data, c, te)
        for name, period in (("snaive24", 24), ("snaive168", 168)):
            p = xk[..., LB - period:][..., :H]
            parts[name].append(suff(y, p, p, p, sd[c]))
        x_tr, y_tr = data.windows(c, tr.expand(len(c), -1))
        X = torch.cat([x_tr.double(), torch.ones(len(c), len(tr), 1, device=DEV, dtype=torch.float64)], -1)
        Y = y_tr.double()
        A = X.transpose(1, 2) @ X + torch.eye(LB + 1, device=DEV, dtype=torch.float64)
        Wr = torch.linalg.solve(A.cpu(), (X.transpose(1, 2) @ Y).cpu()).to(DEV)
        x_te, _ = data.windows(c, te.expand(len(c), -1))
        Xt = torch.cat([x_te.double(), torch.ones(len(c), len(te), 1, device=DEV, dtype=torch.float64)], -1)
        p = (Xt @ Wr) * sd[c].view(-1, 1, 1) + data.mu[c].view(-1, 1, 1)
        parts["ridge"].append(suff(y, p, p, p, sd[c]))
    for k, v in parts.items():
        np.savez_compressed(f"{out}/eval_{k}_s{seed}.npz", raw=np.concatenate(v))
    # one gradient-boosted model shared by all clients, on the per-client standardised scale
    import xgboost as xgb
    lags = list(range(LB - 24, LB)) + [LB - 25, LB - 48, LB - 72, LB - 96, LB - 120, LB - 144, 0]

    def feats(x):                                   # x (n, LB) -> (n*H, f)
        base = torch.cat([x[:, lags], x.mean(1, True), x[:, -24:].mean(1, True), x.std(1, keepdim=True)], 1)
        n = len(x)
        h = torch.arange(H, device=DEV).repeat(n)
        same_day = x[:, LB - 24:].reshape(-1)
        same_week = x[:, :H].reshape(-1)
        return torch.cat([base.repeat_interleave(H, 0), h[:, None].float(), same_day[:, None], same_week[:, None]], 1).cpu().numpy()

    def sample(split, m):
        st = data.starts(split, m)
        x, y = data.windows(allc, st.expand(data.C, -1))
        return feats(x.reshape(-1, LB)), y.reshape(-1).cpu().numpy()

    Xtr, ytr = sample("train", 300); Xva, yva = sample("val", 60)
    model = xgb.XGBRegressor(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", device=DEV.split(":")[0], early_stopping_rounds=30, random_state=seed)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    parts = []
    for i in range(0, data.C, 16):
        c = allc[i:i + 16]
        x, _ = data.windows(c, te.expand(len(c), -1))
        p = model.predict(feats(x.reshape(-1, LB)))
        p = torch.tensor(p, device=DEV, dtype=torch.float64).view(len(c), len(te), H) * sd[c].view(-1, 1, 1) + data.mu[c].view(-1, 1, 1)
        _, y = truth(data, c, te)
        parts.append(suff(y, p, p, p, sd[c]))
    np.savez_compressed(f"{out}/eval_xgboost_s{seed}.npz", raw=np.concatenate(parts))
    json.dump(dict(best_iteration=int(model.best_iteration)), open(f"{out}/xgboost_info.json", "w"))


class LSTMForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 64, batch_first=True); self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, H))

    def forward(self, x):
        h, _ = self.lstm(x.unsqueeze(-1)); return self.head(h[:, -1])


def central(data, seed, out, kind="patch", epochs=20, per_client=2500):
    """centralized reference trained on windows pooled across clients."""
    torch.manual_seed(seed)
    model = (PatchTransformer() if kind == "patch" else LSTMForecast()).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    gen = torch.Generator(device=DEV).manual_seed(seed)

    def pool(split, m):
        st = data.starts(split, m)
        cc = torch.arange(data.C, device=DEV).repeat_interleave(len(st))
        return cc, st.repeat(data.C)

    off = torch.arange(LB + H, device=DEV)
    get = lambda cc, ps: data.s[cc[:, None], ps[:, None] + off]
    tc, tp = pool("train", per_client); vc, vp = pool("val", 250)

    def loss_of(w):
        x, y = w[:, :LB], w[:, LB:]
        if kind == "patch":
            return pinball_each(model(x).unsqueeze(0), y.unsqueeze(0)).sum()
        return F.mse_loss(model(x), y)

    best, best_state, hist = 1e9, None, []
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(tc), generator=gen, device=DEV)
        for b in range(0, len(tc), BATCH):
            i = perm[b:b + BATCH]
            opt.zero_grad(set_to_none=True); loss_of(get(tc[i], tp[i])).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            v = float(np.mean([float(loss_of(get(vc[b:b + 2048], vp[b:b + 2048]))) for b in range(0, len(vc), 2048)]))
        hist.append(dict(epoch=ep + 1, val_loss=v))
        if v < best:
            best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
        print(kind, seed, "epoch", ep + 1, "val", round(v, 5), flush=True)
    model.load_state_dict(best_state); model.eval()
    pd.DataFrame(hist).to_csv(f"{out}/history_central_{kind}_s{seed}.csv", index=False)
    if kind == "patch":
        res = evaluate(data, best_state, calibrate=True)
    else:
        te = data.starts("test", EVAL_W); parts = []
        with torch.no_grad():
            for i in range(data.C):
                c = torch.tensor([i], device=DEV)
                x, _ = data.windows(c, te.expand(1, -1)); _, y = truth(data, c, te)
                p = model(x[0]).double().unsqueeze(0) * data.sd[i] + data.mu[i]
                parts.append(suff(y, p, p, p, data.sd[c]))
        res = {"raw": np.concatenate(parts)}
    np.savez_compressed(f"{out}/eval_central_{kind}_s{seed}.npz", **res)
    torch.save({k: v.cpu() for k, v in best_state.items()}, f"{out}/ckpt_central_{kind}_s{seed}.pt")


# ------------------------------------------------------------------ personalization and local-only
def personalize(data, state, seed, out, tag):
    """one fine-tuning epoch (500 windows, lr 0.2 * local lr) from a global model, for every client."""
    gen = torch.Generator(device=DEV).manual_seed(seed + 7)
    parts = []
    for i in range(0, data.C, K):
        c = torch.arange(i, min(i + K, data.C), device=DEV)
        parts.append(local_train(data, state, c, 1, gen, lr=LR * 0.2, windows=500))
    P = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(f"{out}/eval_pers-{tag}_s{seed}.npz", **evaluate(data, P, stacked=True, chunk=K))


def local_only(data, seed, out, epochs=20, every=2):
    """no federation: every client trains its own model; the epoch is chosen on its validation windows."""
    gen = torch.Generator(device=DEV).manual_seed(seed + 9)
    state = init_state(seed); parts = []; chosen_ep = []
    for i in range(0, data.C, K):
        c = torch.arange(i, min(i + K, data.C), device=DEV); M = len(c)
        P = stack(state, M); opt = None
        opt = {"t": 0, "m": {k: torch.zeros_like(v) for k, v in P.items()}, "v": {k: torch.zeros_like(v) for k, v in P.items()}}
        best = torch.full((M,), 1e9, device=DEV); bestP = {k: v.clone() for k, v in P.items()}
        bep = torch.zeros(M, device=DEV)
        st = data.starts("val", 256)
        for ep in range(every, epochs + 1, every):
            P = local_train(data, state, c, every, gen, init=P, opt=opt)
            with torch.no_grad():
                x, y = data.windows(c, st.expand(M, -1))
                v = pinball_each(forward(P, x, False), y)
                better = v < best
                best = torch.where(better, v, best); bep = torch.where(better, torch.full_like(bep, ep), bep)
                for k in bestP:
                    bestP[k][better] = P[k][better]
        parts.append(bestP); chosen_ep += bep.cpu().tolist()
    P = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(f"{out}/eval_local_s{seed}.npz", **evaluate(data, P, stacked=True, chunk=K))
    pd.DataFrame(dict(client=data.clients, best_epoch=chosen_ep)).to_csv(f"{out}/local_epochs_s{seed}.csv", index=False)


# ------------------------------------------------------------------ job list
MAIN = {
    "fedavg": dict(server="fedavg"),
    "fedprox": dict(server="fedavg", mu=0.01),
    "fedadam": dict(),
    "clip": dict(privacy="clip"),
    "central": dict(privacy="central", sigma=1.0),
    "client": dict(privacy="client", sigma=1.0),
    "sel-uniform": dict(privacy="central", sigma=1.0, selector="uniform"),
    "sel-loss": dict(privacy="central", sigma=1.0, selector="loss"),
    "sel-policy": dict(privacy="central", sigma=1.0, selector="policy"),
    "nn-uniform": dict(privacy="clip", selector="uniform"),
    "nn-loss": dict(privacy="clip", selector="loss"),
    "nn-policy": dict(privacy="clip", selector="policy"),
}
SPLITS = {"main": (0.70, 0.85, 1.0), "early1": (0.55, 0.70, 0.85), "early2": (0.40, 0.55, 0.70)}


def job_list():
    jobs = []
    for s in SEEDS:
        for name in MAIN:
            jobs.append(dict(kind="fl", name=name, seed=s))
    for sg in (0.5, 0.8, 1.5, 2.0):
        for s in SEEDS:
            jobs.append(dict(kind="fl", name=f"central{sg}", seed=s, cfg=dict(privacy="central", sigma=sg)))
        for s in SEEDS[:3]:
            jobs.append(dict(kind="fl", name=f"client{sg}", seed=s, cfg=dict(privacy="client", sigma=sg)))
    for split in ("early1", "early2"):
        for s in SEEDS[:3]:
            for name in ("fedadam", "clip", "central", "client", "sel-policy", "sel-uniform"):
                jobs.append(dict(kind="fl", name=name, seed=s, split=split))
    for s in SEEDS[:3]:
        for name in ("fedadam", "central", "client"):
            jobs.append(dict(kind="fl", name=name, seed=s, panel="traineligible"))
    for s in SEEDS[:3]:
        jobs.append(dict(kind="local", seed=s))
        jobs.append(dict(kind="central", model="patch", seed=s))
    jobs.append(dict(kind="central", model="lstm", seed=42))
    jobs.append(dict(kind="baselines", seed=42))
    return jobs


def run_jobs(args, worker, nworkers):
    hourly, panel = load_hourly(args.data, args.smoke)
    cache = {}

    def get(split, which):
        if (split, which) not in cache:
            d = Data(hourly, panel, SPLITS[split])
            if which == "traineligible":
                keep = [c for c, z in zip(panel, d.zero_train) if z <= 0.35]
                d = Data(hourly, keep, SPLITS[split])
            cache[(split, which)] = d
        return cache[(split, which)]

    main = get("main", "full")
    if worker == 0:
        pd.DataFrame(dict(client=panel, train_mean_kw=main.mu_np, train_sd_kw=main.sd_np, train_zero_fraction=main.zero_train,
                          full_mean_kw=hourly[panel].mean().values, full_std_kw=hourly[panel].std().values,
                          full_max_kw=hourly[panel].max().values, full_zero_fraction=(hourly[panel] == 0).mean().values)
                     ).to_csv(f"{args.out}/clients.csv", index=False)
        json.dump(dict(hours=len(hourly), train=main.tr, val=main.va - main.tr, test=main.te - main.va, clients=len(panel),
                       first=str(hourly.index[0]), last=str(hourly.index[-1]),
                       eval_window_starts=main.starts("test", EVAL_W).cpu().tolist(),
                       settings=dict(lr=LR, batch=BATCH, windows=WINDOWS, local_epochs=LOCAL_EPOCHS, rounds=ROUNDS, K=K, clip=CLIP)),
                  open(f"{args.out}/run_info.json", "w"))
    jobs = job_list()
    if args.smoke:
        jobs = [j for j in jobs if j["seed"] == 42 and j.get("split", "main") != "early2"]
    cost = lambda j: {"central": 30, "local": 4, "baselines": 4}.get(j["kind"], 3 if j.get("name", "").startswith(("sel", "nn")) else 2)
    load = [0] * nworkers; mine = []
    for j in jobs:                                   # greedy balance across GPUs
        w = int(np.argmin(load)); load[w] += cost(j)
        if w == worker:
            mine.append(j)
    pers_from = ("fedadam", "central", "client")
    for n, j in enumerate(mine):
        t0 = time.time(); split = j.get("split", "main"); which = j.get("panel", "full")
        data = get(split, which); seed = j["seed"]
        if j["kind"] == "fl":
            cfg = j.get("cfg") or MAIN[j["name"]]
            tag = j["name"] + ("" if split == "main" else f"@{split}") + ("" if which == "full" else f"@{which}")
            state, hist, part = run_fl(data, seed, rounds=3 if args.smoke else ROUNDS, **cfg)
            hist.to_csv(f"{args.out}/history_{tag}_s{seed}.csv", index=False)
            np.save(f"{args.out}/participation_{tag}_s{seed}.npy", part)
            main_run = split == "main" and which == "full"
            res = evaluate(data, state, calibrate=main_run and j["name"] in MAIN)
            np.savez_compressed(f"{args.out}/eval_{tag}_s{seed}.npz", **res)
            if main_run and j["name"] in MAIN:
                torch.save({k: v.cpu() for k, v in state.items()}, f"{args.out}/ckpt_{tag}_s{seed}.pt")
            if main_run and j["name"] in pers_from and seed in SEEDS[:3]:
                personalize(data, state, seed, args.out, j["name"])
        elif j["kind"] == "local":
            local_only(data, seed, args.out, epochs=2 if args.smoke else 20)
        elif j["kind"] == "central":
            central(data, seed, args.out, j["model"], epochs=1 if args.smoke else 20, per_client=200 if args.smoke else 2500)
        else:
            baselines(data, args.out, seed)
        print(f"[w{worker}] {n+1}/{len(mine)} {j} {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None); ap.add_argument("--out", default="results")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--nworkers", type=int, default=None)
    args = ap.parse_args()
    if args.data is None:
        hits = glob.glob("/kaggle/input/**/LD2011_2014.txt", recursive=True)
        args.data = hits[0] if hits else (None if args.smoke else "LD2011_2014.txt")
    os.makedirs(args.out, exist_ok=True)
    if args.smoke:
        global EVAL_W, WINDOWS
        EVAL_W, WINDOWS = 10, 128
        global K
        K = 4
        torch.set_num_threads(2)
    if args.worker is not None:
        return run_jobs(args, args.worker, args.nworkers)
    ng = max(1, torch.cuda.device_count())
    if ng == 1:
        return run_jobs(args, 0, 1)
    procs = []
    for w in range(ng):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(w))
        cmd = [sys.executable, os.path.abspath(__file__), "--data", args.data, "--out", args.out, "--worker", str(w), "--nworkers", str(ng)] + (["--smoke"] if args.smoke else [])
        procs.append(subprocess.Popen(cmd, env=env))
    rc = [p.wait() for p in procs]
    if any(rc):
        sys.exit(f"worker failed: {rc}")
    print("ALL DONE")


if __name__ == "__main__":
    main()
