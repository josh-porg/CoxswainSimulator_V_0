"""A modern Hopfield network as a fog nowcaster: the forecast is read out of a memory of past hours.

Why (user, 2026-12-10): try modern Hopfield networks for the nowcast, on the airports' record and on the street cameras.

What it is. A modern (continuous, dense) Hopfield network [Ramsauer et al. 2021, "Hopfield networks is all you need",
ICLR] stores patterns x_1..x_M and, given a state xi, moves it by
    xi_new = X softmax(beta X^T xi)
which lowers the energy E = -(1/beta) log sum_m exp(beta x_m . xi) + xi . xi / 2 and reaches a stored pattern (or a mix
of a few similar ones) in one step. It can hold exponentially many patterns in the dimension, where the classical
binary network holds ~0.14 d. Stored as pairs (key, value), the same step is a look-up: the value returned for a
query is sum_m softmax(beta k_m . q)_m v_m. That is attention; what makes it a memory is that the stored patterns are
the data themselves, not weights.
For a nowcast this is analog forecasting [Lorenz 1969; the analog ensemble of Delle Monache et al. 2013] made
trainable: the memory holds past hours (key = the state of a place and its neighbours that hour, value = whether fog
followed within 1, 2, 3 h); the query is the present hour; the answer is the fog rate among the past hours most like
it. The encoder that turns readings into keys is trained so that "alike" means "followed by the same thing"
(as Hopular does for tabular data [Schaefl et al. 2022]).
What it offers that trees and a transformer over the nodes do not: new nights can be ADDED TO THE MEMORY WITHOUT
REFITTING, which is the situation of a camera network whose record grows daily. In principle each forecast can also
name the past hours it rests on (`neighbours`); as fitted on the airports the look-up is spread over hundreds of stored
hours, the largest single weight under 1%, so it does not point to a handful of analogs.
Result on the airports (fog_hopfield.py, 2026-12-10): it equals the other neural models and sits just under the
boosted trees; with nothing learned (raw patterns) it is far worse; adding years to a memory that already holds six
changes nothing. With keys learned on a long record, four weeks of memory give the full score. At a place it never saw
(none of its hours in fit or memory) it is worse than the trees and over-confident: the memory should hold the place's
own hours, or the output be calibrated locally.

Model. Standardised readings (missing -> 0 with a flag) -> trunk (2 layers) -> query and key projections, split into
`heads` heads, each of unit length. Per head h: weights softmax_m(beta_h q.k_m + log w_m), retrieved rate r_h = sum of
weights x labels. Output logit = sum_h a_h logit(r_h) + b (mode "hop"), plus a linear read-out of the trunk ("hop+mlp");
"mlp" is the trunk and read-out with no memory (what the memory adds is the difference).
Memory. Fog follows few hours, so the memory is stratified: every stored hour that fog followed and a sample of the
rest, each weighted back by log w (the inverse of its sampling rate), which makes the look-up an unbiased estimate of
the look-up over everything.
Training. Each step draws a batch of queries and a fresh stratified memory from the fitting period. Memories within
`gap` hours of a query are hidden from it: the hour before, or the same night at a neighbour, would give the answer
away, and no such memory exists when a real forecast is made. Early stopping on the tuning period's Brier score.
"""
import math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import resources as R  # noqa: E402


def raw_lookup(Xq, Xm, Ym, logw, mu, sd, betas, chunk=None):
    """The network with nothing learned: stored patterns are the standardised readings themselves.
    Returns {beta: retrieved rates [Nq, L]}; weights softmax(-beta * mean squared difference + log w)."""
    import torch
    z = lambda X: torch.from_numpy(np.nan_to_num(np.clip((X - mu) / sd, -6, 6)).astype(np.float32))      # noqa: E731
    M = z(Xm); Y = torch.from_numpy(Ym.astype(np.float32)); lw = torch.from_numpy(logw.astype(np.float32)); m2 = (M * M).sum(1)
    out = {b: np.zeros((len(Xq), Ym.shape[1]), np.float32) for b in betas}
    chunk = chunk or R.rows(len(Xm) * 4 * 4, 32, 1024)                                                   # rows x memory, a few copies: sized to the memory free now
    for n, i in enumerate(range(0, len(Xq), chunk)):
        if n % 40 == 0:
            R.guard()
        q = z(Xq[i:i + chunk]); d2 = ((q * q).sum(1)[:, None] + m2[None] - 2 * q @ M.T) / M.shape[1]
        for b in betas:
            out[b][i:i + chunk] = (torch.softmax(-b * d2 + lw[None], 1) @ Y).numpy()
    return out


class HopfieldNowcast:
    def __init__(self, mode="hop", d=64, heads=4, hidden=128, mem_batch=8192, batch=512, epochs=6, lr=2e-3, gap=36, mem_neg=40000, beta0=12.0, seed=0, log=print):
        assert mode in ("hop", "hop+mlp", "mlp")
        self.mode, self.d, self.heads, self.hidden, self.mem_batch, self.batch, self.epochs, self.lr = mode, d, heads, hidden, mem_batch, batch, epochs, lr
        self.gap, self.mem_neg, self.beta0, self.seed, self.log = gap, mem_neg, beta0, seed, log

    # ---- data
    def _prep(self, X):
        import torch
        z = np.clip((X - self.mu) / self.sd, -6, 6)
        return torch.from_numpy(np.concatenate([np.nan_to_num(z), np.isnan(z)], 1).astype(np.float32))

    def _net(self, F, L):
        import torch
        from torch import nn
        mode, heads, d, hidden, beta0 = self.mode, self.heads, self.d, self.hidden, self.beta0

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.trunk = nn.Sequential(nn.Linear(2 * F, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
                s.q = nn.Linear(hidden, d); s.k = nn.Linear(hidden, d)
                s.logbeta = nn.Parameter(torch.full((heads,), math.log(beta0)))
                s.a = nn.Parameter(torch.full((heads, L), 1.0 / heads)); s.b = nn.Parameter(torch.zeros(L))
                s.res = nn.Linear(hidden, L) if mode != "hop" else None

            def keys(s, x):
                return nn.functional.normalize(s.k(s.trunk(x)).view(len(x), heads, -1), dim=2)

            def forward(s, x, K=None, Y=None, logw=None, mask=None, want=False):
                h = s.trunk(x); out = 0.0; extra = None
                if mode != "mlp":
                    q = nn.functional.normalize(s.q(h).view(len(x), heads, -1), dim=2)
                    att = torch.einsum("bhd,mhd->bhm", q, K) * torch.exp(s.logbeta)[None, :, None] + logw[None, None, :]
                    if mask is not None:
                        att = att.masked_fill(mask[:, None, :], -1e9)
                    p = torch.softmax(att, -1); r = torch.einsum("bhm,ml->bhl", p, Y).clamp(1e-4, 1 - 1e-4)
                    out = (s.a[None] * torch.logit(r)).sum(1) + s.b
                    if want:
                        ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)                       # log of the effective number of memories used
                        extra = torch.cat([r.reshape(len(x), -1), ent], 1)
                if s.res is not None:
                    out = out + s.res(h)
                return (out, extra) if want else out
        return Net()

    def _strat(self, Y, n_pos, n_neg, rng, idx=None):
        """Stratified draw: indices and log weights (inverse sampling rate). n_pos None = every fog-followed hour."""
        idx = np.arange(len(Y)) if idx is None else idx
        pos = idx[Y[idx, -1] == 1]; neg = idx[Y[idx, -1] != 1]
        mp = pos if n_pos is None or n_pos >= len(pos) else rng.choice(pos, n_pos, replace=False)
        mn = neg if n_neg >= len(neg) else rng.choice(neg, n_neg, replace=False)
        lw = np.r_[np.full(len(mp), math.log(len(pos) / max(len(mp), 1))), np.full(len(mn), math.log(len(neg) / max(len(mn), 1)))]
        return np.r_[mp, mn], lw.astype(np.float32)

    # ---- fit
    def fit(self, X, Y, t, Xv, Yv, tv=None):
        """X [N, F] readings (NaN = missing), Y [N, L] 0/1 (last column = longest lead, used to stratify), t hours [N]."""
        import torch
        from torch import nn
        torch.manual_seed(self.seed); R.apply_threads(); rng = np.random.default_rng(self.seed)
        self.mu = np.nanmean(X[::5], 0); self.sd = np.nanstd(X[::5], 0) + 1e-6; self.L = Y.shape[1]
        self.net = self._net(X.shape[1], self.L); opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4); lossf = nn.BCEWithLogitsLoss()
        N = len(X); steps = self.epochs * math.ceil(N / self.batch); sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps, pct_start=0.1)
        Yt = torch.from_numpy(Y.astype(np.float32)); tt = torch.from_numpy(np.asarray(t, np.int64)); best, state = 1e9, None
        for ep in range(self.epochs):
            self.net.train(); perm = rng.permutation(N); tot = 0.0; nb = 0; R.guard(); R.apply_threads()
            for b0 in range(0, N, self.batch):
                qi = np.sort(perm[b0:b0 + self.batch]); opt.zero_grad()
                if self.mode == "mlp":
                    out = self.net(self._prep(X[qi]))
                else:
                    mi, lw = self._strat(Y, self.mem_batch // 4, self.mem_batch - self.mem_batch // 4, rng); o = np.argsort(mi); mi, lw = mi[o], lw[o]
                    K = self.net.keys(self._prep(X[mi])); mask = (tt[qi][:, None] - tt[mi][None, :]).abs() < self.gap
                    out = self.net(self._prep(X[qi]), K, Yt[mi], torch.from_numpy(lw), mask)
                loss = lossf(out, Yt[qi]); loss.backward(); opt.step(); sched.step(); tot += loss.item(); nb += 1
            self.set_memory(X, Y, t); pv = self.predict(Xv[::3]); bv = float(np.mean((pv - Yv[::3]) ** 2))            # every third tuning hour: enough to choose the epoch
            self.log("    %s epoch %d: loss %.4f, tuning Brier %.5f%s" % (self.mode, ep + 1, tot / nb, bv, "" if self.mode == "mlp" else ", beta " + " ".join("%.1f" % b for b in np.exp(self.net.logbeta.detach().numpy()))))
            if bv < best:
                best, state = bv, {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(state); self.set_memory(X, Y, t)
        return self

    # ---- memory and look-up
    def set_memory(self, X, Y, t):
        """Store hours (no refit): every fog-followed hour and mem_neg of the rest."""
        import torch
        if self.mode == "mlp":
            return self
        self.net.eval(); mi, lw = self._strat(np.asarray(Y), None, self.mem_neg, np.random.default_rng(self.seed + 1))
        with torch.no_grad():
            self.K = torch.cat([self.net.keys(self._prep(X[mi[i:i + 20000]])) for i in range(0, len(mi), 20000)])
        self.Ym = torch.from_numpy(np.asarray(Y)[mi].astype(np.float32)); self.lw = torch.from_numpy(lw); self.tm = torch.from_numpy(np.asarray(t, np.int64)[mi]); self.mem_index = mi
        return self

    def predict(self, X, t=None, features=False, chunk=None):
        """Probabilities [N, L]. t given: memories within `gap` hours of each query are hidden (use for hours that may be in the memory).
        features: also the look-up itself per head (retrieved rates, log effective number of memories)."""
        import torch
        self.net.eval(); out = np.zeros((len(X), self.L), np.float32); feats = []
        if chunk is None:                                                    # rows x heads x memory floats, about five copies alive at once
            chunk = 4096 if self.mode == "mlp" else R.rows(self.heads * len(self.lw) * 4 * 5, 16, 1024)
        with torch.no_grad():
            for n, i in enumerate(range(0, len(X), chunk)):
                if n % 40 == 39:
                    R.guard()
                x = self._prep(X[i:i + chunk])
                if self.mode == "mlp":
                    out[i:i + chunk] = torch.sigmoid(self.net(x)).numpy(); continue
                mask = None if t is None else (torch.from_numpy(np.asarray(t[i:i + chunk], np.int64))[:, None] - self.tm[None, :]).abs() < self.gap
                if features:
                    o, e = self.net(x, self.K, self.Ym, self.lw, mask, want=True); feats.append(e.numpy())
                else:
                    o = self.net(x, self.K, self.Ym, self.lw, mask)
                out[i:i + chunk] = torch.sigmoid(o).numpy()
        return (out, np.concatenate(feats) if feats else None) if features else out

    def neighbours(self, x, n=5):
        """For one query row: the memory entries it leans on most (index into the stored set's source rows, weight), head-averaged."""
        import torch
        self.net.eval()
        with torch.no_grad():
            h = self.net.trunk(self._prep(x[None])); q = torch.nn.functional.normalize(self.net.q(h).view(1, self.heads, -1), dim=2)
            p = torch.softmax(torch.einsum("bhd,mhd->bhm", q, self.K) * torch.exp(self.net.logbeta)[None, :, None] + self.lw[None, None, :], -1).mean(1)[0]
        w, i = torch.topk(p, n)
        return [(int(self.mem_index[j]), float(v)) for j, v in zip(i, w)]
