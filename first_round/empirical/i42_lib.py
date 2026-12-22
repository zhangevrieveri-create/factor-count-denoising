"""I4-2 ( i42_batch1.py, ). : simulation: 「 1 」 . 

 Tweedie: Cov(x|y) = sigma^2 * dD/dy, dD/dy ( ) 1, 
 ( ) tau^2/(tau^2+sigma^2). > 0.5 m_j. 

 : d=50, n=5000 , 500 ( ). 
 : r = Lambda f + eps
 : r = g(f) + eps, g tanh 
 k in {1,3,5}, tau in {0.1, 0.3}( )
 : 
 (a) (EDM MLP, sigma), autograd 
 (b) ( ; PCA)
 (c) PCA + Bai-Ng IC_p2
 (a) (FLIPD )
 : m_bar 95% , ; ."""
import json, sys, time, math
import numpy as np
import torch, torch.nn as nn

QUICK = False
D, N, NEVAL = 50, 5000, 500
SIGS = [0.2, 0.35, 0.6, 1.0]  # = tau^2/(tau^2+sigma^2), sigma tau
STEPS = 300 if QUICK else 6000

def make_data(kind, k, tau, n, rng, params=None):
    if params is None:
        if kind == "linear":
            params = dict(L=rng.standard_normal((D, k)))
        else:
            params = dict(W1=rng.standard_normal((64, k)) * 1.5, b1=rng.standard_normal(64) * 0.5,
                          W2=rng.standard_normal((D, 64)) / 8)
    f = rng.standard_normal((n, k))
    if kind == "linear":
        s = f @ params["L"].T
    else:
        s = np.tanh(f @ params["W1"].T + params["b1"]) @ params["W2"].T
    return s, params

class Den(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 16, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
        self.register_buffer("fr", torch.randn(8) * 2)
    def emb(self, sig):
        a = torch.log(sig)[:, None] * self.fr[None, :]
        return torch.cat([torch.sin(a), torch.cos(a)], 1)
    def forward(self, y, sig):  # EDM , sigma_data = 1
        cs = 1 / (sig**2 + 1); co = sig / torch.sqrt(sig**2 + 1); ci = 1 / torch.sqrt(sig**2 + 1)
        Fo = self.net(torch.cat([y * ci[:, None], self.emb(sig)], 1))
        return cs[:, None] * y + co[:, None] * Fo

def train(x, seed):
    torch.manual_seed(seed)
    X = torch.tensor(x, dtype=torch.float32)
    m = Den(X.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for it in range(STEPS):
        idx = torch.randint(0, X.shape[0], (512,))
        x0 = X[idx]
        sig = torch.exp(torch.empty(512).uniform_(math.log(0.02), math.log(3.0)))
        y = x0 + sig[:, None] * torch.randn_like(x0)
        w = (sig**2 + 1) / sig**2
        loss = (w[:, None] * (m(y, sig) - x0) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m, float(loss.detach())

def jac_eigs_learned(m, y, s):
    Y = torch.tensor(y, dtype=torch.float32)
    f = lambda yy: m(yy[None, :], torch.tensor([s]))[0]
    J = torch.vmap(torch.func.jacrev(f))(Y).detach().numpy()
    J = 0.5 * (J + J.transpose(0, 2, 1))
    return np.linalg.eigvalsh(J)

def jac_eigs_empirical(x, y, s):
    out = []
    for yy in y:
        lw = -0.5 * ((x - yy) ** 2).sum(1) / s**2
        w = np.exp(lw - lw.max()); w /= w.sum()
        mu = w @ x
        C = (x - mu).T @ (w[:, None] * (x - mu)) / s**2
        out.append(np.linalg.eigvalsh(C))
    return np.array(out)

def bai_ng(x, kmax=10):
    Nn, T = x.shape[1], x.shape[0]
    xc = x - x.mean(0)
    ev = np.linalg.eigvalsh(xc.T @ xc / T)[::-1]
    V = [ev[k:].sum() / Nn for k in range(kmax + 1)]
    ic = [math.log(V[k]) + k * (Nn + T) / (Nn * T) * math.log(min(Nn, T)) for k in range(kmax + 1)]
    return int(np.argmin(ic))

def ci_mean(cnt, rng, B=2000):
    bs = rng.choice(cnt, size=(B, len(cnt))).mean(1)
    return [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]

