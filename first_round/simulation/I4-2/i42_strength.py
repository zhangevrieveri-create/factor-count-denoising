"""I4-2 simulation : ( dominant ), . 
 : simulation (ER) , 25, 100 empirical ER 1; dominant . 
 ( )= (1, 0.3, 0.2, 0.15, 0.1, ...) k ; simulation, k = 3, 5, tau = 0.1, 0.3, n = 5000. 
 : 
 40 . 

 ( ): / × k ∈ {1, 2, 3, 5, 7} × tau ∈ {0.1, 0.3} × n ∈ {2000, 5000}, d = 50, 
 R = 4 ( , ), 300 . 
 ( , ): 
 G1 , sigma = 0.25, 0.30, 0.36, 0.44( 4 )
 G2 , sigma = 0.10, 0.13, 0.16, 0.20(empirical 4 )
 sigma , , 4 sigma . 
 : G1 >= 25, ( ). 
 : 
 BN Bai-Ng IC_p2( 10)
 ER ( k k+1 , 10)
 P90 90% 
 LB (k = 20, , )
 TN ( )"""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time, math
import numpy as np, torch
from collections import Counter
torch.set_num_threads(2)
OUT = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 4
import importlib.util
spec = importlib.util.spec_from_file_location("b1", _os.path.join(_HERE, "i42_lib.py")); b1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b1)
b1.STEPS = 6000
S1 = list(np.geomspace(0.25, 2.0, 12)[:4]); S2 = list(np.geomspace(0.1, 2.0, 14)[:4])

def gap_mode(m, xev, sigs, rng):
    gs = []
    for s in sigs:
        E = np.sort(b1.jac_eigs_learned(m, xev + s * rng.standard_normal(xev.shape), float(s)), 1)[:, ::-1]
        med = np.median(E, 0); gs.append(int(np.argmax(med[:-1] - med[1:]) + 1))
    return Counter(gs).most_common(1)[0][0], gs

def er(x, kmax=10):
    ev = np.linalg.eigvalsh(np.cov(x.T))[::-1]
    return int(np.argmax(ev[:kmax] / ev[1:kmax + 1]) + 1)

def p90(x):
    ev = np.linalg.eigvalsh(np.cov(x.T))[::-1]; return int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1)

def knn_dists(x, k, m=1500, rng=None):
    idx = rng.choice(len(x), min(m, len(x)), replace=False)
    q = x[idx]; d2 = (q**2).sum(1)[:, None] + (x**2).sum(1)[None, :] - 2 * q @ x.T
    d2[np.arange(len(idx)), idx] = np.inf
    return np.sqrt(np.maximum(np.sort(d2, 1)[:, :k], 1e-12))

def lb_mle(x, rng, k=20):
    D = knn_dists(x, k, rng=rng)
    inv = (np.log(D[:, -1:] / D[:, :-1])).sum(1) / (k - 1)   # 1/m_hat
    return int(round(1 / inv.mean()))

def twonn(x, rng):
    D = knn_dists(x, 2, rng=rng); mu = D[:, 1] / D[:, 0]
    return int(round(len(mu) / np.log(mu).sum()))

rng = np.random.default_rng(20261221)
cells = [(kind, k, tau, n) for kind in ["linear", "nonlinear"] for k in [3, 5] for tau in [0.1, 0.3] for n in [5000]]
STR = np.array([1, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06])
_orig_make = b1.make_data
def make_data_str(kind, k, tau, n, rng, params=None):
    if params is None:
        _, params = _orig_make(kind, k, tau, 10, rng)
        if kind == "linear": params["L"] = params["L"] * STR[:k]
        else: params["W1"] = params["W1"] * STR[:k]
    return _orig_make(kind, k, tau, n, rng, params)
b1.make_data = make_data_str
res = []; t0 = time.time()
for kind, k, tau, n in cells:
    reps = []
    for r in range(R):
        s_tr, P = b1.make_data(kind, k, tau, n, rng); s_ev, _ = b1.make_data(kind, k, tau, 300, rng, P)
        sc = s_tr.std(); x = s_tr / sc + tau * rng.standard_normal(s_tr.shape); xe = s_ev / sc + tau * rng.standard_normal(s_ev.shape)
        retrain = 0
        m, _ = b1.train(x, 10000 + 100 * r + k)
        g1, g1s = gap_mode(m, xe, S1, rng)
        if g1 >= 25:
            retrain = 1; m, _ = b1.train(x, 20000 + 100 * r + k); g1, g1s = gap_mode(m, xe, S1, rng)
        g2, g2s = gap_mode(m, xe, S2, rng)
        rec = dict(G1=g1, G2=g2, G1_by_sigma=g1s, G2_by_sigma=g2s, BN=b1.bai_ng(x), ER=er(x), P90=p90(x),
                   LB=lb_mle(x, rng), TN=twonn(x, rng), retrain=retrain)
        reps.append(rec)
    acc = {mth: sum(rr[mth] == k for rr in reps) / R for mth in ["G1", "G2", "BN", "ER", "P90", "LB", "TN"]}
    mae = {mth: float(np.mean([abs(rr[mth] - k) for rr in reps])) for mth in acc}
    res.append(dict(kind=kind, k=k, tau=tau, n=n, R=R, acc=acc, mae=mae, reps=reps))
    print(f"{kind:9s} k={k} tau={tau} n={n}: " + " ".join(f"{mth}={acc[mth]:.2f}" for mth in acc) +
          " | " + " ".join(f"{mth}:{[rr[mth] for rr in reps]}" for mth in ["G1", "G2", "BN", "ER", "LB", "TN"]) + f" t={time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/i42_strength.json", "w"), ensure_ascii=False)
print("ALL DONE", flush=True)
