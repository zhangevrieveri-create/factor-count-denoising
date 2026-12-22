"""I4-2 empirical ( ): k_F . 

 emp_i42_boot.py ( , ): 
- : k_F = max(G2 G2 < 25 G1, ER). 
 G2 = sigma ∈ geomspace(0.1, 2, 14)[:4] ; G1 = geomspace(0.25, 2, 12)[:4]; ER = (kmax = 10), 
 ER . G2 ≥ 25 「 」( ), G1, . 
- 25 100 B = 40, ; sigma . 
- , ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time
import numpy as np, torch
from collections import Counter
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 3)
OUT, DIR, WHICH = sys.argv[1], sys.argv[2], sys.argv[3]; Bn = 40
import importlib.util
spec = importlib.util.spec_from_file_location("b1", _os.path.join(_HERE, "i42_lib.py")); b1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b1)
src = open(_os.path.join(_HERE, "emp_i42.py")).read()
ns = {"np": np}; exec(src[src.index("def read_first_block"):src.index("ff = {}")], ns); read_first_block = ns["read_first_block"]
def er(x, kmax=10):
    ev = np.linalg.eigvalsh(np.cov(x.T))[::-1]; return int(np.argmax(ev[:kmax] / ev[1:kmax + 1]) + 1)
S2 = np.geomspace(0.1, 2.0, 14)[:4]; S1 = np.geomspace(0.25, 2.0, 12)[:4]
ff = {}
for line in open(f"{DIR}/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = float(p[4])
fn = {"25port": "25_Portfolios_5x5_Daily.csv", "100port": "100_Portfolios_10x10_Daily_VW.csv"}[WHICH]
A = read_first_block(f"{DIR}/{fn}"); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]
R = A[:, 1:]; R = R[:, ~(R <= -99).any(0)]
rf = np.array([ff[int(dd)] for dd in A[:, 0]])
X = R - rf[:, None]; X = (X - X.mean(0)) / X.std(0); n, d = X.shape
rng = np.random.default_rng(20261220 + (1 if WHICH == "100port" else 0))
ev = np.sort(rng.permutation(n)[:300]); tr = np.setdiff1d(np.arange(n), ev); Xtr, Xev = X[tr], X[ev]
NZ2 = [rng.standard_normal(Xev.shape) for _ in S2]; NZ1 = [rng.standard_normal(Xev.shape) for _ in S1]
def gap(m, sigs, nz):
    gs = []
    for s, z in zip(sigs, nz):
        E = np.sort(b1.jac_eigs_learned(m, Xev + s * z, float(s)), 1)[:, ::-1]; med = np.median(E, 0)
        gs.append(int(np.argmax(med[:-1] - med[1:]) + 1))
    return Counter(gs).most_common(1)[0][0], gs
def est(xtrain, seed):
    m, loss = b1.train(xtrain, seed); g2, gs2 = gap(m, S2, NZ2); g1, gs1 = gap(m, S1, NZ1); e = er(xtrain)
    return dict(G2=int(g2), G1=int(g1), ER=int(e), FUSE=int(max(g2 if g2 < 25 else g1, e)), gaps2=gs2, gaps1=gs1, loss=float(loss))
b1.STEPS = 6000
res = dict(which=WHICH, n=int(n), d=int(d), B=Bn, block=20, boots=[]); t0 = time.time()
res["original"] = est(Xtr, 9000); print(f"{WHICH} : {res['original']}", flush=True)
L = 20; nb = int(np.ceil(len(Xtr) / L))
for bi in range(Bn):
    starts = rng.integers(0, len(Xtr) - L, nb); idx = np.concatenate([np.arange(s, s + L) for s in starts])[: len(Xtr)]
    r_ = est(Xtr[idx], 9100 + bi); res["boots"].append(r_)
    print(f"  boot{bi}: G2={r_['G2']} G1={r_['G1']} ER={r_['ER']} FUSE={r_['FUSE']} loss={r_['loss']:.3f} t={time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/emp_i42_boot_fuse_{WHICH}.json", "w"), ensure_ascii=False, indent=1)
summ = {}
for key in ["G2", "ER", "FUSE"]:
    ks = [b[key] for b in res["boots"]]; c = Counter(ks); order = sorted(c.items(), key=lambda kv: -kv[1]); cs, cum = [], 0
    for k, v in order:
        cs.append(k); cum += v
        if cum >= 0.95 * len(ks): break
    summ[key] = dict(freq={int(k): v / len(ks) for k, v in c.items()}, conf_set_95=sorted(int(k) for k in cs))
res["summary"] = summ; print("SUMMARY", summ, flush=True)
json.dump(res, open(f"{OUT}/emp_i42_boot_fuse_{WHICH}.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
