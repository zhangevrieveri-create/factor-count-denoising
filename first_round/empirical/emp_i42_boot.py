"""I4-2 : ＋ , 「 k 」 . 

 ( ): 
- emp_i42.py(2006-11-01 2026-10-30, RF, ). 
- 300 ; ( 20 , ), 
 (6000 ), 4 sigma , k_hat. 
- : k_hat ; 95% = 95% k; 
 「 3 」 ; 3 ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time
import numpy as np, torch
from collections import Counter
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 3)
OUT, DIR, WHICH = sys.argv[1], sys.argv[2], sys.argv[3]
Bn = {"25port": 40, "100port": 20}[WHICH]
import importlib.util
spec = importlib.util.spec_from_file_location("b1", _os.path.join(_HERE, "i42_lib.py")); b1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b1)
src = open(_os.path.join(_HERE, "emp_i42.py")).read()
ns = {"np": np}; exec(src[src.index("def read_first_block"):src.index("ff = {}")], ns); read_first_block = ns["read_first_block"]
SIGS = np.geomspace(0.1, 2.0, 14)[:4]
ff = {}
for line in open(f"{DIR}/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = float(p[4])
fn = {"25port": "25_Portfolios_5x5_Daily.csv", "100port": "100_Portfolios_10x10_Daily_VW.csv"}[WHICH]
A = read_first_block(f"{DIR}/{fn}"); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]
R = A[:, 1:]; R = R[:, ~(R <= -99).any(0)]
rf = np.array([ff[int(dd)] for dd in A[:, 0]])
X = R - rf[:, None]; X = (X - X.mean(0)) / X.std(0)
n, d = X.shape
rng = np.random.default_rng(31415)
ev = np.sort(rng.permutation(n)[:300]); tr = np.setdiff1d(np.arange(n), ev)
Xtr, Xev = X[tr], X[ev]
noise = [rng.standard_normal(Xev.shape) for _ in SIGS]   # ,

def khat(m):
    gaps, g3ratio = [], []
    for s, z in zip(SIGS, noise):
        E = np.sort(b1.jac_eigs_learned(m, Xev + s * z, float(s)), 1)[:, ::-1]
        med = np.median(E, 0); g = med[:-1] - med[1:]
        gaps.append(int(np.argmax(g) + 1)); g3ratio.append(float(g[2] / np.max(np.delete(g, 2))))
    return Counter(gaps).most_common(1)[0][0], gaps, g3ratio

b1.STEPS = 6000
res = dict(which=WHICH, n=int(n), d=int(d), B=Bn, block=20, boots=[])
t0 = time.time()
m0, _ = b1.train(Xtr, 7000); k0, g0, r0 = khat(m0)
res["original"] = dict(k_hat=int(k0), gaps=g0, g3_ratio=r0)
print(f"{WHICH} : k_hat={k0} ={g0} 3 / ={np.round(r0,2).tolist()}", flush=True)
L = 20; nb = int(np.ceil(len(Xtr) / L))
for bi in range(Bn):
    starts = rng.integers(0, len(Xtr) - L, nb)
    idx = np.concatenate([np.arange(s, s + L) for s in starts])[: len(Xtr)]
    m, _ = b1.train(Xtr[idx], 7100 + bi)
    k, g, rr = khat(m)
    res["boots"].append(dict(k_hat=int(k), gaps=g, g3_ratio=rr))
    print(f"  boot{bi}: k_hat={k} ={g} ={np.round(rr,2).tolist()} t={time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/emp_i42_boot_{WHICH}.json", "w"), ensure_ascii=False, indent=1)
ks = [b["k_hat"] for b in res["boots"]]; c = Counter(ks)
order = sorted(c.items(), key=lambda kv: -kv[1]); cs, cum = [], 0
for k, v in order:
    cs.append(k); cum += v
    if cum >= 0.95 * len(ks): break
ratios = np.array([np.mean(b["g3_ratio"]) for b in res["boots"]])
res["summary"] = dict(freq={int(k): v / len(ks) for k, v in c.items()}, conf_set_95=sorted(int(k) for k in cs),
                      g3_ratio_q05_q50_q95=np.quantile(ratios, [.05, .5, .95]).round(3).tolist(),
                      share_ratio_gt1=float((ratios > 1).mean()))
print("SUMMARY", res["summary"], flush=True)
json.dump(res, open(f"{OUT}/emp_i42_boot_{WHICH}.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
