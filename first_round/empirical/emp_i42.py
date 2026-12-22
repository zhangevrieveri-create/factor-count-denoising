"""I4-2 empirical: 25 100 × , ( ) . 

 : 25_Portfolios_5x5_Daily.csv, 100_Portfolios_10x10_Daily( ; zip , 
 ), F-F_Research_Data_Factors_daily.csv( RF ). 
 : 2006-11-01 2026-10-30. RF . 100 (-99.99) . 
 : 
 ( simulation, EDM MLP), 300 ; . 
 sigma = 0.1 2.0 14 , : 
 - : 4 sigma 
 - sigma (> 0.5) 
 : Bai-Ng IC_p2, 10 . 
 : 「 k」, , ( ), Fama-French ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time, math
import numpy as np, torch
from collections import Counter
torch.set_num_threads(3)
OUT, DIR = sys.argv[1], sys.argv[2]
import importlib.util
spec = importlib.util.spec_from_file_location("b1", _os.path.join(_HERE, "i42_lib.py")); b1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b1)
SIGS = np.geomspace(0.1, 2.0, 14)

def read_first_block(path):
    rows, started = [], False
    for line in open(path):
        p = [s.strip() for s in line.strip().split(",")]
        if p and p[0].isdigit() and len(p[0]) == 8:
            started = True; rows.append([int(p[0])] + [float(v) for v in p[1:] if v != ""])
        elif started:
            break   # ( )
    return np.array(rows)

ff = {}
for line in open(f"{DIR}/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = float(p[4])

res = {}
rng = np.random.default_rng(777)
t0 = time.time()
for name, fn in [("25port", "25_Portfolios_5x5_Daily.csv"), ("100port", "100_Portfolios_10x10_Daily_VW.csv")]:
    A = read_first_block(f"{DIR}/{fn}")
    A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]
    R = A[:, 1:]
    keep = ~(R <= -99).any(0)
    R = R[:, keep]
    rf = np.array([ff[int(dd)] for dd in A[:, 0]])
    X = (R - rf[:, None]); X = (X - X.mean(0)) / X.std(0)
    n, d = X.shape
    idx = rng.permutation(n); ev, tr = idx[:300], idx[300:]
    ev_pca = np.linalg.eigvalsh(np.cov(X[tr].T))[::-1]
    row = dict(n=int(n), d=int(d), dropped_cols=int((~keep).sum()), bai_ng=b1.bai_ng(X[tr], kmax=15),
               pca_share_top10=(ev_pca[:10] / ev_pca.sum()).round(4).tolist(), seeds={})
    print(f"{name}: n={n} d={d} ={int((~keep).sum())} Bai-Ng={row['bai_ng']} 5 ={row['pca_share_top10'][:5]}", flush=True)
    for seed in (0, 1):
        b1.STEPS = 8000
        m, loss = b1.train(X[tr], 500 + seed)
        meds, gaps, cnts = [], [], []
        for s in SIGS:
            y = X[ev] + s * rng.standard_normal((len(ev), d))
            E = np.sort(b1.jac_eigs_learned(m, y, float(s)), 1)[:, ::-1]
            med = np.median(E, 0); meds.append(med[:10].round(3).tolist())
            gaps.append(int(np.argmax(med[:-1] - med[1:]) + 1))
            cnts.append(float(np.median((E > 0.5).sum(1))))
        pre = Counter(gaps[:4]).most_common(1)[0][0]
        row["seeds"][seed] = dict(loss=loss, prereg_gap_rule=int(pre), gap_by_sigma=gaps, median_count_by_sigma=cnts,
                                  median_spectrum_top10=meds)
        print(f" {seed}: k_hat={pre} sigma ={gaps} ={cnts} t={time.time()-t0:.0f}s", flush=True)
        print(f" sigma 10 = {meds[0]}", flush=True)
    res[name] = row
    json.dump(res, open(f"{OUT}/emp_i42.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
