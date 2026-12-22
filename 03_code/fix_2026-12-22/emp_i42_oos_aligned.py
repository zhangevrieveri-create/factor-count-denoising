# 2026-12-22 . : first_round/empirical/emp_i42_oos.py( , ).
# , ( diff ):
# 1. 45 : W W , .
# : linear ; 15 W_k'x_t ,
# , , , .
# ( , , . )
# 2. 18 emp_i42.py .
# : python emp_i42_oos_aligned.py < > <data > <emp_i42.py >
"""I4-2 empirical : , 1 7 ( 5.4 ), Fama-French . 

 : 
- : 2006-11-01 2026-10-30 ( RF), 25 100 ( ), ( ). 
- : 5 (1260 ) , k W_k; 1 (252 ) , 
 f_t = W_k' x_t( ). , . 
- ( ): 
 1. R²: 1 − Σ‖x_t − W_k W_k' x_t‖² / Σ‖x_t − x̄‖²(x̄ ; ). 
 2. : , x_it = a_i + b_i' f_t + e_it, 
 a_i (RMS α, %/ ), α, GRS p . 
 3. ( ), . 
- FF3(Mkt-RF, SMB, HML) ( )."""
import json, sys
import numpy as np
from scipy import stats
OUT, DIR = sys.argv[1], sys.argv[2]
src = open(sys.argv[3]).read(); ns = {"np": np}
exec(src[src.index("def read_first_block"):src.index("ff = {}")], ns); read_first_block = ns["read_first_block"]
ff = {}
for line in open(f"{DIR}/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = [float(v) for v in p[1:]]
def grs(alpha, resid, F):
    T, N = resid.shape; K = F.shape[1]; Sig = resid.T @ resid / (T - K - 1)
    mu = F.mean(0); Om = np.cov(F.T, ddof=1).reshape(K, K)
    stat = (T / N) * ((T - N - K) / (T - K - 1)) * float(alpha @ np.linalg.solve(Sig, alpha)) / (1 + float(mu @ np.linalg.solve(Om, mu)))
    return stat, float(stats.f.sf(stat, N, T - N - K))
def price(X, F):
    T = len(X); Z = np.column_stack([np.ones(T), F]); coef, *_ = np.linalg.lstsq(Z, X, rcond=None)
    a = coef[0]; e = X - Z @ coef; g, pv = grs(a, e, F)
    return dict(rms_alpha_ann=float(np.sqrt(np.mean(a**2)) * 252), mean_abs_alpha_ann=float(np.mean(np.abs(a)) * 252), GRS=g, GRS_p=pv)
res = {}
for which, fn in [("25port", "25_Portfolios_5x5_Daily.csv"), ("100port", "100_Portfolios_10x10_Daily_VW.csv")]:
    A = read_first_block(f"{DIR}/{fn}"); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]
    Rm = A[:, 1:]; keep = ~(Rm <= -99).any(0); Rm = Rm[:, keep]
    fac = np.array([ff[int(dd)] for dd in A[:, 0]]); X = Rm - fac[:, 3:4]; T, N = X.shape
    TR, TE = 1260, 252; starts = list(range(0, T - TR - 1, TE))
    out = {}
    for k in range(1, 8):
        Fo, Xo, sse, sst, srs = [], [], 0.0, 0.0, []
        for s in starts:
            tr = X[s:s + TR]; te = X[s + TR:s + TR + TE]
            if len(te) < 20: continue
            C = np.cov(tr.T); w, V = np.linalg.eigh(C); W = V[:, ::-1][:, :k]
            if s != starts[0]: W = W * np.where((W * Wprev).sum(0) < 0, -1.0, 1.0)  # 2026-12-22 :
            Wprev = W
            ftr, fte = tr @ W, te @ W; Fo.append(fte); Xo.append(te)
            m = tr.mean(0); sse += np.sum((te - (te @ W) @ W.T) ** 2); sst += np.sum((te - m) ** 2)
            mu_f = ftr.mean(0); Om = np.cov(ftr.T).reshape(k, k); wt = np.linalg.solve(Om, mu_f); srs.append(fte @ wt)
        Fo, Xo = np.vstack(Fo), np.vstack(Xo); sr = np.concatenate(srs)
        out[f"PCA{k}"] = dict(oos_total_R2=float(1 - sse / sst), oos_tangency_sharpe_ann=float(sr.mean() / sr.std() * np.sqrt(252)), **price(Xo, Fo))
    Xo = np.vstack([X[s + TR:s + TR + TE] for s in starts]); Fobs = np.vstack([fac[s + TR:s + TR + TE, :3] for s in starts])
    out["FF3"] = price(Xo, Fobs)
    res[which] = dict(N=int(N), T_oos=int(len(Xo)), n_windows=len(starts), models=out)
    print(f"== {which}（N={N}, {len(Xo)} , {len(starts)} )")
    for mname, v in out.items():
        print(f"  {mname}: " + " ".join(f"{kk}={vv:.4g}" for kk, vv in v.items()))
json.dump(res, open(f"{OUT}/emp_i42_oos.json", "w"), ensure_ascii=False, indent=1)
