""": ( ) (2026-12-22). French , . 
 emp_i42_oos_aligned.py( ). : 
 window_loadings : , x − W W'x 3,770 . W W' , . 
 Fama–French : , x − B f . 
 window_loadings_corr : , ( ), ; . 
 aligned_block_bootstrap: , ( 20 , 2,000 ) m 3 5%, 50%, 95% . 
 2026-12-22 17 2.5% 97.5% (q025_975, 95% ); , . 
 : python oos_signfree.py <duet_litmap > < >"""
import sys, json, numpy as np
DU, OUT = sys.argv[1], sys.argv[2]; DIR = DU + "/data"
def rd(path):
    rows, on = [], False
    for line in open(path):
        p = [s.strip() for s in line.strip().split(",")]
        if p and p[0].isdigit() and len(p[0]) == 8: on = True; rows.append([int(p[0])] + [float(v) for v in p[1:] if v != ""])
        elif on: break
    return np.array(rows)
ff = {}
for line in open(DIR + "/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = [float(v) for v in p[1:]]
summ = lambda a: dict(rms_alpha_ann=float(np.sqrt(np.mean(a ** 2)) * 252), mean_abs_alpha_ann=float(np.mean(np.abs(a)) * 252))
K = 7; res = {}
for key, fn in (("25port", "25_Portfolios_5x5_Daily.csv"), ("100port", "100_Portfolios_10x10_Daily_VW.csv")):
    A = rd(DIR + "/" + fn); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]; Rm = A[:, 1:]; Rm = Rm[:, ~(Rm <= -99).any(0)]
    fac = np.array([ff[int(d)] for d in A[:, 0]]); X = Rm - fac[:, 3:4]; T, N = X.shape; TR, TE = 1260, 252; st = list(range(0, T - TR - 1, TE))
    e_cov = {k: [] for k in range(1, K + 1)}; e_cor = {k: [] for k in range(1, K + 1)}; e_ff = []; Fa = []; prev = None
    for s in st:
        tr, te = X[s:s + TR], X[s + TR:s + TR + TE]; V = np.linalg.eigh(np.cov(tr.T))[1][:, ::-1][:, :K]
        sd = tr.std(0); Vc = np.linalg.eigh(np.cov((tr / sd).T))[1][:, ::-1][:, :K]
        for k in range(1, K + 1):
            e_cov[k].append(te - (te @ V[:, :k]) @ V[:, :k].T); e_cor[k].append(te - ((te / sd) @ Vc[:, :k]) @ Vc[:, :k].T * sd)
        ftr, fte = fac[s:s + TR, :3], fac[s + TR:s + TR + TE, :3]; B = np.linalg.lstsq(np.column_stack([np.ones(TR), ftr]), tr, rcond=None)[0][1:]; e_ff.append(te - fte @ B)
        if prev is not None: V = V * np.where((V * prev).sum(0) < 0, -1.0, 1.0)
        prev = V; Fa.append(te @ V)
    r = dict(N=N, T_oos=int(sum(len(e) for e in e_ff)), n_windows=len(st), window_loadings={}, window_loadings_corr={})
    for k in range(1, K + 1):
        r["window_loadings"]["PCA%d" % k] = summ(np.vstack(e_cov[k]).mean(0)); r["window_loadings_corr"]["PCA%d" % k] = summ(np.vstack(e_cor[k]).mean(0))
    r["window_loadings"]["FF3"] = r["window_loadings_corr"]["FF3"] = summ(np.vstack(e_ff).mean(0))
    # :
    Xo = np.vstack([X[s + TR:s + TR + TE] for s in st]); Z = np.column_stack([np.ones(len(Xo)), np.vstack(Fa)]); To = len(Xo); L = 20; nb = int(np.ceil(To / L))
    def rms_all(w):
        zz = Z.T @ (Z * w[:, None]); zx = (Z * w[:, None]).T @ Xo; return [float(np.sqrt(np.mean(np.linalg.solve(zz[:k + 1, :k + 1], zx[:k + 1])[0] ** 2)) * 252) for k in range(1, K + 1)]
    base = rms_all(np.ones(To)); rng = np.random.default_rng(20261222); D = []
    for b in range(2000):
        ix = (rng.integers(0, To - L + 1, nb)[:, None] + np.arange(L)).ravel()[:To]; D.append(rms_all(np.bincount(ix, minlength=To).astype(float)))
    D = np.array(D); q = lambda v: np.quantile(v, [.05, .5, .95]).tolist(); q2 = lambda v: np.quantile(v, [.025, .975]).tolist()
    r["aligned_block_bootstrap"] = dict(B=2000, block=20, point=base, diffs={"RMS(%d)-RMS(%d)" % (a, b): dict(point=base[a - 1] - base[b - 1], q05_50_95=q(D[:, a - 1] - D[:, b - 1]), q025_975=q2(D[:, a - 1] - D[:, b - 1])) for a, b in ((1, 3), (2, 3), (3, 4), (3, 5), (3, 7))})
    res[key] = r
    print("==", key); print(" :", np.round(base, 2).tolist())
    for nm in ("window_loadings", "window_loadings_corr"): print(" %-20s: rms %s FF3 %.2f | %s FF3 %.2f" % (nm, [round(r[nm]["PCA%d" % k]["rms_alpha_ann"], 2) for k in range(1, K + 1)], r[nm]["FF3"]["rms_alpha_ann"], [round(r[nm]["PCA%d" % k]["mean_abs_alpha_ann"], 2) for k in range(1, K + 1)], r[nm]["FF3"]["mean_abs_alpha_ann"]))
    for k, v in r["aligned_block_bootstrap"]["diffs"].items(): print(" %s = %.2f, 5%%/50%%/95%%: %s, 2.5%%/97.5%%: %s" % (k, v["point"], np.round(v["q05_50_95"], 2).tolist(), np.round(v["q025_975"], 2).tolist()))
json.dump(res, open(OUT + "/oos_signfree.json", "w"), ensure_ascii=False, indent=1)
