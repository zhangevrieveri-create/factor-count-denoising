"""(2026-12-22). French , . , . 
1. , . 
2. , 98 5–7 json : 5 , . 
 linear , . 
3. , . 
 : python check_signs.py <duet_litmap > < >"""
import sys, json, itertools, numpy as np
DU, OUT = sys.argv[1], sys.argv[2]; DIR = DU + "/data"
def rd(path):
    rows, on = [], False
    for line in open(path):
        p = [s.strip() for s in line.strip().split(",")]
        if p and p[0].isdigit() and len(p[0]) == 8: on = True; rows.append([int(p[0])] + [float(v) for v in p[1:] if v != ""])
        elif on: break
    return np.array(rows)
rf = {}
for line in open(DIR + "/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: rf[int(p[0])] = float(p[4])
ref = json.load(open(DU + "/empirical/emp_i42_oos.json")); rng = np.random.default_rng(20261222); K = 7; out = {}
for key, fn in (("25port", "25_Portfolios_5x5_Daily.csv"), ("100port", "100_Portfolios_10x10_Daily_VW.csv")):
    A = rd(DIR + "/" + fn); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]; R = A[:, 1:]; R = R[:, ~(R <= -99).any(0)]
    X = R - np.array([rf[int(d)] for d in A[:, 0]])[:, None]; T, N = X.shape; TR, TE = 1260, 252; st = list(range(0, T - TR - 1, TE)); W = len(st)
    V = [np.linalg.eigh(np.cov(X[s:s + TR].T))[1][:, ::-1][:, :K] for s in st]; te = [X[s + TR:s + TR + TE] for s in st]
    ip = np.array([[V[t][:, j] @ V[t - 1][:, j] for j in range(K)] for t in range(1, W)])
    print("==", key, "N", N, " ", W, " ", sum(map(len, te)))
    print(" ( %d ):" % (W - 1), (ip < 0).sum(0).tolist()); print(" | | :", np.abs(ip).min(0).round(2).tolist())
    # ,
    G = [np.column_stack([np.ones(len(y)), y @ v]) for y, v in zip(te, V)]
    ZZ = np.array([g.T @ g for g in G]); ZY = np.array([g.T @ y for g, y in zip(G, te)])
    def rms(S, k):
        """S: (..., W, k) →"""
        s = np.concatenate([np.ones(S.shape[:-1] + (1,)), S], -1); q = k + 1
        zz = np.einsum("...ti,tij,...tj->...ij", s, ZZ[:, :q, :q], s); zy = np.einsum("...ti,tin->...in", s, ZY[:, :q])
        a = np.linalg.solve(zz, zy)[..., 0, :]; return np.sqrt((a ** 2).mean(-1)) * 252
    one = np.ones((W, K)); asis = [float(rms(one[:, :k], k)) for k in range(1, K + 1)]; stored = [ref[key]["models"]["PCA%d" % k]["rms_alpha_ann"] for k in range(1, K + 1)]
    print(" :", np.round(asis, 4).tolist()); print(" :", np.round(stored, 4).tolist())
    rec = dict(flips=(ip < 0).sum(0).tolist(), min_abs_inner=np.abs(ip).min(0).round(4).tolist(), asis_this_machine=asis, stored=stored)
    bad = [k for k in range(1, K + 1) if abs(asis[k - 1] - stored[k - 1]) > 1e-9]
    if bad:   # 2^14 ,
        S = np.ones((W, K)); found = []
        for j in range(bad[0], K + 1):
            pat = np.array(list(itertools.product([1.0, -1.0], repeat=W - 1))); pat = np.column_stack([np.ones(len(pat)), pat])
            SS = np.broadcast_to(S[None, :, :j], (len(pat), W, j)).copy(); SS[:, :, j - 1] = pat; v = rms(SS, j); hit = np.where(np.abs(v - stored[j - 1]) < 1e-10)[0]
            assert len(hit) >= 1, (j, np.abs(v - stored[j - 1]).min()); S[:, j - 1] = pat[hit[0]]; found.append(dict(pc=j, n_patterns=len(pat), n_hits=len(hit), windows_flipped=[int(t) for t in np.where(pat[hit[0]] < 0)[0]], diff=float(abs(v[hit[0]] - stored[j - 1]))))
        print(" :", found); rec["sign_pattern_reproducing_stored"] = found
    rnd = {}
    for k in range(1, K + 1):
        v = rms(np.where(rng.random((4000, W, k)) < .5, -1.0, 1.0), k); rnd[k] = np.quantile(v, [0, .05, .5, .95, 1]).tolist()
    print(" 4000 , /5%/ /95%/ :"); [print("    m=%d" % k, np.round(q, 2).tolist()) for k, q in rnd.items()]
    rec["random_sign_quantiles_min_05_50_95_max"] = rnd; out[key] = rec
json.dump(out, open(OUT + "/check_signs.json", "w"), ensure_ascii=False, indent=1)
