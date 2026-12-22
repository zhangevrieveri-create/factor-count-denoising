"""(2026-12-22): , ( , %) . , ; French , . 
none ( , ); prev ( ); first ; full ; rotate ( ). 
 : python align_variants.py <duet_litmap > < >"""
import sys, csv, json, numpy as np
D, OUT = sys.argv[1] + "/data/", sys.argv[2]
def load(fn):
    o = {}; on = False
    for row in csv.reader(open(D + fn)):
        c = [x.strip() for x in row]
        if c and len(c[0]) == 8 and c[0].isdigit(): on = True; o[int(c[0])] = np.array([float(x) for x in c[1:] if x != ""])
        elif on: break
    return o
RF = {}
for line in open(D + "F-F_Research_Data_Factors_daily.csv"):
    p = [x.strip() for x in line.split(",")]
    if len(p) == 5 and len(p[0]) == 8 and p[0].isdigit(): RF[int(p[0])] = float(p[4])
def rms(X, F): Z = np.c_[np.ones(len(X)), F]; b = np.linalg.solve(Z.T @ Z, Z.T @ X)[0]; return float(np.sqrt((b ** 2).mean()) * 252)
res = {}
for key, fn in (("25", "25_Portfolios_5x5_Daily.csv"), ("98", "100_Portfolios_10x10_Daily_VW.csv")):
    P = load(fn); days = [d for d in sorted(P) if 20061101 <= d <= 20261030]; R = np.array([P[d] for d in days]); R = R[:, (R > -99).all(0)]; X = R - np.array([RF[d] for d in days])[:, None]
    st = [s for s in range(0, len(X), 252) if s + 1260 < len(X) - 1]; vec = lambda M: (lambda w, v: v[:, np.argsort(-w)][:, :7])(*np.linalg.eigh(np.cov(M, rowvar=False)))
    Vs = [vec(X[s:s + 1260]) for s in st]; full = vec(X); te = [X[s + 1260:s + 1512] for s in st]; Y = np.vstack(te); r = {}
    for how in ("none", "prev", "first", "full", "rotate"):
        v7 = []
        for k in range(1, 8):
            prev, fs = None, []
            for v, y in zip(Vs, te):
                W = v[:, :k].copy(); tgt = {"prev": prev, "first": Vs[0][:, :k], "full": full[:, :k]}.get(how)
                if tgt is not None: W *= np.where((W * tgt).sum(0) < 0, -1.0, 1.0)
                if how == "rotate" and prev is not None: u, _, vt = np.linalg.svd(W.T @ prev); W = W @ u @ vt
                prev = W; fs.append(y @ W)
            v7.append(rms(Y, np.vstack(fs)))
        r[how] = v7
    al = np.array([r[q] for q in ("prev", "first", "full")]); r["range_over_sign_alignments"] = [[float(a), float(b)] for a, b in zip(al.min(0), al.max(0))]; r.update(N=X.shape[1], T_oos=len(Y), n_windows=len(st)); res[key] = r
    print(key, "N", X.shape[1], " ", len(st), " ", len(Y)); [print("  %-7s" % q, np.round(r[q], 4).tolist()) for q in ("none", "prev", "first", "full", "rotate")]
json.dump(res, open(OUT + "/align_variants.json", "w"), ensure_ascii=False, indent=1)
new = json.load(open(OUT + "/emp_i42_oos.json")); old = json.load(open(sys.argv[1] + "/empirical/emp_i42_oos.json"))
for key, w in (("25", "25port"), ("98", "100port")): print(key, " json %.1e; json %.1e" % (max(abs(a - new[w]["models"]["PCA%d" % k]["rms_alpha_ann"]) for k, a in enumerate(res[key]["prev"], 1)), max(abs(a - old[w]["models"]["PCA%d" % k]["rms_alpha_ann"]) for k, a in enumerate(res[key]["none"], 1))))
