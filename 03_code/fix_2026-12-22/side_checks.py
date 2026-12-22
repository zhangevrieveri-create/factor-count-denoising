"""(2026-12-22), French , . 
(1) 25 7 1.88 1.36: , 7 , . 
 2026-12-22 17 2 3 (step_2_to_3), 7 ; . 
(2) C3: 5,030 ( 1,500 ). 
 : python side_checks.py <duet_litmap > < >"""
import sys, json, numpy as np
DU, OUT = sys.argv[1], sys.argv[2]; DIR = DU + "/data"
def rd(path):
    rows, on, names = [], False, None; prev = ""
    for line in open(path):
        p = [s.strip() for s in line.strip().split(",")]
        if p and p[0].isdigit() and len(p[0]) == 8:
            if not on: names = [s.strip() for s in prev.strip().split(",")][1:]
            on = True; rows.append([int(p[0])] + [float(v) for v in p[1:] if v != ""])
        elif on: break
        prev = line
    return np.array(rows), names
ff = {}
for line in open(DIR + "/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = float(p[4])
out = {}
for key, fn in (("25", "25_Portfolios_5x5_Daily.csv"), ("98", "100_Portfolios_10x10_Daily_VW.csv")):
    A, nm = rd(DIR + "/" + fn); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]; Rm = A[:, 1:]; ok = ~(Rm <= -99).any(0); Rm = Rm[:, ok]; nm = [n for n, o in zip(nm, ok) if o]
    X = Rm - np.array([ff[int(d)] for d in A[:, 0]])[:, None]; T, N = X.shape; TR, TE = 1260, 252; st = list(range(0, T - TR - 1, TE)); V = []
    for s in st:
        v = np.linalg.eigh(np.cov(X[s:s + TR].T))[1][:, ::-1][:, :7]
        if V: v = v * np.where((v * V[-1]).sum(0) < 0, -1.0, 1.0)
        V.append(v)
    Xo = np.vstack([X[s + TR:s + TR + TE] for s in st]); Fa = np.vstack([X[s + TR:s + TR + TE] @ v for s, v in zip(st, V)]); a = {k: np.linalg.lstsq(np.column_stack([np.ones(len(Xo)), Fa[:, :k]]), Xo, rcond=None)[0][0] * 252 for k in range(1, 8)}
    rms = lambda z: float(np.sqrt(np.mean(z ** 2))); r = {"rms_all": {k: rms(v) for k, v in a.items()}}
    if key == "25":
        d = a[6] ** 2 - a[7] ** 2; o = np.argsort(-d)[:3]; L = np.mean([v[:, 6] ** 2 for v in V], 0); oL = np.argsort(-L)[:3]; j = int(o[0]); keep = np.arange(N) != j
        r.update(names_ok=len(nm) == N, biggest_drop_6_to_7=[(nm[i], round(float(a[6][i]), 2), round(float(a[7][i]), 2)) for i in o], share_of_drop=[float(d[i] / d.sum()) for i in o], pc7_top_loadings=[(nm[i], round(float(L[i]), 2)) for i in oL], rms_without_that_portfolio={k: rms(v[keep]) for k, v in a.items()})
        d3 = a[2] ** 2 - a[3] ** 2; i3 = int(np.argmax(d3)); k3 = np.arange(N) != i3; r["step_2_to_3"] = dict(portfolio=nm[i3], intercept_with_2_and_3=[float(a[2][i3]), float(a[3][i3])], share_of_drop=float(d3[i3] / d3.sum()), rms_without_it={"2": rms(a[2][k3]), "3": rms(a[3][k3])})
    Z = (X - X.mean(0)) / X.std(0); inv, lr = [], []
    for b in range(0, T, 500):
        q = Z[b:b + 500]; d2 = (q ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * q @ Z.T; d2[np.arange(len(q)), np.arange(b, b + len(q))] = np.inf
        D = np.sqrt(np.maximum(np.partition(d2, 20, axis=1)[:, :20], 1e-12)); D.sort(1); inv.append(np.log(D[:, -1:] / D[:, :-1]).sum(1) / 19); lr.append(np.log(D[:, 1] / D[:, 0]))
    r["LB_all_days"] = float(1 / np.concatenate(inv).mean()); r["TwoNN_all_days"] = float(T / np.concatenate(lr).sum()); out[key] = r; print(key, json.dumps(r, ensure_ascii=False))
json.dump(out, open(OUT + "/side_checks.json", "w"), ensure_ascii=False, indent=1)
