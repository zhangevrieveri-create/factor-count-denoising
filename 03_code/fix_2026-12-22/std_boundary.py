"""A2 (2026-12-22): 1 , . ? . 
 : replicate_spectral.py 222 ( ER, BN, P90 ), . 
linear , 1 ( 10 , , ) , . 
 ( ): k , , noise_max noise_med; r2min = 1 − noise_max. 
 (k = 3), portfolios , . 
2026-12-22 17 mean_share( C2, ): , s_tr ; x, , . avg_var, . . 
 < >/std_boundary.jsonl( ) std_boundary_summary.json( ). 
 : python std_boundary.py <duet simulation/I4-2 > < >"""
import sys, os, json, math, numpy as np
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); PJ = os.path.normpath(os.path.join(HERE, "..")); sys.path.insert(0, PJ)
import replicate_spectral as rs
rs.SRC, OUT = sys.argv[1], sys.argv[2]
S2 = [0.1 * 20 ** (i / 13) for i in range(4)]; S1 = [0.25 * 8 ** (i / 11) for i in range(4)]; assert np.allclose(S2, rs.S2) and np.allclose(S1, rs.S1)
def low(v): c = Counter(v); t = max(c.values()); return int(min(q for q, n in c.items() if n == t))
def crit(X, k):
    T, N = X.shape; Y = X - X.mean(0); lam, U = np.linalg.eigh(Y.T @ Y / T); lam, U = lam[::-1], U[:, ::-1]
    V = [lam[q:].sum() / N for q in range(N)]; pen = (N + T) / (N * T) * math.log(min(N, T)); BN = int(np.argmin([math.log(V[q]) + q * pen for q in range(11)]))
    ER = int(np.argmax(lam[:10] / lam[1:11]) + 1); m = lambda q: lam[q - 1] / lam[q:].sum(); GR = int(np.argmax([math.log(1 + m(q)) / math.log(1 + m(q + 1)) for q in range(1, 11)]) + 1)
    j, ED = 11, None
    for _ in range(100):
        xx = np.arange(j - 1, j + 4) ** (2 / 3); yy = lam[j - 1:j + 4]; b = ((xx - xx.mean()) @ (yy - yy.mean())) / ((xx - xx.mean()) @ (xx - xx.mean())); ok = [i for i in range(1, 11) if lam[i - 1] - lam[i] >= 2 * abs(b)]; r = max(ok) if ok else 0
        if r == ED: break
        ED = r; j = r + 1
    ev = lam * T / (T - 1); full, cap = [], []
    for s in S2 + S1: mu = ev / (ev + s * s); g = mu[:-1] - mu[1:]; full.append(int(np.argmax(g) + 1)); cap.append(int(np.argmax(g[:10]) + 1))
    c2, c1 = Counter(full[:4]).most_common(1)[0][0], Counter(full[4:]).most_common(1)[0][0]; kg = low(cap[:4]); W = U[:, :k]; res = Y - (Y @ W) @ W.T
    return dict(BN=BN, ER=ER, GR=GR, ED=int(ED), PLF=int(c2 if c2 < N / 2 else c1), KGcf=kg, KGcf_levels=cap[:4], KGcf_medium=low(cap[4:]), FUSEcf=max(kg, ER), pc1=float(lam[0] / lam.sum()), r2min=float((1 - (res ** 2).sum(0) / (Y ** 2).sum(0)).min()), noise_max=float(((res ** 2).sum(0) / (Y ** 2).sum(0)).max()), noise_med=float(np.median((res ** 2).sum(0) / (Y ** 2).sum(0))))
CUR = {}
def ne(x):
    k = CUR["k"]; z = (x - x.mean(0)) / x.std(0); a = crit(x, k); s = CUR["s"] / CUR["s"].std()
    return dict(raw=a, std=crit(z, k), sdmin=float(x.std(0).min()), sdmax=float(x.std(0).max()), ER_re=a["ER"], BN_re=a["BN"], P90_re=rs.p90(rs.eigs(x)),
                mean_share=float(((s.mean(0) - s.mean()) ** 2).mean()), avg_var=float(s.var(0).mean()))   # s 1, 1
rs.new_estimators = ne
_md, _mdom = rs.make_data, rs.make_dom   # k
def md(kind, k, n, rng, params=None):
    s, p = _md(kind, k, n, rng, params); CUR["k"] = k
    if n >= 2000: CUR["s"] = s   # ; (300 ) dominant 10
    return s, p
rs.make_data = md
R = rs.run_full_like("i42_full.json", 20261220, False) + rs.run_full_like("i42_strength.json", 20261221, True) + rs.run_val(); assert len(R) == 222 and all(r["match"] for r in R)
idx = defaultdict(int)
for r in R: key = (r["batch"], r["kind"], r["k"], r["tau"], r["n"], r["dominant"], r["noise"]); r["rep"] = idx[key]; idx[key] += 1
ref = json.load(open(PJ + "/results/replicate_spectral.json")); diff = {m: sum(a["raw"][m] != b[m] for a, b in zip(R, ref)) for m in ("BN", "ER", "GR", "ED", "PLF")}; print(" :", diff); assert not any(diff.values())
open(OUT + "/std_boundary.jsonl", "w").write("".join(json.dumps({q: r[q] for q in ("batch", "kind", "k", "tau", "n", "dominant", "noise", "rep", "raw", "std", "sdmin", "sdmax", "mean_share", "avg_var")}, ensure_ascii=False) + "\n" for r in R))
hit = lambda rows, w, m: sum(r[w][m] == r["k"] for r in rows); lin = [r for r in R if r["kind"] == "linear"]; nl = [r for r in R if r["kind"] == "nonlinear"]; M = ("BN", "ER", "GR", "ED", "PLF")
S = dict(n=len(R), all={w: {m: hit(R, w, m) for m in M} for w in ("raw", "std")}, linear=dict(n=len(lin), raw={m: hit(lin, "raw", m) for m in M + ("KGcf", "FUSEcf")}, std={m: hit(lin, "std", m) for m in M + ("KGcf", "FUSEcf")}))
bad = [r for r in lin if r["std"]["FUSEcf"] != r["k"]]; good = [r for r in lin if r["std"]["FUSEcf"] == r["k"]]
S["linear_std_errors"] = dict(n=len(bad), over=sum(r["std"]["FUSEcf"] > r["k"] for r in bad), under=sum(r["std"]["FUSEcf"] < r["k"] for r in bad), by_k_total={str(k): [sum(r["k"] == k for r in bad), sum(r["k"] == k for r in lin)] for k in (1, 2, 3, 5, 7)},
    by_tau={str(t): [sum(r["tau"] == t for r in bad), sum(r["tau"] == t for r in lin)] for t in (0.1, 0.3, None)}, still_wrong_on_medium_grid=sum(max(r["std"]["KGcf_medium"], r["std"]["ER"]) != r["k"] for r in bad),
    r2min_errors=np.quantile([r["std"]["r2min"] for r in bad], [0, .5, 1]).tolist(), r2min_correct=np.quantile([r["std"]["r2min"] for r in good], [0, .5, 1]).tolist())
rat = lambda r: r["std"]["noise_max"] / r["std"]["noise_med"]; cutq = [0, 3, 6, 12, 25, 1e9]
S["linear_std_errors"]["by_noise_ratio_max_over_median"] = {"%g-%g" % (a, b): [sum(a <= rat(r) < b for r in bad), sum(a <= rat(r) < b for r in lin)] for a, b in zip(cutq[:-1], cutq[1:])}
S["linear_std_errors"]["noise_ratio_errors_min_med_max"] = np.quantile([rat(r) for r in bad], [0, .5, 1]).tolist(); S["linear_std_errors"]["noise_ratio_correct_min_med_max"] = np.quantile([rat(r) for r in good], [0, .5, 1]).tolist()
def rd(path):
    rows, on = [], False
    for line in open(path):
        p = [q.strip() for q in line.strip().split(",")]
        if p and p[0].isdigit() and len(p[0]) == 8: on = True; rows.append([int(p[0])] + [float(v) for v in p[1:] if v != ""])
        elif on: break
    return np.array(rows)
DIR = os.path.normpath(os.path.join(rs.SRC, "..", "..", "data")); ff = {}
for line in open(DIR + "/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = float(p[4])
S["portfolios"] = {}
for nm, fn in (("25", "25_Portfolios_5x5_Daily.csv"), ("98", "100_Portfolios_10x10_Daily_VW.csv")):
    A = rd(DIR + "/" + fn); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]; Rm = A[:, 1:]; Rm = Rm[:, ~(Rm <= -99).any(0)]; X = Rm - np.array([ff[int(d)] for d in A[:, 0]])[:, None]; c = crit((X - X.mean(0)) / X.std(0), 3); S["portfolios"][nm] = {q: c[q] for q in ("KGcf_levels", "KGcf", "ER", "PLF", "r2min", "noise_max", "noise_med")}; S["portfolios"][nm]["noise_ratio"] = c["noise_max"] / c["noise_med"]
S["one_linear_factor_std"] = [dict(tau=r["tau"], n=r["n"], batch=r["batch"], rep=r["rep"], levels=r["std"]["KGcf_levels"], est=r["std"]["FUSEcf"], r2min=round(r["std"]["r2min"], 3)) for r in lin if r["k"] == 1]
S["mean_share_nonlinear_min_med_max"] = np.quantile([r["mean_share"] for r in nl], [0, .5, 1]).tolist(); S["mean_share_linear_max"] = max(r["mean_share"] for r in lin); S["avg_var_nonlinear_min_med_max"] = np.quantile([r["avg_var"] for r in nl], [0, .5, 1]).tolist(); S["avg_var_linear_min"] = min(r["avg_var"] for r in lin); S["series_sd_range_raw"] = dict(linear=[min(r["sdmin"] for r in lin), max(r["sdmax"] for r in lin)], nonlinear=[min(r["sdmin"] for r in nl), max(r["sdmax"] for r in nl)])
json.dump(S, open(OUT + "/std_boundary_summary.json", "w"), ensure_ascii=False, indent=1); print(json.dumps({q: v for q, v in S.items() if q != "one_linear_factor_std"}, ensure_ascii=False, indent=1))
for u in S["one_linear_factor_std"]: print(" linear , :", u)
print("DONE")
