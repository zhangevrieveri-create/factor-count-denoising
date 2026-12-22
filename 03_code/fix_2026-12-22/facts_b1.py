"""B1, B2, 1 (2026-12-22): , ; 1 French . 
 results/fix_2026-12-22/facts_b1.json. : python facts_b1.py <duet_litmap >"""
import os, sys, json, glob, numpy as np
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); PJ = os.path.normpath(os.path.join(HERE, "..")); RES = PJ + "/results"; sys.path.insert(0, PJ)
import replicate_spectral as rs
DU = sys.argv[1]; out = {}
rows = lambda g: [json.loads(l) for f in sorted(glob.glob(RES + "/" + g)) for l in open(f)]
def tab(L, kg, fu):
    ov = [(u["k"], kg(u)) for u in L if kg(u) > u["k"]]; lost = [u for u in L if u["ER"] == u["k"] and fu(u) != u["k"]]
    return dict(n=len(L), gap_over=len(ov), gap_over_values=dict(Counter("k=%d→%d" % v for v in ov)), gap_correct=sum(kg(u) == u["k"] for u in L), gap_under=sum(kg(u) < u["k"] for u in L), gap_under_by=dict(Counter(str(u["k"] - kg(u)) for u in L if kg(u) < u["k"])),
                ratio_over=sum(u["ER"] > u["k"] for u in L), ratio_right_but_fused_wrong=len(lost), those=[dict(d=u.get("d", 50), k=u["k"], ER=u["ER"], fused=fu(u)) for u in lost][:12], fused_correct=sum(fu(u) == u["k"] for u in L))
R = json.load(open(RES + "/replicate_spectral.json")); kg50 = lambda u: u["G2"] if u["G2"] < 25 else u["G1"]
out["main_222"] = tab(R, kg50, lambda u: u["FUSE"]); out["main_222"]["gap_under_more_than_one"] = [dict(kind=u["kind"], k=u["k"], tau=u["tau"], n=u["n"], batch=u["batch"], est=kg50(u)) for u in R if u["k"] - kg50(u) > 1]
old = lambda u: u["G2"] if u["G2"] < u["d"] / 2 else u["G1"]
r1, r2, r3, r3b = rows("confirm/confirm_part*.jsonl"), rows("confirm2/confirm2_part*.jsonl"), rows("confirm3/A_part*.jsonl"), rows("confirm3/B_part*.jsonl")
out["round1_d100_width256"] = tab([u for u in r1 if u["d"] == 100], old, lambda u: u["FUSE"]); out["round1_d200_width256"] = tab([u for u in r1 if u["d"] == 200], old, lambda u: u["FUSE"]); out["round2_d200_width512"] = tab(r2, old, lambda u: u["FUSE"])
out["round3_algorithm1"] = tab(r3, lambda u: u["KG_new"], lambda u: u["FUSE_new"]); out["round3_other_generators"] = tab(r3b, lambda u: u["KG_new"], lambda u: u["FUSE_new"])
def rd(path):
    rw, on = [], False
    for line in open(path):
        p = [q.strip() for q in line.strip().split(",")]
        if p and p[0].isdigit() and len(p[0]) == 8: on = True; rw.append([int(p[0])] + [float(v) for v in p[1:] if v != ""])
        elif on: break
    return np.array(rw)
D = DU + "/data"; rf = {}
for line in open(D + "/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: rf[int(p[0])] = float(p[4])
ref = json.load(open(RES + "/emp_spectral.json")); fig = {}
for nm, kref, fn in (("25", "25", "25_Portfolios_5x5_Daily.csv"), ("98", "100", "100_Portfolios_10x10_Daily_VW.csv")):
    A = rd(D + "/" + fn); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]; X = A[:, 1:]; X = X[:, ~(X <= -99).any(0)] - np.array([rf[int(d)] for d in A[:, 0]])[:, None]; X = (X - X.mean(0)) / X.std(0); ev = rs.eigs(X); assert np.allclose(ev[:10], ref[kref]["top_eigs"], atol=1e-9)
    r = {}
    for s in (0.16, 0.30, 0.44): m = ev / (ev + s * s); g = m[:-1] - m[1:]; j = int(np.argmax(g)); r["sigma=%.2f" % s] = dict(largest_gap_at=j + 1, its_size=float(g[j]), gap_at_3=float(g[2]), largest_among_first_10=int(np.argmax(g[:10]) + 1), largest_among_first_12=int(np.argmax(g[:11]) + 1))
    gr = np.round(np.arange(0.05, 2.0001, 0.01), 2); pos = [int(np.argmax((ev / (ev + s * s))[:-1] - (ev / (ev + s * s))[1:]) + 1) for s in gr]; ok = [float(s) for s, q in zip(gr, pos) if q == 3]; r["three_for_sigma_from_to_step_0.01"] = [min(ok), max(ok)]; r["contiguous"] = len(ok) == round((max(ok) - min(ok)) / 0.01) + 1; r["below"] = dict(Counter(q for s, q in zip(gr, pos) if s < min(ok) and s >= 0.1)); r["above"] = dict(Counter(q for s, q in zip(gr, pos) if s > max(ok)))
    XX = X - X.mean(1, keepdims=True); ed = rs.eigs(XX); r["ratio_criteria"] = dict(time_demeaned=dict(ER=rs.er(ev), GR=rs.growth_ratio(ev)), double_demeaned=dict(ER=rs.er(ed), GR=rs.growth_ratio(ed)))   # :
    fig[nm] = r
out["closed_form_on_portfolios"] = fig; json.dump(out, open(RES + "/fix_2026-12-22/facts_b1.json", "w"), ensure_ascii=False, indent=1)
for k, v in out.items(): print(k, json.dumps(v, ensure_ascii=False))
