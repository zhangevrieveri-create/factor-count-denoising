"""B2 (2026-12-22): 3 ( , d/2 ), , . 
 Counter.most_common(1), ; 3 , . 
1. 222 : results/replicate_spectral.json, . 
2. 504 (d = 100, 200): , , . . 
3. : results/emp_spectral.json. 
 results/fix_2026-12-22/cf_tie_check.json. : python cf_tie_check.py [round1 round2 round3_A round3_B]( , json)"""
import os, sys, json, glob, math, numpy as np
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); PJ = os.path.normpath(os.path.join(HERE, "..")); sys.path.insert(0, PJ)
import replicate_spectral as rs
RES = PJ + "/results"
def low(v): c = Counter(v); t = max(c.values()); return int(min(q for q, n in c.items() if n == t))
def first(v): return Counter(v).most_common(1)[0][0]
def rule(v2, v1, d, f): a = f(v2); return int(a if a < d / 2 else f(v1))
OF = RES + "/fix_2026-12-22/cf_tie_check.json"; out = json.load(open(OF)) if os.path.exists(OF) else {}
R = json.load(open(RES + "/replicate_spectral.json")); a = [rule(r["PL2_by_sigma"], r["PL1_by_sigma"], 50, first) for r in R]; b = [rule(r["PL2_by_sigma"], r["PL1_by_sigma"], 50, low) for r in R]; assert a == [r["PLF"] for r in R]
nl = [i for i, r in enumerate(R) if r["kind"] == "nonlinear"]; li = [i for i, r in enumerate(R) if r["kind"] == "linear"]
S = lambda v: dict(correct=sum(q == r["k"] for q, r in zip(v, R)), linear_correct=sum(v[i] == R[i]["k"] for i in li), nonlinear_over=sum(v[i] > R[i]["k"] for i in nl), nonlinear_under=sum(v[i] < R[i]["k"] for i in nl), one_nonlinear_factor=dict(Counter(str(v[i]) for i in nl if R[i]["k"] == 1)))
out["sim222"] = dict(n=len(R), first_seen=S(a), smaller=S(b), n_changed=sum(p != q for p, q in zip(a, b))); print("222 :", json.dumps(out["sim222"], ensure_ascii=False))
CELLS = [("nonlinear", 1, False, "gauss", 0.1), ("nonlinear", 1, False, "gauss", 0.3), ("nonlinear", 3, False, "gauss", 0.1), ("nonlinear", 3, False, "gauss", 0.3), ("nonlinear", 3, True, "gauss", 0.1), ("nonlinear", 3, True, "gauss", 0.3),
         ("nonlinear", 5, False, "gauss", 0.1), ("nonlinear", 5, False, "gauss", 0.3), ("nonlinear", 5, True, "gauss", 0.1), ("nonlinear", 5, True, "gauss", 0.3), ("nonlinear", 7, False, "gauss", 0.1), ("nonlinear", 7, True, "gauss", 0.1),
         ("linear", 5, True, "gauss", 0.3), ("linear", 3, False, "het", None), ("nonlinear", 3, False, "t3", 0.2)]
def make4(kind, k, n, rng, d, hw, params=None, dom=False):   # : confirm4_run.py make
    if params is None:
        if kind == "linear":
            params = dict(L=rng.standard_normal((d, k)))
            if dom: params["L"] = params["L"] * rs.STR[:k]
        else:
            params = dict(W1=rng.standard_normal((hw, k)) * 1.5, b1=rng.standard_normal(hw) * 0.5, W2=rng.standard_normal((d, hw)) / math.sqrt(hw))
            if dom: params["W1"] = params["W1"] * rs.STR[:k]
    f = rng.standard_normal((n, k)); return (f @ params["L"].T if kind == "linear" else np.tanh(f @ params["W1"].T + params["b1"]) @ params["W2"].T), params
def rebuild(seed, u):
    d, (kind, k, dom, typ, tau) = u["d"], CELLS[u["cell"]]; assert (kind, k, dom, typ, tau) == (u["kind"], u["k"], u["dominant"], u["noise"], u["tau"])
    rng = np.random.default_rng(np.random.SeedSequence(seed)); rs.D = d
    if "hw" in u: s, P = make4(kind, k, 5000, rng, d, u["hw"], dom=dom); make4(kind, k, 300, rng, d, u["hw"], P, dom=dom)
    else: s, P = rs.make_dom(kind, k, 5000, rng, dom=dom); rs.make_dom(kind, k, 300, rng, P, dom=dom)
    sc = s.std(); tv = rng.uniform(0.05, 0.5, d) if typ == "het" else None
    z = tau * rng.standard_normal(s.shape) if typ == "gauss" else (tv[None, :] * rng.standard_normal(s.shape) if typ == "het" else tau * rng.standard_t(3, s.shape) / np.sqrt(3)); return s / sc + z
def rows(g): return [json.loads(l) for f in sorted(glob.glob(RES + "/" + g)) for l in open(f)]
MS = {"round1": 2026122018, "round2": 2026122021, "round3_A": 2026122061, "round3_B": 2026122061}   # (02_plan/)
for nm, g in (("round1", "confirm/confirm_part*.jsonl"), ("round2", "confirm2/confirm2_part*.jsonl"), ("round3_A", "confirm3/A_part*.jsonl"), ("round3_B", "confirm3/B_part*.jsonl")):
    if len(sys.argv) > 1 and nm not in sys.argv[1:]: continue
    L = rows(g); mism = ch = 0; tab = defaultdict(lambda: [0, 0, 0])
    for u in L:
        seed = [MS[nm], u["d"]] + ([u["hw"]] if "hw" in u else []) + [u["cell"], u["rep"]]; x = rebuild(seed, u); ev = rs.eigs(x); _, v2 = rs.plug(ev, rs.S2); _, v1 = rs.plug(ev, rs.S1); p, q = rule(v2, v1, u["d"], first), rule(v2, v1, u["d"], low)
        mism += p != u["PLF"] or rs.er(ev) != u["ER"]; ch += p != q; t = tab["d=%d" % u["d"]]; t[0] += 1; t[1] += p == u["k"]; t[2] += q == u["k"]
    out[nm] = dict(n=len(L), rebuilt_mismatch=mism, n_changed=ch, by_d={k: dict(n=v[0], first_seen=v[1], smaller=v[2]) for k, v in tab.items()}); print(nm, json.dumps(out[nm], ensure_ascii=False), flush=True)
E_ = json.load(open(RES + "/emp_spectral.json")); out["portfolios"] = {k: dict(small_grid=e["PL2_by_sigma"], medium_grid=e["PL1_by_sigma"], first_seen=rule(e["PL2_by_sigma"], e["PL1_by_sigma"], e["d"], first), smaller=rule(e["PL2_by_sigma"], e["PL1_by_sigma"], e["d"], low)) for k, e in E_.items()}
print(" :", json.dumps(out["portfolios"], ensure_ascii=False)); json.dump(out, open(OF, "w"), ensure_ascii=False, indent=1); print("DONE")
