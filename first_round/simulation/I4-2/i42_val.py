"""I4-2 ( , ): k_F = max(G2, ER). 

 ( ): simulation 「 」: 
 G2 ( , k ) ; 
 ER dominant , 1. 
 , . : 「 」, , 
 ER : ( ), (t3) . 
 : cells; n, d = 50; 3 ; G2 = sigma ∈ {0.10, 0.13, 0.16, 0.20} ( simulation)."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time, numpy as np, torch
from collections import Counter
torch.set_num_threads(3)
OUT = sys.argv[1]
import importlib.util
spec = importlib.util.spec_from_file_location("b1", _os.path.join(_HERE, "i42_lib.py")); b1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b1)
b1.STEPS = 6000
src = open(_os.path.join(_HERE, "i42_full.py")).read(); ns = {"np": np, "Counter": Counter, "b1": b1}
exec(src[src.index("def gap_mode"):src.index("rng = np.random.default_rng(20261220)")], ns)
S2 = list(np.geomspace(0.1, 2.0, 14)[:4]); S1 = list(np.geomspace(0.25, 2.0, 12)[:4])
STR = np.array([1, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06]); _orig = b1.make_data
def make(kind, k, n, rng, params=None, dom=False):
    if params is None:
        _, params = _orig(kind, k, 0.1, 10, rng)
        if dom:
            if kind == "linear": params["L"] = params["L"] * STR[:k]
            else: params["W1"] = params["W1"] * STR[:k]
    return _orig(kind, k, 0.1, n, rng, params)
def noise(shape, typ, tau, rng, tvec=None):
    if typ == "gauss": return tau * rng.standard_normal(shape)
    if typ == "het": return tvec[None, :] * rng.standard_normal(shape)
    if typ == "t3": return tau * rng.standard_t(3, shape) / np.sqrt(3)
cells = [("nonlinear", 7, False, "gauss", 0.1, 5000), ("nonlinear", 7, False, "gauss", 0.3, 5000), ("nonlinear", 5, False, "gauss", 0.3, 2000),
         ("nonlinear", 3, True, "gauss", 0.1, 5000), ("nonlinear", 5, True, "gauss", 0.3, 5000), ("linear", 5, True, "gauss", 0.3, 5000),
         ("linear", 3, False, "het", None, 5000), ("nonlinear", 3, False, "t3", 0.2, 5000), ("nonlinear", 7, True, "gauss", 0.1, 5000), ("linear", 1, False, "gauss", 0.1, 5000)]
rng = np.random.default_rng(55555); res = []; t0 = time.time()
for kind, k, dom, typ, tau, n in cells:
    reps = []
    for r in range(3):
        s_tr, P = make(kind, k, n, rng, dom=dom); s_ev, _ = make(kind, k, 300, rng, P)
        sc = s_tr.std(); tvec = rng.uniform(0.05, 0.5, 50) if typ == "het" else None
        x = s_tr / sc + noise(s_tr.shape, typ, tau, rng, tvec); xe = s_ev / sc + noise(s_ev.shape, typ, tau, rng, tvec)
        m, _ = b1.train(x, 40000 + 10 * r + k)
        g2, _ = ns["gap_mode"](m, xe, S2, rng); g1, _ = ns["gap_mode"](m, xe, S1, rng)
        e = ns["er"](x); rec = dict(G2=int(g2), G1=int(g1), ER=int(e), BN=int(b1.bai_ng(x)), FUSE=int(max(g2 if g2 < 25 else g1, e)))
        reps.append(rec)
    hits = {mth: sum(rr[mth] == k for rr in reps) for mth in reps[0]}
    res.append(dict(kind=kind, k=k, dominant=dom, noise=typ, tau=tau, n=n, hits=hits, reps=reps))
    print(f"{kind} k={k} {'dominant' if dom else 'equal'} ={typ} tau={tau} n={n}: {hits} | " + " ".join(f"{mth}:{[rr[mth] for rr in reps]}" for mth in reps[0]) + f" t={time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/i42_val.json", "w"), ensure_ascii=False, indent=1)
tot = {mth: sum(c["hits"][mth] for c in res) for mth in res[0]["hits"]}
print("Total (30 datasets)", tot, flush=True); print("ALL DONE", flush=True)
