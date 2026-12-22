"""18 : d = 100, 200 ( 02_plan/ _ _2026-12-20.md). 

 : python confirm_run.py < > < i> < m> < R> [threads]
 (d, , ) ; i m i ; jsonl, . 
 , , , duet i42_val.py ; d/2."""
import json, os, sys, time, math
from collections import Counter
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "duet_lib"))
import i42_lib as b1
from replicate_spectral import eigs, er, bai_ng, onatski_ed, growth_ratio, plug, S1, S2, STR

OUT, I, M, R = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 2)
b1.STEPS = 6000
MASTER = 2026122018
CELLS = [  # (kind, k, dominant, noise, tau)
    ("nonlinear", 1, False, "gauss", 0.1), ("nonlinear", 1, False, "gauss", 0.3),
    ("nonlinear", 3, False, "gauss", 0.1), ("nonlinear", 3, False, "gauss", 0.3),
    ("nonlinear", 3, True, "gauss", 0.1), ("nonlinear", 3, True, "gauss", 0.3),
    ("nonlinear", 5, False, "gauss", 0.1), ("nonlinear", 5, False, "gauss", 0.3),
    ("nonlinear", 5, True, "gauss", 0.1), ("nonlinear", 5, True, "gauss", 0.3),
    ("nonlinear", 7, False, "gauss", 0.1), ("nonlinear", 7, True, "gauss", 0.1),
    ("linear", 5, True, "gauss", 0.3), ("linear", 3, False, "het", None), ("nonlinear", 3, False, "t3", 0.2),
]
DS = [100, 200]; N = 5000


def make(kind, k, n, rng, params=None, dom=False):
    if params is None:
        _, params = b1.make_data(kind, k, 0.1, 10, rng)
        if dom:
            if kind == "linear": params["L"] = params["L"] * STR[:k]
            else: params["W1"] = params["W1"] * STR[:k]
    return b1.make_data(kind, k, 0.1, n, rng, params)


def gap_mode(m, xev, sigs, rng):
    gs = []
    for s in sigs:
        E = np.sort(b1.jac_eigs_learned(m, xev + s * rng.standard_normal(xev.shape), float(s)), 1)[:, ::-1]
        med = np.median(E, 0); gs.append(int(np.argmax(med[:-1] - med[1:]) + 1))
    return Counter(gs).most_common(1)[0][0], gs


tasks = [(d, ci, r) for d in DS for ci in range(len(CELLS)) for r in range(R)]
path = f"{OUT}/confirm_part{I}of{M}.jsonl"
done = set()
if os.path.exists(path):
    for line in open(path):
        u = json.loads(line); done.add((u["d"], u["cell"], u["rep"]))
t0 = time.time()
for ti, (d, ci, r) in enumerate(tasks):
    if ti % M != I or (d, ci, r) in done: continue
    kind, k, dom, typ, tau = CELLS[ci]
    ss = np.random.SeedSequence([MASTER, d, ci, r]); rng = np.random.default_rng(ss)
    b1.D = d
    s_tr, P = make(kind, k, N, rng, dom=dom); s_ev, _ = make(kind, k, 300, rng, P, dom=dom)
    sc = s_tr.std(); tvec = rng.uniform(0.05, 0.5, d) if typ == "het" else None
    def noise(shape):
        if typ == "gauss": return tau * rng.standard_normal(shape)
        if typ == "het": return tvec[None, :] * rng.standard_normal(shape)
        if typ == "t3": return tau * rng.standard_t(3, shape) / np.sqrt(3)
    x = s_tr / sc + noise(s_tr.shape); xe = s_ev / sc + noise(s_ev.shape)
    m, loss = b1.train(x, int(ss.generate_state(1)[0] % 2**31))
    g2, g2s = gap_mode(m, xe, S2, rng); g1, g1s = gap_mode(m, xe, S1, rng)
    ev = eigs(x); pl2, _ = plug(ev, S2); pl1, _ = plug(ev, S1); e = er(ev)
    rec = dict(d=d, cell=ci, rep=r, kind=kind, k=k, dominant=dom, noise=typ, tau=tau, n=N,
               G2=int(g2), G1=int(g1), G2_by_sigma=g2s, G1_by_sigma=g1s, FUSE=int(max(g2 if g2 < d / 2 else g1, e)),
               ER=e, GR=growth_ratio(ev), ED=onatski_ed(ev), BN=bai_ng(x), PLF=int(pl2 if pl2 < d / 2 else pl1),
               pc1_share=float(ev[0] / ev.sum()), loss=loss, secs=time.time() - t0)
    open(path, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"d={d} cell={ci} rep={r} {kind} k={k} dom={dom} {typ} tau={tau}: " + " ".join(f"{q}={rec[q]}" for q in ["G2", "G1", "FUSE", "ER", "GR", "ED", "BN", "PLF"]) + f" t={time.time()-t0:.0f}s", flush=True)
print("PART DONE", flush=True)
