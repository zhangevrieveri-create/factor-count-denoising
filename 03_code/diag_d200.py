"""( ): d = 200 . 
 ( ), , . 
 : python diag_d200.py <out.jsonl> <threads> <d:cell:rep:steps:width> [...]"""
import json, os, sys, time, math
from collections import Counter
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "duet_lib"))
import i42_lib as b1
from replicate_spectral import eigs, er, plug, S1, S2, STR

MASTER = 2026122018
CELLS = [
    ("nonlinear", 1, False, "gauss", 0.1), ("nonlinear", 1, False, "gauss", 0.3),
    ("nonlinear", 3, False, "gauss", 0.1), ("nonlinear", 3, False, "gauss", 0.3),
    ("nonlinear", 3, True, "gauss", 0.1), ("nonlinear", 3, True, "gauss", 0.3),
    ("nonlinear", 5, False, "gauss", 0.1), ("nonlinear", 5, False, "gauss", 0.3),
    ("nonlinear", 5, True, "gauss", 0.1), ("nonlinear", 5, True, "gauss", 0.3),
    ("nonlinear", 7, False, "gauss", 0.1), ("nonlinear", 7, True, "gauss", 0.1),
    ("linear", 5, True, "gauss", 0.3), ("linear", 3, False, "het", None), ("nonlinear", 3, False, "t3", 0.2),
]
N = int(os.environ.get("DIAG_N", 5000))  # ; N,


def make(kind, k, n, rng, params=None, dom=False):
    if params is None:
        _, params = b1.make_data(kind, k, 0.1, 10, rng)
        if dom:
            if kind == "linear": params["L"] = params["L"] * STR[:k]
            else: params["W1"] = params["W1"] * STR[:k]
    return b1.make_data(kind, k, 0.1, n, rng, params)


def train(x, seed, steps, width, batch=512):
    torch.manual_seed(seed)
    X = torch.tensor(x, dtype=torch.float32)
    m = b1.Den(X.shape[1], h=width); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        idx = torch.randint(0, X.shape[0], (batch,))
        x0 = X[idx]
        sig = torch.exp(torch.empty(batch).uniform_(math.log(0.02), math.log(3.0)))
        y = x0 + sig[:, None] * torch.randn_like(x0)
        w = (sig**2 + 1) / sig**2
        loss = (w[:, None] * (m(y, sig) - x0) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m, float(loss.detach())


def spectra(m, xev, sigs, rng):
    gs, meds = [], []
    for s in sigs:
        E = np.sort(b1.jac_eigs_learned(m, xev + s * rng.standard_normal(xev.shape), float(s)), 1)[:, ::-1]
        med = np.median(E, 0); gs.append(int(np.argmax(med[:-1] - med[1:]) + 1)); meds.append([round(float(v), 4) for v in med])
    return Counter(gs).most_common(1)[0][0], gs, meds


if __name__ == "__main__":
    out = sys.argv[1]; torch.set_num_threads(int(sys.argv[2]))
    for spec in sys.argv[3:]:
        d, ci, r, steps, width = map(int, spec.split(":"))
        t0 = time.time()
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
        m, loss = train(x, int(ss.generate_state(1)[0] % 2**31), steps, width)
        g2, g2s, med2 = spectra(m, xe, S2, rng); g1, g1s, med1 = spectra(m, xe, S1, rng)
        ev = eigs(x)
        rec = dict(d=d, cell=ci, rep=r, k=k, kind=kind, dominant=dom, tau=tau, steps=steps, width=width,
                   G2=int(g2), G1=int(g1), G2_by_sigma=g2s, G1_by_sigma=g1s, ER=er(ev), loss=loss,
                   med_S2=med2, med_S1=med1, secs=time.time() - t0)
        open(out, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"d={d} cell={ci} rep={r} k={k} steps={steps} width={width}: G2={g2} {g2s} G1={g1} {g1s} loss={loss:.3f} t={time.time()-t0:.0f}s", flush=True)
    print("DIAG DONE", flush=True)
