"""18 (02_plan/ _ _2026-12-20.md): KMAX , . 
 confirm3_run.py( ) : m ( 64), . 
 : python confirm4_run.py < > < i> < > < R> <threads> < > <d , > <m , > [ , ]
nonlinear m linear k ; m, k. 
 KG_new KMAX , ( ), FUSE_new = max(KG_new, ER); KG_old, FUSE_old ."""
import json, os, sys, time, math
from collections import Counter
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "duet_lib")); sys.path.insert(0, HERE)
import i42_lib as b1
from replicate_spectral import eigs, er, bai_ng, onatski_ed, growth_ratio, plug, S1, S2, STR
from diag_d200 import CELLS, train
N = 5000


def make(kind, k, n, rng, d, hw, params=None, dom=False):
    if params is None:
        if kind == "linear":
            params = dict(L=rng.standard_normal((d, k)))
            if dom: params["L"] = params["L"] * STR[:k]
        else:
            params = dict(W1=rng.standard_normal((hw, k)) * 1.5, b1=rng.standard_normal(hw) * 0.5,
                          W2=rng.standard_normal((d, hw)) / math.sqrt(hw))
            if dom: params["W1"] = params["W1"] * STR[:k]
    f = rng.standard_normal((n, k))
    s = f @ params["L"].T if kind == "linear" else np.tanh(f @ params["W1"].T + params["b1"]) @ params["W2"].T
    return s, params


KMAX = 10


def mode_low(v):
    c = Counter(v); top = max(c.values()); return int(min(q for q, cnt in c.items() if cnt == top))


def wait_load(limit=12.0):
    if os.environ.get("NO_WAIT") or not os.path.exists("/proc/loadavg"): return   # shared-machine courtesy only
    while float(open("/proc/loadavg").read().split()[0]) > limit:
        time.sleep(60)


def gap_mode(m, xev, sigs, rng):
    """: ( , ), , KMAX , ."""
    gs, gc, meds = [], [], []
    for s in sigs:
        E = np.sort(b1.jac_eigs_learned(m, xev + s * rng.standard_normal(xev.shape), float(s)), 1)[:, ::-1]
        med = np.median(E, 0); g = med[:-1] - med[1:]
        gs.append(int(np.argmax(g) + 1)); gc.append(int(np.argmax(g[:KMAX]) + 1)); meds.append([round(float(v), 4) for v in med])
    return Counter(gs).most_common(1)[0][0], gs, gc, meds


if __name__ == "__main__":
    OUT, I, M, R, TH, MASTER = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    DS = [int(v) for v in sys.argv[7].split(",")]; HWS = [int(v) for v in sys.argv[8].split(",")]
    CIS = [int(v) for v in sys.argv[9].split(",")] if len(sys.argv) > 9 else list(range(len(CELLS)))
    torch.set_num_threads(TH)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    tasks = [(d, hw, ci, r) for d in DS for hw in HWS for ci in CIS for r in range(R)]
    path = f"{OUT}_part{I}of{M}.jsonl"
    done = set()
    if os.path.exists(path):
        for line in open(path):
            u = json.loads(line); done.add((u["d"], u["hw"], u["cell"], u["rep"]))
    for ti, (d, hw, ci, r) in enumerate(tasks):
        if ti % M != I or (d, hw, ci, r) in done: continue
        wait_load()
        t0 = time.time()
        kind, k, dom, typ, tau = CELLS[ci]
        width = 256 * math.ceil(d / 100)
        ss = np.random.SeedSequence([MASTER, d, hw, ci, r]); rng = np.random.default_rng(ss)
        b1.D = d
        s_tr, P = make(kind, k, N, rng, d, hw, dom=dom); s_ev, _ = make(kind, k, 300, rng, d, hw, P, dom=dom)
        sc = s_tr.std(); tvec = rng.uniform(0.05, 0.5, d) if typ == "het" else None
        def noise(shape):
            if typ == "gauss": return tau * rng.standard_normal(shape)
            if typ == "het": return tvec[None, :] * rng.standard_normal(shape)
            if typ == "t3": return tau * rng.standard_t(3, shape) / np.sqrt(3)
        x = s_tr / sc + noise(s_tr.shape); xe = s_ev / sc + noise(s_ev.shape)
        m, loss = train(x, int(ss.generate_state(1)[0] % 2**31), 6000, width)
        g2, g2s, g2c, med2 = gap_mode(m, xe, S2, rng); g1, g1s, g1c, med1 = gap_mode(m, xe, S1, rng)
        ev = eigs(x); pl2, _ = plug(ev, S2); pl1, _ = plug(ev, S1); e = er(ev)
        kgn = mode_low(g2c)
        rec = dict(d=d, hw=hw, cell=ci, rep=r, kind=kind, k=k, dominant=dom, noise=typ, tau=tau, n=N, width=width,
                   G2=int(g2), G1=int(g1), G2_by_sigma=g2s, G1_by_sigma=g1s, G2cap_by_sigma=g2c, G1cap_by_sigma=g1c,
                   KG_new=kgn, FUSE_new=int(max(kgn, e)), KG_old=int(g2 if g2 < d / 2 else g1),
                   FUSE_old=int(max(g2 if g2 < d / 2 else g1, e)),
                   ER=e, GR=growth_ratio(ev), ED=onatski_ed(ev), BN=bai_ng(x), PLF=int(pl2 if pl2 < d / 2 else pl1),
                   pc1_share=float(ev[0] / ev.sum()), loss=loss, med_S2=med2, med_S1=med1, secs=time.time() - t0)
        open(path, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"d={d} hw={hw} cell={ci} rep={r} {kind} k={k} dom={dom} {typ} tau={tau}: " + " ".join(f"{q}={rec[q]}" for q in ["G2_by_sigma", "G2cap_by_sigma", "KG_new", "FUSE_new", "FUSE_old", "ER", "GR", "ED", "BN"]) + f" t={time.time()-t0:.0f}s", flush=True)
    print("PART DONE", flush=True)
